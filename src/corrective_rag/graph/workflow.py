"""Graph assembly and the single entry point `run_pipeline`.

Longest path, counted in node runs, for R = max_rewrites and G = max_regenerations:
route (1) + retrieve and grade per search (2 * (R + 1)) + rewrites (R) + generate and verify per
draft (2 * (G + 1)) + abstain and finalize (2) = 3R + 2G + 7. The counters in the state enforce
this; `recursion_limit` is only a backstop. When it is left at its default, `run_pipeline` raises
it to fit the configured caps, so a large `max_rewrites` still ends in an abstention. A value set
explicitly (argument, environment or `.env`) is used as given.
"""

import json
import logging
import os
import time
import uuid
from typing import Any

from langgraph.graph import END, START, StateGraph

from corrective_rag.config import Settings
from corrective_rag.graph.nodes import (
    Searcher,
    make_nodes,
    route_after_grading,
    route_after_router,
    route_after_verification,
)
from corrective_rag.llm import StructuredLLM
from corrective_rag.schemas import FinalRAGOutput
from corrective_rag.state import RAGState, initial_state

logger = logging.getLogger("corrective_rag.pipeline")

LANGFUSE_KEYS = ("LANGFUSE_PUBLIC_KEY", "LANGFUSE_SECRET_KEY")


def max_steps(max_rewrites: int, max_regenerations: int) -> int:
    """Node runs on the longest possible path (see the module docstring)."""
    return 3 * max_rewrites + 2 * max_regenerations + 7


# Spare steps above the longest path, so the backstop never fires before the counters do.
RECURSION_MARGIN = 5


def effective_recursion_limit(settings: Settings) -> int:
    """The limit to run with: an explicit setting as given, else one that fits the caps."""
    if "recursion_limit" in settings.model_fields_set:
        return settings.recursion_limit
    longest = max_steps(settings.max_rewrites, settings.max_regenerations)
    return max(settings.recursion_limit, longest + RECURSION_MARGIN)


def build_graph(llm: StructuredLLM, store: Searcher, settings: Settings) -> Any:
    """Compile the corrective RAG graph with its dependencies bound into the nodes."""
    graph = StateGraph(RAGState)
    for name, node in make_nodes(llm, store, settings).items():
        graph.add_node(name, node)

    graph.add_edge(START, "route_query")
    graph.add_conditional_edges(
        "route_query",
        route_after_router,
        {"direct_answer": "direct_answer", "retrieve": "retrieve"},
    )
    graph.add_edge("direct_answer", "finalize_output")
    graph.add_edge("retrieve", "grade_documents")
    graph.add_conditional_edges(
        "grade_documents",
        route_after_grading,
        {
            "generate_answer": "generate_answer",
            "rewrite_query": "rewrite_query",
            "abstain": "abstain",
        },
    )
    graph.add_edge("rewrite_query", "retrieve")
    graph.add_edge("generate_answer", "verify_grounding")
    graph.add_conditional_edges(
        "verify_grounding",
        route_after_verification,
        {
            "finalize_output": "finalize_output",
            "generate_answer": "generate_answer",
            "abstain": "abstain",
        },
    )
    graph.add_edge("abstain", "finalize_output")
    graph.add_edge("finalize_output", END)
    return graph.compile()


def langfuse_callbacks() -> list[Any]:
    """A Langfuse handler if both keys are set and the optional extra is installed, else none.

    The import is lazy so that nothing loads Langfuse unless it is configured.
    """
    if not all(os.environ.get(key) for key in LANGFUSE_KEYS):
        return []
    try:
        from langfuse.langchain import CallbackHandler
    except ImportError:
        logger.warning(
            "Langfuse keys are set but the 'observability' extra is not installed; "
            "falling back to JSON logging."
        )
        return []
    return [CallbackHandler()]


def _summary(update: dict[str, Any]) -> dict[str, Any]:
    """A node's state update reduced to small JSON-safe values."""
    summary: dict[str, Any] = {}
    for key, value in update.items():
        if key in ("retrieved_chunks", "relevant_chunks"):
            summary[key] = [chunk.chunk_id for chunk in value]
        elif key == "route":
            summary["route"] = value.action
        elif key == "draft_answer":
            summary["cited_chunk_ids"] = value.cited_chunk_ids
        elif key == "grounding":
            summary["grounding"] = value.model_dump()
        elif key == "final_output":
            summary["status"] = value.status
            summary["run_metrics"] = value.run_metrics
        else:
            summary[key] = value
    return summary


def run_pipeline(
    question: str,
    llm: StructuredLLM,
    store: Searcher,
    settings: Settings,
    *,
    graph: Any | None = None,
) -> FinalRAGOutput:
    """Run one question through the graph and return its `FinalRAGOutput`.

    Pass `graph` (from `build_graph` with the same dependencies) to reuse a compiled graph over
    many questions. Without Langfuse keys every node run is logged as one JSON line at INFO on
    the `corrective_rag.pipeline` logger.
    """
    compiled = graph if graph is not None else build_graph(llm, store, settings)
    callbacks = langfuse_callbacks()
    config: dict[str, Any] = {"recursion_limit": effective_recursion_limit(settings)}
    if callbacks:
        config["callbacks"] = callbacks
    log_json = not callbacks and logger.isEnabledFor(logging.INFO)
    run_id = uuid.uuid4().hex

    state = initial_state(
        question,
        started_at=time.perf_counter(),
        max_rewrites=settings.max_rewrites,
        max_regenerations=settings.max_regenerations,
    )
    output: FinalRAGOutput | None = None
    step = 0
    for event in compiled.stream(state, config=config, stream_mode="updates"):
        for node, update in event.items():
            if not isinstance(update, dict):
                continue
            step += 1
            output = update.get("final_output", output)
            if log_json:
                record = {"event": "node", "run_id": run_id, "step": step, "node": node}
                logger.info(json.dumps({**record, **_summary(update)}, default=str))

    if output is None:
        raise RuntimeError("The graph ended without producing a final output.")
    if log_json:
        record = {
            "event": "run_complete",
            "run_id": run_id,
            "steps": step,
            "status": output.status,
            "rewrites_used": output.rewrites_used,
            **output.run_metrics,
        }
        logger.info(json.dumps(record, default=str))
    return output
