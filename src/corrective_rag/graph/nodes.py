"""The nine graph nodes and the routing functions.

Nodes are built by `make_nodes(llm, store, settings)` so nothing is imported as a global. Each
node takes the state and returns only the keys it changes. Routing functions are plain functions
of the state: they decide the next node and never change anything.
"""

import time
from collections.abc import Callable
from typing import Any, Literal, Protocol

from corrective_rag.config import Settings
from corrective_rag.llm import StructuredLLM
from corrective_rag.prompts import (
    direct_answer_messages,
    generate_messages,
    grade_messages,
    rewrite_messages,
    route_messages,
)
from corrective_rag.schemas import (
    DocumentChunk,
    DraftAnswer,
    FinalRAGOutput,
    GradeBatch,
    RewriteOutput,
    RouteDecision,
)
from corrective_rag.state import RAGState
from corrective_rag.verifier.grounding import extract_citation_ids, llm_judge, verify

Node = Callable[[RAGState], dict[str, Any]]

NODE_NAMES = (
    "route_query",
    "retrieve",
    "grade_documents",
    "rewrite_query",
    "generate_answer",
    "verify_grounding",
    "direct_answer",
    "abstain",
    "finalize_output",
)

ABSTAIN_NO_EVIDENCE = (
    "I cannot answer this question: the indexed documents do not contain sufficient verified "
    "information about it. No relevant passage was found after {searches} search attempt(s)."
)
ABSTAIN_UNVERIFIED = (
    "I cannot answer this question: the indexed documents do not contain sufficient verified "
    "information about it. The passages I found did not yield an answer whose citations and "
    "claims could be verified, so I am not giving one."
)


class Searcher(Protocol):
    """The part of `VectorStore` the graph needs."""

    def search(self, query: str, top_k: int) -> list[DocumentChunk]: ...


# --- routing: plain functions of the state ---


def route_after_router(state: RAGState) -> Literal["direct_answer", "retrieve"]:
    """Retrieval is the default: only an explicit direct_answer decision skips it."""
    route = state["route"]
    if route is not None and route.action == "direct_answer":
        return "direct_answer"
    return "retrieve"


def route_after_grading(
    state: RAGState,
) -> Literal["generate_answer", "rewrite_query", "abstain"]:
    if state["relevant_chunks"]:
        return "generate_answer"
    if state["rewrite_count"] < state["max_rewrites"]:
        return "rewrite_query"
    return "abstain"


def route_after_verification(
    state: RAGState,
) -> Literal["finalize_output", "generate_answer", "abstain"]:
    grounding = state["grounding"]
    if grounding is not None and grounding.is_grounded:
        return "finalize_output"
    if state["regeneration_count"] < state["max_regenerations"]:
        return "generate_answer"
    return "abstain"


# --- helpers ---


def merge_chunks(kept: list[DocumentChunk], new: list[DocumentChunk]) -> list[DocumentChunk]:
    """`kept` followed by the chunks of `new` whose chunk_id is not there yet."""
    merged = {chunk.chunk_id: chunk for chunk in kept}
    for chunk in new:
        merged.setdefault(chunk.chunk_id, chunk)
    return list(merged.values())


def cited_chunks(draft: DraftAnswer, relevant: list[DocumentChunk]) -> list[DocumentChunk]:
    """The relevant chunks the answer cites inline, in order of first citation."""
    by_id = {chunk.chunk_id: chunk for chunk in relevant}
    return [by_id[cid] for cid in extract_citation_ids(draft.answer) if cid in by_id]


def _run_metrics(state: RAGState) -> dict[str, Any]:
    return {
        "latency_ms": round((time.perf_counter() - state["started_at"]) * 1000, 3),
        # Size of the last retrieval pass; earlier passes are replaced on a rewrite.
        "chunks_retrieved": len(state["retrieved_chunks"]),
        "chunks_kept": len(state["relevant_chunks"]),
        "llm_calls": state["llm_calls"],
        "regenerations_used": state["regeneration_count"],
    }


# --- node factory ---


def make_nodes(llm: StructuredLLM, store: Searcher, settings: Settings) -> dict[str, Node]:
    """Return the nine nodes by name, bound to `llm`, `store` and `settings`."""
    base_judge = llm_judge(llm)

    def route_query(state: RAGState) -> dict[str, Any]:
        route = llm.structured(RouteDecision, route_messages(state["original_query"]))
        return {"route": route, "llm_calls": state["llm_calls"] + 1}

    def retrieve(state: RAGState) -> dict[str, Any]:
        return {"retrieved_chunks": store.search(state["current_query"], settings.top_k)}

    def grade_documents(state: RAGState) -> dict[str, Any]:
        """One GradeBatch call per retrieval pass, always against the original query."""
        retrieved = state["retrieved_chunks"]
        if not retrieved:
            return {"relevant_chunks": list(state["relevant_chunks"])}
        batch = llm.structured(GradeBatch, grade_messages(state["original_query"], retrieved))
        # A chunk is kept only on an explicit true grade for its own id: a missing grade, or a
        # grade for an id that was not retrieved, keeps nothing.
        relevant_ids = {grade.chunk_id for grade in batch.grades if grade.is_relevant}
        newly_relevant = [chunk for chunk in retrieved if chunk.chunk_id in relevant_ids]
        return {
            "relevant_chunks": merge_chunks(state["relevant_chunks"], newly_relevant),
            "llm_calls": state["llm_calls"] + 1,
        }

    def rewrite_query(state: RAGState) -> dict[str, Any]:
        output = llm.structured(
            RewriteOutput, rewrite_messages(state["original_query"], state["current_query"])
        )
        return {
            "current_query": output.rewritten_query.strip() or state["current_query"],
            "rewrite_count": state["rewrite_count"] + 1,
            "llm_calls": state["llm_calls"] + 1,
        }

    def generate_answer(state: RAGState) -> dict[str, Any]:
        """A run with grounding feedback present is a regeneration and is counted as one."""
        feedback = state["grounding"]
        draft = llm.structured(
            DraftAnswer,
            generate_messages(state["original_query"], state["relevant_chunks"], feedback),
        )
        update: dict[str, Any] = {"draft_answer": draft, "llm_calls": state["llm_calls"] + 1}
        if feedback is not None:
            update["regeneration_count"] = state["regeneration_count"] + 1
        return update

    def verify_grounding(state: RAGState) -> dict[str, Any]:
        """Deterministic citation checks first; the judge runs only if there is something to
        judge against (see `verify`)."""
        draft = state["draft_answer"]
        if draft is None:
            raise RuntimeError("verify_grounding ran before generate_answer")
        judge_calls = 0

        def counting_judge(answer: DraftAnswer, chunks: list[DocumentChunk]) -> list[str]:
            nonlocal judge_calls
            judge_calls += 1
            return base_judge(answer, chunks)

        report = verify(draft, state["relevant_chunks"], counting_judge, settings.min_coverage)
        return {"grounding": report, "llm_calls": state["llm_calls"] + judge_calls}

    def direct_answer(state: RAGState) -> dict[str, Any]:
        draft = llm.structured(DraftAnswer, direct_answer_messages(state["original_query"]))
        return {"draft_answer": draft, "llm_calls": state["llm_calls"] + 1}

    def abstain(state: RAGState) -> dict[str, Any]:
        """An honest refusal. It keeps the last grounding report, if a draft was verified."""
        if state["relevant_chunks"]:
            answer = ABSTAIN_UNVERIFIED
        else:
            answer = ABSTAIN_NO_EVIDENCE.format(searches=state["rewrite_count"] + 1)
        return {
            "final_output": FinalRAGOutput(
                status="abstained",
                answer=answer,
                citations=[],
                rewrites_used=state["rewrite_count"],
                grounding=state["grounding"],
                run_metrics={},
            )
        }

    def finalize_output(state: RAGState) -> dict[str, Any]:
        """Package the result. `answered` is only ever given to a draft that passed grounding."""
        metrics = _run_metrics(state)
        route = state["route"]
        draft = state["draft_answer"]
        grounding = state["grounding"]
        abstained = state["final_output"]

        if abstained is not None:
            output = abstained.model_copy(update={"run_metrics": metrics})
        elif route is not None and route.action == "direct_answer" and draft is not None:
            output = FinalRAGOutput(
                status="direct_answered",
                answer=draft.answer,
                citations=[],
                rewrites_used=state["rewrite_count"],
                grounding=None,
                run_metrics=metrics,
            )
        elif draft is not None and grounding is not None and grounding.is_grounded:
            output = FinalRAGOutput(
                status="answered",
                answer=draft.answer,
                citations=cited_chunks(draft, state["relevant_chunks"]),
                rewrites_used=state["rewrite_count"],
                grounding=grounding,
                run_metrics=metrics,
            )
        else:  # never reached through the graph's edges; an unverified draft is not an answer
            output = FinalRAGOutput(
                status="abstained",
                answer=ABSTAIN_UNVERIFIED,
                citations=[],
                rewrites_used=state["rewrite_count"],
                grounding=grounding,
                run_metrics=metrics,
            )
        return {"final_output": output}

    return {
        "route_query": route_query,
        "retrieve": retrieve,
        "grade_documents": grade_documents,
        "rewrite_query": rewrite_query,
        "generate_answer": generate_answer,
        "verify_grounding": verify_grounding,
        "direct_answer": direct_answer,
        "abstain": abstain,
        "finalize_output": finalize_output,
    }
