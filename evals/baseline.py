"""Naive single-pass RAG: retrieve top-k once, generate, check with the same verifier.

No routing, grading, rewriting or regeneration. The draft is the answer whether or not it is
grounded; the verifier's report is only recorded, so the eval can count how often it fails.
"""

import time

from corrective_rag.config import Settings
from corrective_rag.graph.nodes import Searcher
from corrective_rag.llm import StructuredLLM
from corrective_rag.prompts import CANNOT_ANSWER, generate_messages
from corrective_rag.schemas import DraftAnswer, FinalRAGOutput
from corrective_rag.verifier.grounding import extract_citation_ids, llm_judge, verify


def declined(draft: DraftAnswer) -> bool:
    """A draft declines only when it is the fixed refusal or has no answer text.

    A substantive answer that lists no sources is not a refusal: it counts as answered and
    goes to the verifier, which reports it as not grounded.
    """
    return draft.answer.strip() in ("", CANNOT_ANSWER)


def run_baseline(
    question: str, llm: StructuredLLM, store: Searcher, settings: Settings
) -> FinalRAGOutput:
    """Answer `question` in one pass. `status` is `abstained` only if the draft declines."""
    started = time.perf_counter()
    llm_calls = 1
    chunks = store.search(question, settings.top_k)
    draft = llm.structured(DraftAnswer, generate_messages(question, chunks))

    if declined(draft):
        status, grounding, citations = "abstained", None, []
    else:
        calls = {"n": 0}
        inner = llm_judge(llm)

        def judge(answer: DraftAnswer, cited: list) -> list[str]:
            calls["n"] += 1
            return inner(answer, cited)

        grounding = verify(draft, chunks, judge, settings.min_coverage)
        llm_calls += calls["n"]
        by_id = {chunk.chunk_id: chunk for chunk in chunks}
        citations = [by_id[cid] for cid in extract_citation_ids(draft.answer) if cid in by_id]
        status = "answered"

    return FinalRAGOutput(
        status=status,
        answer=draft.answer,
        citations=citations,
        rewrites_used=0,
        grounding=grounding,
        run_metrics={
            "latency_ms": round((time.perf_counter() - started) * 1000, 3),
            "chunks_retrieved": len(chunks),
            "llm_calls": llm_calls,
        },
    )
