"""LangGraph state."""

from typing import TypedDict

from corrective_rag.schemas import (
    DocumentChunk,
    DraftAnswer,
    FinalRAGOutput,
    GroundingReport,
    RouteDecision,
)


class RAGState(TypedDict):
    original_query: str
    current_query: str
    route: RouteDecision | None
    retrieved_chunks: list[DocumentChunk]
    relevant_chunks: list[DocumentChunk]
    rewrite_count: int
    max_rewrites: int
    regeneration_count: int
    max_regenerations: int
    draft_answer: DraftAnswer | None
    grounding: GroundingReport | None
    final_output: FinalRAGOutput | None
    started_at: float  # time.perf_counter() at the start of the run
    llm_calls: int  # plain counter: a node that calls the LLM returns the old value + 1


def initial_state(
    question: str, *, started_at: float, max_rewrites: int = 2, max_regenerations: int = 1
) -> RAGState:
    return RAGState(
        original_query=question,
        current_query=question,
        route=None,
        retrieved_chunks=[],
        relevant_chunks=[],
        rewrite_count=0,
        max_rewrites=max_rewrites,
        regeneration_count=0,
        max_regenerations=max_regenerations,
        draft_answer=None,
        grounding=None,
        final_output=None,
        started_at=started_at,
        llm_calls=0,
    )
