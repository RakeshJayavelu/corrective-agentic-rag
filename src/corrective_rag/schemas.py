"""Pydantic models shared by the whole pipeline.

Models sent to an LLM as an output schema have no defaults and no numeric limits,
because OpenAI strict mode rejects both.
"""

from typing import Any, Literal

from pydantic import BaseModel, Field


class DocumentChunk(BaseModel):
    chunk_id: str
    source: str
    text: str
    score: float


# --- LLM-facing output schemas ---


class RouteDecision(BaseModel):
    action: Literal["retrieve", "direct_answer"]
    reason: str


class ChunkGrade(BaseModel):
    chunk_id: str
    is_relevant: bool
    reason: str


class GradeBatch(BaseModel):
    grades: list[ChunkGrade]


class RewriteOutput(BaseModel):
    rewritten_query: str
    reason: str


class DraftAnswer(BaseModel):
    """`answer` carries inline `[chunk_id]` citations; no cited ids means "cannot answer"."""

    answer: str
    cited_chunk_ids: list[str]


class FaithfulnessJudgement(BaseModel):
    unsupported_claims: list[str]


# --- Internal models ---


class GroundingReport(BaseModel):
    is_grounded: bool
    invalid_citation_ids: list[str]
    unsupported_claims: list[str]
    citation_coverage_ratio: float = Field(ge=0.0, le=1.0)


class FinalRAGOutput(BaseModel):
    status: Literal["answered", "abstained", "direct_answered"]
    answer: str
    citations: list[DocumentChunk]
    rewrites_used: int
    grounding: GroundingReport | None
    run_metrics: dict[str, Any]
