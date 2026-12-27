"""Structured-output LLMs: a live provider wrapper and an offline rule-based mock."""

import json
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Protocol, TypeVar

from pydantic import BaseModel

from corrective_rag.config import Settings
from corrective_rag.prompts import CANNOT_ANSWER
from corrective_rag.retrieval.embedder import STOPWORDS, content_tokens, stem, words
from corrective_rag.schemas import (
    ChunkGrade,
    DraftAnswer,
    FaithfulnessJudgement,
    GradeBatch,
    RewriteOutput,
    RouteDecision,
)

T = TypeVar("T", bound=BaseModel)


class StructuredLLM(Protocol):
    def structured(self, schema: type[T], messages: list[dict[str, str]]) -> T: ...


class LiveLLM:
    """Hosted chat model chosen by `llm_provider` and `llm_model`."""

    def __init__(self, settings: Settings) -> None:
        from langchain.chat_models import init_chat_model

        self._model = init_chat_model(f"{settings.llm_provider}:{settings.llm_model}")
        self.calls = 0

    def structured(self, schema: type[T], messages: list[dict[str, str]]) -> T:
        self.calls += 1
        result = self._model.with_structured_output(schema, method="json_schema").invoke(messages)
        return schema.model_validate(result)


# --- Text helpers for the mock ---

_LABEL = re.compile(r"^(QUESTION|QUERY|CHUNKS|ANSWER|FEEDBACK):[ \t]*", re.MULTILINE)
_CHUNK_START = re.compile(r"^\[([^\[\]\s]+)\][ \t]*", re.MULTILINE)
# Same citation grammar as verifier.grounding (which imports this module, so it cannot be shared
# from there): one bracket may hold several ids separated by commas or semicolons.
_ID = r"[^\[\]\s,;]+#[^\[\]\s,;]+"
_CITATION = re.compile(rf"\s*\[\s*{_ID}(?:\s*[,;]\s*{_ID})*\s*\]")
_CITATION_ID = re.compile(_ID)
_SENTENCE_END = re.compile(r"(?<=[.!?])(?<!\bRs\.)(?<!\bNo\.)\s+(?=[A-Z0-9\"'(\[])")
_BULLET = re.compile(r"^(?:[-*+]|\d+[.)])\s+")
_LINK = re.compile(r"\[([^\]]+)\]\([^)]*\)")


def _blocks(messages: list[dict[str, str]]) -> dict[str, str]:
    """Split the last user message into its labelled blocks."""
    text = next((m["content"] for m in reversed(messages) if m["role"] == "user"), "")
    parts = _LABEL.split(text)
    return {label: body.strip() for label, body in zip(parts[1::2], parts[2::2], strict=True)}


def _chunks(block: str) -> dict[str, str]:
    parts = _CHUNK_START.split(block)
    return dict(zip(parts[1::2], parts[2::2], strict=True))


def _sentences(text: str) -> list[str]:
    """Sentences of a markdown text: headings and table rows are dropped, wrapped lines joined."""
    paragraphs = [""]
    for raw in _LINK.sub(r"\1", text).replace("**", "").splitlines():
        line = raw.strip()
        if not line or line[0] in "#|":
            paragraphs.append("")
        elif _BULLET.match(line):
            paragraphs.append(_BULLET.sub("", line))
        else:
            paragraphs[-1] = f"{paragraphs[-1]} {line}".strip()
    return [s for p in paragraphs if p for s in _SENTENCE_END.split(p)]


def _overlap(needles: set[str], haystack: set[str]) -> float:
    """Share of `needles` found in `haystack`."""
    return len(needles & haystack) / len(needles) if needles else 0.0


def _claim_key(sentence: str) -> str:
    return " ".join(words(_CITATION.sub("", sentence)))


class MockLLM:
    """Deterministic stand-in for an LLM. Every rule uses only the text of the messages.

    - `fail_first_citation`: drafts written without a FEEDBACK block cite an invented id, so
      recovery needs a regeneration that really passes the feedback on.
    - `fail_every_citation`: all drafts do, including regenerated ones.
    """

    INVENTED_ID = "invented-source#99"
    DIRECT_REPLY = (
        "Hello! I answer questions about the indexed documents and cite the passages I use."
    )
    DIRECT_PHRASES = (
        "good morning", "good afternoon", "good evening", "how are you", "who are you",
        "what are you", "what can you do", "what do you do", "how do you work",
        "what can you help me with", "what can i ask you", "what can i ask", "thank you",
        "thanks", "hello", "hey", "hi", "goodbye", "bye",
    )  # fmt: skip

    def __init__(
        self,
        synonyms: Mapping[str, str] | None = None,
        *,
        synonyms_path: str | Path | None = None,
        relevance_threshold: float = 0.5,
        support_threshold: float = 0.6,
        fail_first_citation: bool = False,
        fail_every_citation: bool = False,
    ) -> None:
        self.synonyms = dict(synonyms or {})
        if synonyms_path is not None and Path(synonyms_path).is_file():
            self.synonyms |= json.loads(Path(synonyms_path).read_text(encoding="utf-8"))
        self.relevance_threshold = relevance_threshold
        self.support_threshold = support_threshold
        self.fail_first_citation = fail_first_citation
        self.fail_every_citation = fail_every_citation
        self.calls = 0

    def structured(self, schema: type[T], messages: list[dict[str, str]]) -> T:
        rules = {
            RouteDecision: self._route,
            GradeBatch: self._grade,
            RewriteOutput: self._rewrite,
            DraftAnswer: self._draft,
            FaithfulnessJudgement: self._judge,
        }
        if schema not in rules:
            raise TypeError(f"MockLLM has no rule for {schema.__name__}")
        self.calls += 1
        return rules[schema](_blocks(messages))

    def _route(self, blocks: dict[str, str]) -> RouteDecision:
        """Direct only if a known phrase matches and no content words are left without it."""
        text = " ".join(words(blocks.get("QUESTION", "")))
        rest = text
        for phrase in self.DIRECT_PHRASES:
            rest = re.sub(rf"\b{phrase}\b", " ", rest)
        if rest != text and not content_tokens(rest):
            return RouteDecision(action="direct_answer", reason="Greeting or meta question.")
        return RouteDecision(action="retrieve", reason="Needs the document collection.")

    def _grade(self, blocks: dict[str, str]) -> GradeBatch:
        question = set(content_tokens(blocks.get("QUESTION", "")))
        grades = []
        for chunk_id, text in _chunks(blocks.get("CHUNKS", "")).items():
            score = _overlap(question, set(content_tokens(text)))
            grades.append(
                ChunkGrade(
                    chunk_id=chunk_id,
                    is_relevant=score > 0 and score >= self.relevance_threshold,
                    reason=f"{score:.0%} of the question's terms appear in the chunk.",
                )
            )
        return GradeBatch(grades=grades)

    def _rewrite(self, blocks: dict[str, str]) -> RewriteOutput:
        query = blocks.get("QUERY") or blocks.get("QUESTION", "")
        stems = [stem(word) for word in words(query)]
        padded = f" {' '.join(stems)} "
        added = []
        for term, expansion in self.synonyms.items():
            key = " ".join(stem(word) for word in words(term))
            is_new = not set(content_tokens(expansion)) <= set(stems)
            if key and f" {key} " in padded and is_new:
                added.append(expansion)
        if added:
            return RewriteOutput(
                rewritten_query=" ".join([query, *added]), reason="Expanded known terms."
            )
        keywords = [w for w in words(query) if w not in STOPWORDS and w != "information"]
        return RewriteOutput(
            rewritten_query=" ".join(["information about", *keywords]),
            reason="No known terms to expand; reduced the query to its keywords.",
        )

    def _draft(self, blocks: dict[str, str]) -> DraftAnswer:
        if "CHUNKS" not in blocks:
            return DraftAnswer(answer=self.DIRECT_REPLY, cited_chunk_ids=[])

        question = set(content_tokens(blocks.get("QUESTION", "")))
        feedback = blocks.get("FEEDBACK")
        rejected = {_claim_key(line) for line in (feedback or "").splitlines()}
        picked: list[tuple[str, str]] = []
        for chunk_id, text in _chunks(blocks["CHUNKS"]).items():
            candidates = [s for s in _sentences(text) if _claim_key(s) not in rejected]
            scores = [_overlap(question, set(content_tokens(s))) for s in candidates]
            if scores and max(scores) > 0:
                picked.append((chunk_id, candidates[scores.index(max(scores))]))
        if not picked:
            return DraftAnswer(answer=CANNOT_ANSWER, cited_chunk_ids=[])

        if self.fail_every_citation or (self.fail_first_citation and feedback is None):
            picked[0] = (self.INVENTED_ID, picked[0][1])
        parts = [f"{s[0].upper()}{s[1:].rstrip(' .!?:;')} [{cid}]." for cid, s in picked]
        return DraftAnswer(answer=" ".join(parts), cited_chunk_ids=[cid for cid, _ in picked])

    def _judge(self, blocks: dict[str, str]) -> FaithfulnessJudgement:
        """A sentence is compared with the chunks it cites, or with all chunks if it cites none."""
        chunks = {
            cid: set(content_tokens(text))
            for cid, text in _chunks(blocks.get("CHUNKS", "")).items()
        }
        unsupported = []
        for sentence in _sentences(blocks.get("ANSWER", "")):
            cited = [
                cid
                for bracket in _CITATION.findall(sentence)
                for cid in _CITATION_ID.findall(bracket)
            ] or list(chunks)
            claim = _CITATION.sub("", sentence)
            tokens = set(content_tokens(claim))
            evidence = set().union(*(chunks.get(cid, set()) for cid in cited))
            if tokens and _overlap(tokens, evidence) < self.support_threshold:
                unsupported.append(claim)
        return FaithfulnessJudgement(unsupported_claims=unsupported)


def get_llm(settings: Settings) -> StructuredLLM:
    if settings.mode == "mock":
        return MockLLM(synonyms_path=Path(settings.data_dir) / "mock_synonyms.json")
    return LiveLLM(settings)
