"""Grounding checks for a draft answer.

The citation checks are pure functions of the draft and the relevant chunks. Faithfulness is
delegated to a `judge` callable, so the graph and the baseline share this code and tests can
inject their own judge.
"""

import re
from collections.abc import Callable, Sequence

from corrective_rag.llm import StructuredLLM
from corrective_rag.prompts import judge_messages
from corrective_rag.schemas import (
    DocumentChunk,
    DraftAnswer,
    FaithfulnessJudgement,
    GroundingReport,
)

Judge = Callable[[DraftAnswer, list[DocumentChunk]], list[str]]

# Chunk ids look like "<doc-slug>#<nn>"; requiring "#" keeps markdown links and "[1]" out.
# One bracket may hold several ids separated by commas or semicolons: "[a#01, b#02]".
_ID = r"[^\[\]\s,;]+#[^\[\]\s,;]+"
_BRACKET = rf"\[\s*{_ID}(?:\s*[,;]\s*{_ID})*\s*\]"
_ID_RE = re.compile(_ID)
_CITATION = re.compile(_BRACKET)
_LEADING_CITATIONS = re.compile(rf"^(?:{_BRACKET}[\s.,;:]*)+")
_BOUNDARY = re.compile(r"(?<=[.!?])\s+")
_LAST_TOKEN = re.compile(r"([A-Za-z]+(?:\.[A-Za-z]+)*)\.$")
_ABBREVIATIONS = frozenset(
    {"rs", "approx", "eg", "ie", "vs", "etc", "mr", "mrs", "ms", "dr", "inc", "ltd", "incl",
     "excl", "fig", "cf"}
)  # fmt: skip
_BULLET = re.compile(r"^(?:[-*+]|\d+[.)])\s+")
_WORD = re.compile(r"\w")
_WORDS = re.compile(r"\w+")


def _unique(ids: Sequence[str]) -> list[str]:
    return list(dict.fromkeys(ids))


def _cited_ids(text: str) -> list[str]:
    """Every id cited inline, with repeats, reading "[a#01, b#02]" as two citations."""
    return [cid for bracket in _CITATION.findall(text) for cid in _ID_RE.findall(bracket)]


def extract_citation_ids(text: str) -> list[str]:
    """Chunk ids cited inline as `[chunk_id]`, in order of first appearance, without repeats."""
    return _unique(_cited_ids(text))


def _ends_sentence(before: str, after: str) -> bool:
    """Is the punctuation that ends `before` a sentence end, given the text `after` it?"""
    token = _LAST_TOKEN.search(before)
    if token is None:  # "!", "?", or a full stop after a digit, bracket or symbol
        return True
    word = token.group(1).lower()
    pieces = word.split(".")
    if word in _ABBREVIATIONS or (len(pieces) > 1 and all(len(p) == 1 for p in pieces)):
        return False  # "approx.", "vs.", "etc.", and dotted forms such as "e.g." or "U.S."
    return not (word == "no" and after[:1].isdigit())  # "No. 5" is a number, not an answer


def _split_line(line: str) -> list[str]:
    parts: list[str] = []
    start = 0
    for gap in _BOUNDARY.finditer(line):
        if _ends_sentence(line[start : gap.start()], line[gap.end() :]):
            parts.append(line[start : gap.start()])
            start = gap.end()
    parts.append(line[start:])
    return parts


def split_sentences(text: str) -> list[str]:
    """Sentences of an answer, each keeping its citations.

    Rules:
    - Lines and bullets are separate sentences.
    - A sentence ends at ".", "!" or "?" followed by whitespace, whatever the next character is
      ("$5 is charged." and a lower-case start are sentences too), so an uncited claim always
      lowers coverage.
    - Common abbreviations ("approx.", "e.g.", "vs.", "etc.", "Rs.", "No. 5") do not end one.
    - A bare "Yes." or "No." with no citation of its own makes no claim: it is joined to the
      sentence that follows it. With nothing after it, it stays an (uncited) sentence.
    - A citation written after the full stop ("Claim. [doc#01] Next claim.") belongs to the
      sentence before it.
    """
    sentences: list[str] = []
    opener = ""
    for raw in text.splitlines():
        line = _BULLET.sub("", raw.strip())
        for part in _split_line(line):
            part = part.strip()
            if opener:
                part = f"{opener} {part}".strip()
                opener = ""
            lead = _LEADING_CITATIONS.match(part)
            if lead and sentences:
                sentences[-1] = f"{sentences[-1]} {lead.group().strip()}"
                part = part[lead.end() :].strip()
            if not _WORD.search(_CITATION.sub("", part)):
                continue
            if not _CITATION.search(part) and _WORDS.findall(part.lower()) in (["yes"], ["no"]):
                opener = part
            else:
                sentences.append(part)
    if opener:
        sentences.append(opener)
    return sentences


def check_citations(
    draft: DraftAnswer, relevant_chunks: Sequence[DocumentChunk]
) -> tuple[list[str], float]:
    """Return `(invalid_ids, coverage_ratio)`.

    `invalid_ids`: every id cited inline or listed in `cited_chunk_ids` that is not a relevant
    chunk. `coverage_ratio`: sentences with at least one valid inline citation / all sentences
    (0.0 for an answer with no sentences).
    """
    valid = {chunk.chunk_id for chunk in relevant_chunks}
    cited = _unique([*extract_citation_ids(draft.answer), *draft.cited_chunk_ids])
    invalid = [cid for cid in cited if cid not in valid]

    sentences = split_sentences(draft.answer)
    covered = sum(1 for s in sentences if any(cid in valid for cid in _cited_ids(s)))
    return invalid, (covered / len(sentences) if sentences else 0.0)


def verify(
    draft: DraftAnswer,
    relevant_chunks: Sequence[DocumentChunk],
    judge: Judge,
    min_coverage: float = 1.0,
) -> GroundingReport:
    """Grounded = every rule below holds.

    - no invalid id, inline or listed;
    - `cited_chunk_ids` is not empty (an empty list means "cannot answer");
    - every id listed in `cited_chunk_ids` is also cited inline, so the list never claims a
      source that supports no sentence;
    - at least one valid inline citation and coverage of at least `min_coverage`;
    - the judge finds no unsupported claim.

    The judge sees only the relevant chunks the draft validly cites inline. It is not called
    when there are none: such a draft already fails and there is nothing to judge against.
    """
    invalid, coverage = check_citations(draft, relevant_chunks)
    inline = set(extract_citation_ids(draft.answer))
    listed = set(draft.cited_chunk_ids)
    cited_chunks = [chunk for chunk in relevant_chunks if chunk.chunk_id in inline]
    unsupported = list(judge(draft, cited_chunks)) if cited_chunks else []
    return GroundingReport(
        is_grounded=bool(
            not invalid
            and listed
            and listed <= inline
            and cited_chunks
            and coverage >= min_coverage
            and not unsupported
        ),
        invalid_citation_ids=invalid,
        unsupported_claims=unsupported,
        citation_coverage_ratio=coverage,
    )


def llm_judge(llm: StructuredLLM) -> Judge:
    """A judge that asks `llm` once for the claims the cited chunks do not support."""

    def judge(draft: DraftAnswer, cited_chunks: list[DocumentChunk]) -> list[str]:
        messages = judge_messages(draft.answer, cited_chunks)
        return llm.structured(FaithfulnessJudgement, messages).unsupported_claims

    return judge
