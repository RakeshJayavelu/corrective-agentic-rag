"""Eval metrics on hand-made results, and the single-pass baseline."""

import pytest

from corrective_rag.config import Settings
from corrective_rag.llm import MockLLM
from corrective_rag.prompts import CANNOT_ANSWER
from corrective_rag.retrieval.embedder import MockEmbedder
from corrective_rag.retrieval.vector_store import VectorStore
from corrective_rag.schemas import DocumentChunk, DraftAnswer, FinalRAGOutput, GroundingReport
from evals.baseline import run_baseline
from evals.run_eval import (
    CORRECTNESS_THRESHOLD,
    ItemResult,
    compute_metrics,
    format_table,
    judge_correct,
    rate,
    to_result,
    token_overlap,
)


def item(
    category: str,
    status: str,
    *,
    valid: bool = True,
    grounded: bool = True,
    correct: bool = True,
    rewrites: int = 0,
    latency_s: float = 1.0,
    llm_calls: int = 2,
) -> ItemResult:
    return ItemResult(
        id=f"{category}-x",
        category=category,
        expected_status="abstained" if category == "unanswerable" else "answered",
        status=status,
        citations_valid=valid,
        grounded=grounded,
        correct=correct,
        rewrites=rewrites,
        latency_s=latency_s,
        llm_calls=llm_calls,
    )


RESULTS = [
    item("direct", "answered", llm_calls=4),
    item("direct", "answered", valid=False, grounded=False, correct=False, llm_calls=4),
    item("direct", "abstained", rewrites=2, latency_s=3.0, llm_calls=8),
    item("vague", "answered", rewrites=1, latency_s=2.0, llm_calls=6),
    item("vague", "answered", grounded=False, llm_calls=4),
    item("unanswerable", "abstained", rewrites=2, latency_s=3.0, llm_calls=8),
    item("unanswerable", "answered", correct=False, llm_calls=4),
    item("unanswerable", "abstained", rewrites=2, latency_s=3.0, llm_calls=8),
]


def test_metrics_have_exact_counts_and_percentages():
    metrics = compute_metrics(RESULTS)
    # Five items were answered; one cites an invalid id and two are not grounded.
    assert metrics["citation_validity"] == {"count": 4, "total": 5, "pct": 80.0}
    assert metrics["groundedness"] == {"count": 3, "total": 5, "pct": 60.0}
    assert metrics["abstention_accuracy"] == {"count": 2, "total": 3, "pct": 66.7}
    assert metrics["answered_rate"] == {"count": 4, "total": 5, "pct": 80.0}
    # The abstained answerable item counts against correctness: 3 of 5, not 3 of 4.
    assert metrics["answer_correctness"] == {"count": 3, "total": 5, "pct": 60.0}
    assert metrics["vague_answered_after_rewrite"] == {"count": 1, "total": 2, "pct": 50.0}
    assert metrics["avg_rewrites"] == pytest.approx(7 / 8)
    assert metrics["avg_latency_s"] == pytest.approx(15 / 8)
    assert metrics["avg_llm_calls"] == pytest.approx(46 / 8)


def test_always_abstaining_scores_zero_on_answered_rate():
    results = [item("direct", "abstained"), item("vague", "abstained")]
    results.append(item("unanswerable", "abstained"))
    metrics = compute_metrics(results)
    assert metrics["abstention_accuracy"] == {"count": 1, "total": 1, "pct": 100.0}
    assert metrics["answered_rate"] == {"count": 0, "total": 2, "pct": 0.0}
    assert metrics["answer_correctness"]["count"] == 0
    # Nothing was answered, so there is no rate to report rather than a made-up 0% or 100%.
    assert metrics["citation_validity"] == {"count": 0, "total": 0, "pct": None}
    assert metrics["groundedness"] == {"count": 0, "total": 0, "pct": None}


def test_rate_rounds_to_one_decimal_and_handles_an_empty_group():
    assert rate(19, 22) == {"count": 19, "total": 22, "pct": 86.4}
    assert rate(0, 0) == {"count": 0, "total": 0, "pct": None}


def test_token_overlap_is_the_share_of_reference_words_found():
    reference = "Refunds reach the card within ten days."
    assert token_overlap(reference, "Refunds reach the card within ten days [refund#01].") == 1.0
    assert token_overlap(reference, "The weather is sunny.") == 0.0
    partial = token_overlap(reference, "Refunds reach the card eventually.")
    assert 0.0 < partial < 1.0
    assert token_overlap("", "anything") == 0.0


def test_table_shows_raw_counts_next_to_percentages_for_both_systems():
    metrics = compute_metrics(RESULTS)
    empty = compute_metrics([item("direct", "abstained")])
    lines = format_table({"baseline": empty, "corrective": metrics}).splitlines()
    assert len(lines) == 4
    assert lines[0].startswith("| System | Citation Validity | Groundedness |")
    assert lines[2].startswith("| Baseline RAG | n/a (0/0) | n/a (0/0) | n/a (0/0) | 0.0% (0/1) |")
    assert lines[3].startswith(
        "| Corrective Agentic RAG | 80.0% (4/5) | 60.0% (3/5) | 66.7% (2/3) | 80.0% (4/5) | "
        "60.0% (3/5) | 0.88 | 1.88 | 5.75 |"
    )


def test_to_result_reads_validity_and_grounding_from_the_report():
    report = GroundingReport(
        is_grounded=False,
        invalid_citation_ids=["ghost#01"],
        unsupported_claims=[],
        citation_coverage_ratio=0.5,
    )
    output = FinalRAGOutput(
        status="answered",
        answer="x [ghost#01].",
        citations=[],
        rewrites_used=1,
        grounding=report,
        run_metrics={"latency_ms": 1500.0, "llm_calls": 3},
    )
    entry = {"id": "q1", "category": "vague", "expected_status": "answered"}
    result = to_result(entry, output, correct=True)
    assert (result.citations_valid, result.grounded) == (False, False)
    assert (result.rewrites, result.latency_s, result.llm_calls) == (1, 1.5, 3)

    declined = output.model_copy(update={"status": "abstained", "grounding": None})
    result = to_result(entry, declined, correct=False)
    assert (result.status, result.citations_valid, result.grounded) == ("abstained", False, False)


# --- baseline ---

CHUNKS = [
    DocumentChunk(
        chunk_id="refund-policy#01",
        source="refund-policy.md",
        text="A refund must be requested within 30 days of the purchase date.",
        score=0.0,
    ),
    DocumentChunk(
        chunk_id="fees#01",
        source="fees.md",
        text="An instant withdrawal costs 1.5% of the amount.",
        score=0.0,
    ),
]


class CountingStore:
    def __init__(self, store: VectorStore) -> None:
        self.store = store
        self.queries: list[str] = []

    def search(self, query: str, top_k: int) -> list[DocumentChunk]:
        self.queries.append(query)
        return self.store.search(query, top_k)


SETTINGS = Settings(
    _env_file=None,
    mode="mock",
    collection="corpus",
    top_k=5,
    max_rewrites=2,
    max_regenerations=1,
    min_coverage=1.0,
)


@pytest.fixture
def store():
    vector_store = VectorStore(SETTINGS, MockEmbedder(), location=":memory:")
    vector_store.ingest(CHUNKS)
    yield CountingStore(vector_store)
    vector_store.close()


def test_baseline_answers_in_one_pass_with_the_shared_verifier(store):
    llm = MockLLM()
    question = "Within how many days must a refund be requested?"
    output = run_baseline(question, llm, store, SETTINGS)

    assert output.status == "answered"
    assert "30 days" in output.answer
    assert "refund-policy#01" in [chunk.chunk_id for chunk in output.citations]
    assert output.grounding is not None and output.grounding.is_grounded
    assert output.rewrites_used == 0
    assert store.queries == [question]  # one retrieval, never a rewrite
    assert llm.calls == 2  # generate + faithfulness judge; no router, grader or rewriter
    assert output.run_metrics["llm_calls"] == 2


def test_baseline_declines_when_the_draft_cannot_answer(store):
    llm = MockLLM()
    output = run_baseline("Zebra xylophone quasar?", llm, store, SETTINGS)

    assert output.status == "abstained"
    assert output.answer == CANNOT_ANSWER
    assert output.citations == []
    assert output.grounding is None
    assert len(store.queries) == 1
    assert llm.calls == 1  # nothing to verify, so the judge is not called
    assert output.run_metrics["llm_calls"] == 1


def test_baseline_keeps_an_ungrounded_draft_and_reports_it(store):
    """Unlike the corrective pipeline, the baseline has no retry: a bad citation stays."""
    llm = MockLLM(fail_every_citation=True)
    question = "Within how many days must a refund be requested?"
    output = run_baseline(question, llm, store, SETTINGS)

    assert output.status == "answered"
    assert output.grounding is not None
    assert not output.grounding.is_grounded
    assert output.grounding.invalid_citation_ids == [MockLLM.INVENTED_ID]
    assert len(store.queries) == 1


class UncitedLLM:
    """Writes a confident draft with no sources; every other call goes to the real mock."""

    ANSWER = "Jane Austen wrote Pride and Prejudice in 1813."

    def __init__(self) -> None:
        self.inner = MockLLM()

    def structured(self, schema, messages):
        if schema is DraftAnswer:
            return DraftAnswer(answer=self.ANSWER, cited_chunk_ids=[])
        return self.inner.structured(schema, messages)


def test_baseline_counts_a_substantive_uncited_draft_as_answered_and_not_grounded(store):
    """An invented answer without sources is not an abstention: the verifier must see it."""
    output = run_baseline("Who wrote Pride and Prejudice?", UncitedLLM(), store, SETTINGS)

    assert output.status == "answered"
    assert output.answer == UncitedLLM.ANSWER
    assert output.citations == []
    assert output.grounding is not None
    assert not output.grounding.is_grounded

    unanswerable = {"id": "u-1", "category": "unanswerable", "expected_status": "abstained"}
    result = to_result(unanswerable, output, correct=False)
    assert result.status == "answered" and not result.grounded
    assert result.citations_valid is False
    metrics = compute_metrics([result])
    assert metrics["citation_validity"]["count"] == 0
    assert metrics["citation_validity"]["total"] == 1
    assert metrics["abstention_accuracy"]["count"] == 0
    assert metrics["abstention_accuracy"]["total"] == 1


def test_baseline_treats_an_empty_draft_as_a_refusal(store):
    class EmptyLLM(UncitedLLM):
        ANSWER = "   "

    output = run_baseline("Who wrote Pride and Prejudice?", EmptyLLM(), store, SETTINGS)
    assert output.status == "abstained"
    assert output.grounding is None


# --- judge_correct (mock mode: token overlap with the reference answer) ---

REFERENCE_ITEM = {
    "question": "What do the fruit stalls sell?",
    "reference_answer": "apples bananas cherries grapes lemons",
}


def answered(text: str, status: str = "answered") -> FinalRAGOutput:
    return FinalRAGOutput(
        status=status, answer=text, citations=[], rewrites_used=0, grounding=None, run_metrics={}
    )


@pytest.mark.parametrize(
    ("answer", "expected"),
    [
        ("apples bananas cherries grapes lemons", True),  # 5/5
        ("apples bananas cherries", True),  # 3/5 = 0.6, exactly at the threshold
        ("apples bananas", False),  # 2/5, below it
        ("mangoes and pears", False),  # 0/5
    ],
)
def test_judge_correct_mock_uses_the_overlap_threshold(answer, expected):
    assert CORRECTNESS_THRESHOLD == 0.6
    llm = MockLLM()
    assert judge_correct(llm, "mock", REFERENCE_ITEM, answered(answer)) is expected
    assert llm.calls == 0  # mock mode never asks a model to judge


def test_judge_correct_is_false_for_an_output_that_did_not_answer():
    full = REFERENCE_ITEM["reference_answer"]
    assert judge_correct(MockLLM(), "mock", REFERENCE_ITEM, answered(full)) is True
    assert judge_correct(MockLLM(), "mock", REFERENCE_ITEM, answered(full, "abstained")) is False


@pytest.mark.parametrize("reference", [None, ""])
def test_judge_correct_is_false_without_a_reference_answer(reference):
    item_without = {"question": "Who wrote it?", "reference_answer": reference}
    assert judge_correct(MockLLM(), "mock", item_without, answered("anything at all")) is False
    assert judge_correct(MockLLM(), "mock", {"question": "x"}, answered("anything")) is False
