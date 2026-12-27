"""Graph control flow: every path of the corrective loop, the caps and the routing functions.

Everything runs on `MockLLM` + `MockEmbedder` with an in-memory store and a five-chunk corpus.
Paths are read from the JSON log lines `run_pipeline` writes, one per node run.
"""

import json
import logging
import sys
import time
from dataclasses import dataclass

import pytest
from langgraph.errors import GraphRecursionError

from corrective_rag.config import Settings
from corrective_rag.graph.nodes import (
    NODE_NAMES,
    make_nodes,
    route_after_grading,
    route_after_router,
    route_after_verification,
)
from corrective_rag.graph.workflow import (
    build_graph,
    effective_recursion_limit,
    langfuse_callbacks,
    max_steps,
    run_pipeline,
)
from corrective_rag.llm import MockLLM
from corrective_rag.retrieval.embedder import MockEmbedder
from corrective_rag.retrieval.vector_store import VectorStore
from corrective_rag.schemas import (
    DocumentChunk,
    DraftAnswer,
    FaithfulnessJudgement,
    FinalRAGOutput,
    GradeBatch,
    GroundingReport,
    RewriteOutput,
    RouteDecision,
)
from corrective_rag.state import initial_state

CORPUS = {
    "refund-policy#01": (
        "Refunds for card payments are issued within 7 business days of approval. "
        "A refund is always sent back to the original payment method."
    ),
    "fees#01": "Merchant fees: every merchant pays merchant fees monthly.",
    "release-notes#01": "New dashboards, new reports and new exports were released.",
    "identity-verification#01": (
        "Identity verification, also called know your customer checks, is mandatory. "
        "The deadline for new merchants to complete identity verification is 30 days after "
        "signup. Accounts that miss it are paused until the documents are approved by the "
        "compliance team."
    ),
    "transfers#01": "International transfers settle in 3 business days.",
}
SYNONYMS = {"kyc": "identity verification know your customer"}

REFUND_Q = "How long do refunds for card payments take?"
# Its wording shares one term each with two short chunks, which outrank the long chunk that
# answers it, so only the acronym expansion of a rewrite brings that chunk into the top 2.
KYC_Q = "What is the KYC deadline for new merchants?"
OFF_TOPIC_Q = "How do I bake sourdough bread?"
GREETING = "Hello, who are you?"

ROUTE, RETRIEVE, GRADE, REWRITE, GENERATE, VERIFY, DIRECT, ABSTAIN, FINALIZE = NODE_NAMES
SEARCH = [RETRIEVE, GRADE]
DRAFT = [GENERATE, VERIFY]


def chunk(chunk_id: str, text: str | None = None, score: float = 0.0) -> DocumentChunk:
    return DocumentChunk(
        chunk_id=chunk_id,
        source=f"{chunk_id.split('#')[0]}.md",
        text=CORPUS[chunk_id] if text is None else text,
        score=score,
    )


def make_settings(**overrides) -> Settings:
    values = {
        "top_k": 2,
        "max_rewrites": 2,
        "max_regenerations": 1,
        "min_coverage": 1.0,
        "recursion_limit": 25,
    }
    return Settings(_env_file=None, **{**values, **overrides})


class SpyStore:
    """Delegates to a real store and records every query it is asked."""

    def __init__(self, store: VectorStore) -> None:
        self.store = store
        self.queries: list[str] = []

    def search(self, query: str, top_k: int) -> list[DocumentChunk]:
        self.queries.append(query)
        return self.store.search(query, top_k)


class ScriptedLLM:
    """Records every call and delegates to `inner`.

    `irrelevant_grade_calls=n` turns the grades of the first n grading calls to "not relevant",
    which forces n rewrites on a question that would otherwise be answered at once.
    """

    def __init__(self, inner: MockLLM, *, irrelevant_grade_calls: int = 0) -> None:
        self.inner = inner
        self.irrelevant_grade_calls = irrelevant_grade_calls
        self.log: list[tuple[type, str]] = []

    def structured(self, schema, messages):
        self.log.append((schema, messages[-1]["content"]))
        result = self.inner.structured(schema, messages)
        if schema is GradeBatch and self.count(GradeBatch) <= self.irrelevant_grade_calls:
            flipped = [g.model_copy(update={"is_relevant": False}) for g in result.grades]
            return GradeBatch(grades=flipped)
        return result

    def count(self, schema: type) -> int:
        return sum(1 for called, _ in self.log if called is schema)

    def prompts(self, schema: type) -> list[str]:
        return [content for called, content in self.log if called is schema]

    @property
    def schemas(self) -> list[type]:
        return [called for called, _ in self.log]


@dataclass
class Run:
    output: FinalRAGOutput
    nodes: list[str]
    records: list[dict]


@pytest.fixture(autouse=True)
def no_langfuse_keys(monkeypatch):
    for key in ("LANGFUSE_PUBLIC_KEY", "LANGFUSE_SECRET_KEY", "LANGFUSE_BASE_URL"):
        monkeypatch.delenv(key, raising=False)


@pytest.fixture
def store():
    with VectorStore(make_settings(), MockEmbedder(), location=":memory:") as memory_store:
        assert memory_store.ingest([chunk(chunk_id) for chunk_id in CORPUS]) == len(CORPUS)
        yield SpyStore(memory_store)


@pytest.fixture
def run(store, caplog):
    def _run(question: str, llm, **overrides) -> Run:
        caplog.clear()
        with caplog.at_level(logging.INFO, logger="corrective_rag.pipeline"):
            output = run_pipeline(question, llm, store, make_settings(**overrides))
        records = [
            json.loads(record.getMessage())
            for record in caplog.records
            if record.name == "corrective_rag.pipeline"
        ]
        nodes = [record["node"] for record in records if record["event"] == "node"]
        return Run(output, nodes, records)

    return _run


def state_with(question: str = REFUND_Q, **changes):
    state = initial_state(question, started_at=time.perf_counter())
    state.update(changes)
    return state


def report(is_grounded: bool) -> GroundingReport:
    return GroundingReport(
        is_grounded=is_grounded,
        invalid_citation_ids=[] if is_grounded else [MockLLM.INVENTED_ID],
        unsupported_claims=[],
        citation_coverage_ratio=1.0 if is_grounded else 0.0,
    )


# --- paths through the graph ---


def test_happy_path_answers_with_verified_citations(run, store):
    llm = ScriptedLLM(MockLLM())
    result = run(REFUND_Q, llm)
    out = result.output

    assert result.nodes == [ROUTE, *SEARCH, *DRAFT, FINALIZE]
    assert out.status == "answered"
    assert out.rewrites_used == 0
    assert out.grounding is not None and out.grounding.is_grounded
    assert out.grounding.citation_coverage_ratio == 1.0
    assert "7 business days" in out.answer

    assert [c.chunk_id for c in out.citations] == ["refund-policy#01"]
    assert out.citations[0].text == CORPUS["refund-policy#01"]
    assert "[refund-policy#01]" in out.answer

    # One call per step that needs the LLM: the two retrieved chunks share one grading call.
    assert llm.schemas == [RouteDecision, GradeBatch, DraftAnswer, FaithfulnessJudgement]
    assert store.queries == [REFUND_Q]
    assert set(out.run_metrics) >= {"latency_ms", "chunks_retrieved", "chunks_kept", "llm_calls"}
    assert out.run_metrics["llm_calls"] == llm.inner.calls == 4
    assert out.run_metrics["chunks_retrieved"] == 2
    assert out.run_metrics["chunks_kept"] == 1
    assert out.run_metrics["regenerations_used"] == 0
    assert out.run_metrics["latency_ms"] > 0


def test_rewrite_then_answer(run, store):
    llm = ScriptedLLM(MockLLM(SYNONYMS))
    result = run(KYC_Q, llm)
    out = result.output

    assert result.nodes == [ROUTE, *SEARCH, REWRITE, *SEARCH, *DRAFT, FINALIZE]
    assert out.status == "answered"
    assert out.rewrites_used >= 1
    assert out.rewrites_used == llm.count(RewriteOutput) == 1
    assert [c.chunk_id for c in out.citations] == ["identity-verification#01"]
    assert "30 days after signup" in out.answer
    assert out.grounding is not None and out.grounding.is_grounded

    # The second search used the rewritten query, and that is what found the chunk.
    assert len(store.queries) == 2
    assert store.queries[0] == KYC_Q
    assert store.queries[1] != KYC_Q and "identity verification" in store.queries[1]
    first_pass, second_pass = (
        record["retrieved_chunks"] for record in result.records if record.get("node") == RETRIEVE
    )
    assert "identity-verification#01" not in first_pass
    assert "identity-verification#01" in second_pass

    # Both grading calls and the draft were asked about the original question, not the rewrite.
    grade_questions = [prompt.split("\n\nCHUNKS:")[0] for prompt in llm.prompts(GradeBatch)]
    draft_question = llm.prompts(DraftAnswer)[0].split("\n\nCHUNKS:")[0]
    assert len(grade_questions) == 2
    for question_block in (*grade_questions, draft_question):
        assert KYC_Q in question_block
        assert "know your customer" not in question_block
    assert out.run_metrics["llm_calls"] == llm.inner.calls == 6


def test_without_a_useful_rewrite_the_same_question_is_not_answered(run):
    """The control for the test above: with no synonym to expand, the rewrite finds nothing."""
    out = run(KYC_Q, MockLLM()).output
    assert out.status == "abstained"
    assert out.citations == []


def test_failed_grounding_then_regeneration_then_answered(run, store):
    llm = ScriptedLLM(MockLLM(fail_first_citation=True))
    result = run(REFUND_Q, llm)
    out = result.output

    assert result.nodes == [ROUTE, *SEARCH, *DRAFT, *DRAFT, FINALIZE]
    assert out.status == "answered"
    assert out.grounding is not None and out.grounding.is_grounded
    assert out.grounding.invalid_citation_ids == []
    assert MockLLM.INVENTED_ID not in out.answer
    assert [c.chunk_id for c in out.citations] == ["refund-policy#01"]
    assert out.run_metrics["regenerations_used"] == 1
    assert out.rewrites_used == 0
    assert len(store.queries) == 1  # a regeneration does not search again

    # The first verification really failed on the invented id ...
    first_report = next(r["grounding"] for r in result.records if r.get("node") == VERIFY)
    assert first_report["is_grounded"] is False
    assert first_report["invalid_citation_ids"] == [MockLLM.INVENTED_ID]
    # ... and the regeneration was told so: only the second draft prompt carries the feedback.
    first_prompt, second_prompt = llm.prompts(DraftAnswer)
    assert "FEEDBACK:" not in first_prompt
    assert "FEEDBACK:" in second_prompt and MockLLM.INVENTED_ID in second_prompt
    # The judge is skipped for the draft with no valid citation, so 5 calls, not 6.
    assert out.run_metrics["llm_calls"] == llm.inner.calls == 5


@pytest.mark.parametrize("max_rewrites", [1, 2, 3])
def test_abstains_after_max_rewrites(run, store, max_rewrites):
    llm = ScriptedLLM(MockLLM(SYNONYMS))
    result = run(OFF_TOPIC_Q, llm, max_rewrites=max_rewrites)
    out = result.output

    assert result.nodes == [ROUTE, *SEARCH, *[REWRITE, *SEARCH] * max_rewrites, ABSTAIN, FINALIZE]
    assert out.status == "abstained"
    assert out.rewrites_used == max_rewrites
    assert llm.count(RewriteOutput) == max_rewrites
    assert len(store.queries) == max_rewrites + 1
    assert out.citations == []
    assert out.grounding is None
    assert llm.count(DraftAnswer) == 0  # nothing was generated from irrelevant chunks
    assert "do not contain sufficient verified information" in out.answer
    assert out.run_metrics["chunks_kept"] == 0
    assert out.run_metrics["llm_calls"] == llm.inner.calls == 2 + 2 * max_rewrites


def test_abstains_after_failed_regeneration(run, store):
    llm = ScriptedLLM(MockLLM(fail_every_citation=True))
    result = run(REFUND_Q, llm)
    out = result.output

    assert result.nodes == [ROUTE, *SEARCH, *DRAFT, *DRAFT, ABSTAIN, FINALIZE]
    assert out.status == "abstained"
    assert out.citations == []
    assert out.grounding is not None and out.grounding.is_grounded is False
    assert out.grounding.invalid_citation_ids == [MockLLM.INVENTED_ID]
    # The rejected draft is not leaked into the refusal.
    assert MockLLM.INVENTED_ID not in out.answer
    assert "7 business days" not in out.answer
    assert "do not contain sufficient verified information" in out.answer
    assert llm.count(DraftAnswer) == 2  # one draft + max_regenerations
    assert out.run_metrics["regenerations_used"] == 1
    assert out.rewrites_used == 0
    assert len(store.queries) == 1


def test_direct_answer_skips_retrieval(run, store):
    llm = ScriptedLLM(MockLLM())
    result = run(GREETING, llm)
    out = result.output

    assert result.nodes == [ROUTE, DIRECT, FINALIZE]
    assert out.status == "direct_answered"
    assert store.queries == []
    assert out.grounding is None
    assert out.citations == []
    assert out.answer == MockLLM.DIRECT_REPLY
    assert out.rewrites_used == 0
    assert llm.schemas == [RouteDecision, DraftAnswer]
    assert out.run_metrics["chunks_retrieved"] == 0
    assert out.run_metrics["llm_calls"] == 2


# --- caps and step bounds ---


def test_max_rewrites_zero_abstains_without_rewriting(run, store):
    llm = ScriptedLLM(MockLLM(SYNONYMS))
    result = run(KYC_Q, llm, max_rewrites=0)  # one rewrite would have answered this

    assert result.nodes == [ROUTE, *SEARCH, ABSTAIN, FINALIZE]
    assert result.output.status == "abstained"
    assert result.output.rewrites_used == 0
    assert llm.count(RewriteOutput) == 0
    assert store.queries == [KYC_Q]


def test_max_rewrites_zero_still_answers_what_the_first_search_finds(run):
    result = run(REFUND_Q, MockLLM(), max_rewrites=0)
    assert result.output.status == "answered"
    assert result.nodes == [ROUTE, *SEARCH, *DRAFT, FINALIZE]


def test_max_regenerations_zero_abstains_after_one_failed_draft(run):
    llm = ScriptedLLM(MockLLM(fail_first_citation=True))  # one regeneration would have fixed it
    result = run(REFUND_Q, llm, max_regenerations=0)

    assert result.nodes == [ROUTE, *SEARCH, *DRAFT, ABSTAIN, FINALIZE]
    assert result.output.status == "abstained"
    assert llm.count(DraftAnswer) == 1
    assert result.output.run_metrics["regenerations_used"] == 0


@pytest.mark.parametrize(
    ("question", "llm_options", "steps"),
    [
        (REFUND_Q, {}, 6),
        (KYC_Q, {"synonyms": SYNONYMS}, 9),
        (REFUND_Q, {"fail_first_citation": True}, 8),
        (OFF_TOPIC_Q, {}, 11),
        (REFUND_Q, {"fail_every_citation": True}, 9),
        (GREETING, {}, 3),
    ],
    ids=["happy", "rewrite", "regenerate", "abstain-rewrites", "abstain-regeneration", "direct"],
)
def test_each_path_takes_a_fixed_number_of_steps_within_14(run, question, llm_options, steps):
    result = run(question, MockLLM(**llm_options))
    assert len(result.nodes) == steps
    assert steps <= 14
    assert result.records[-1]["event"] == "run_complete"
    assert result.records[-1]["steps"] == steps


def test_longest_possible_path_hits_both_caps_and_stops(run, store):
    """Two forced rewrites, then a draft that fails verification twice: nothing is longer.

    That is 15 node runs joined by 14 transitions, well under the recursion limit of 25.
    """
    llm = ScriptedLLM(MockLLM(fail_every_citation=True), irrelevant_grade_calls=2)
    result = run(REFUND_Q, llm)

    assert result.nodes == [
        ROUTE, *SEARCH, REWRITE, *SEARCH, REWRITE, *SEARCH, *DRAFT, *DRAFT, ABSTAIN, FINALIZE,
    ]  # fmt: skip
    assert len(result.nodes) == max_steps(max_rewrites=2, max_regenerations=1) == 15
    assert len(result.nodes) - 1 == 14
    assert len(result.nodes) < make_settings().recursion_limit
    assert result.output.status == "abstained"
    assert result.output.rewrites_used == 2
    assert result.output.run_metrics["regenerations_used"] == 1
    assert len(store.queries) == 3
    assert llm.count(DraftAnswer) == 2


def test_recursion_limit_comes_from_settings(run):
    with pytest.raises(GraphRecursionError):
        run(REFUND_Q, MockLLM(), recursion_limit=3)  # the happy path needs 6 node runs


@pytest.mark.parametrize("max_rewrites", [6, 7, 12])
def test_rewrite_cap_above_the_default_recursion_limit_still_abstains(
    store, monkeypatch, max_rewrites
):
    """With the limit left at its default of 25, the counters decide, not the backstop."""
    monkeypatch.delenv("CRAG_RECURSION_LIMIT", raising=False)
    settings = Settings(
        _env_file=None, top_k=2, max_rewrites=max_rewrites, max_regenerations=1
    )
    assert settings.recursion_limit == 25
    assert max_steps(max_rewrites, settings.max_regenerations) > settings.recursion_limit

    llm = ScriptedLLM(MockLLM(SYNONYMS))
    out = run_pipeline(OFF_TOPIC_Q, llm, store, settings)

    assert out.status == "abstained"
    assert out.rewrites_used == max_rewrites
    assert llm.count(RewriteOutput) == max_rewrites
    assert len(store.queries) == max_rewrites + 1
    assert out.citations == []


def test_longest_path_fits_the_raised_limit_and_an_explicit_limit_is_kept(store, monkeypatch):
    monkeypatch.delenv("CRAG_RECURSION_LIMIT", raising=False)
    settings = Settings(_env_file=None, top_k=2, max_rewrites=7, max_regenerations=3)
    assert effective_recursion_limit(settings) > max_steps(7, 3)
    defaults = Settings(_env_file=None, max_rewrites=2, max_regenerations=1)
    assert effective_recursion_limit(defaults) == 25
    assert effective_recursion_limit(make_settings(max_rewrites=7, recursion_limit=9)) == 9

    # Seven forced rewrites, then four drafts that all fail verification: the longest path.
    llm = ScriptedLLM(MockLLM(fail_every_citation=True), irrelevant_grade_calls=7)
    out = run_pipeline(REFUND_Q, llm, store, settings)
    assert out.status == "abstained"
    assert out.rewrites_used == 7
    assert out.run_metrics["regenerations_used"] == 3
    assert llm.count(DraftAnswer) == 4


def test_a_compiled_graph_can_be_reused_across_questions(store):
    llm = MockLLM()
    settings = make_settings()
    graph = build_graph(llm, store, settings)

    first = run_pipeline(REFUND_Q, llm, store, settings, graph=graph)
    second = run_pipeline(OFF_TOPIC_Q, llm, store, settings, graph=graph)

    assert first.status == "answered"
    assert second.status == "abstained"  # no state leaks from the first run
    assert second.citations == [] and second.rewrites_used == 2


# --- observability ---


def test_without_langfuse_keys_runs_log_json_and_never_import_langfuse(run):
    assert langfuse_callbacks() == []
    result = run(REFUND_Q, MockLLM())

    assert "langfuse" not in sys.modules
    node_records = [record for record in result.records if record["event"] == "node"]
    assert [record["step"] for record in node_records] == list(range(1, 7))
    assert len({record["run_id"] for record in result.records}) == 1
    summary = result.records[-1]
    assert summary["event"] == "run_complete"
    assert summary["status"] == "answered"
    assert summary["llm_calls"] == 4


# --- routing functions ---


@pytest.mark.parametrize(
    ("route", "expected"),
    [
        (RouteDecision(action="direct_answer", reason="greeting"), "direct_answer"),
        (RouteDecision(action="retrieve", reason="needs documents"), "retrieve"),
        (None, "retrieve"),
    ],
)
def test_route_after_router(route, expected):
    assert route_after_router(state_with(route=route)) == expected


@pytest.mark.parametrize(
    ("has_relevant", "rewrite_count", "max_rewrites", "expected"),
    [
        (True, 0, 2, "generate_answer"),
        (True, 2, 2, "generate_answer"),  # relevant chunks win even when the cap is reached
        (True, 0, 0, "generate_answer"),
        (False, 0, 2, "rewrite_query"),
        (False, 1, 2, "rewrite_query"),
        (False, 2, 2, "abstain"),
        (False, 3, 2, "abstain"),
        (False, 0, 0, "abstain"),
    ],
)
def test_route_after_grading(has_relevant, rewrite_count, max_rewrites, expected):
    state = state_with(
        relevant_chunks=[chunk("refund-policy#01")] if has_relevant else [],
        rewrite_count=rewrite_count,
        max_rewrites=max_rewrites,
    )
    assert route_after_grading(state) == expected


@pytest.mark.parametrize(
    ("grounding", "regeneration_count", "max_regenerations", "expected"),
    [
        (report(True), 0, 1, "finalize_output"),
        (report(True), 1, 1, "finalize_output"),
        (report(False), 0, 1, "generate_answer"),
        (report(False), 1, 1, "abstain"),
        (report(False), 2, 1, "abstain"),
        (report(False), 0, 0, "abstain"),
        (None, 1, 1, "abstain"),  # no report is never treated as grounded
    ],
)
def test_route_after_verification(grounding, regeneration_count, max_regenerations, expected):
    state = state_with(
        grounding=grounding,
        regeneration_count=regeneration_count,
        max_regenerations=max_regenerations,
    )
    assert route_after_verification(state) == expected


# --- single nodes ---


def test_grade_documents_merges_kept_chunks_without_duplicates():
    llm = MockLLM()
    nodes = make_nodes(llm, SpyStore(None), make_settings())
    kept = chunk("refund-policy#01", score=0.9)
    extra = chunk("refund-policy#02", "Refunds for card payments take longer on bank holidays.")
    state = state_with(
        current_query="a rewritten query that shares no words with any chunk",
        relevant_chunks=[kept],
        retrieved_chunks=[chunk("refund-policy#01", score=0.4), chunk("transfers#01"), extra],
    )

    update = nodes[GRADE](state)

    assert update["relevant_chunks"] == [kept, extra]  # kept copy first, no second #01
    assert update["llm_calls"] == llm.calls == 1  # three chunks, one call


def test_grade_documents_grades_against_the_original_query():
    """A chunk that matches only the rewritten query is not kept."""
    nodes = make_nodes(MockLLM(), SpyStore(None), make_settings())
    state = state_with(
        OFF_TOPIC_Q,
        current_query="refunds for card payments",
        retrieved_chunks=[chunk("refund-policy#01")],
    )
    assert nodes[GRADE](state)["relevant_chunks"] == []


def test_generate_answer_counts_only_runs_with_feedback_as_regenerations():
    nodes = make_nodes(MockLLM(), SpyStore(None), make_settings())
    relevant = [chunk("refund-policy#01")]

    first = nodes[GENERATE](state_with(relevant_chunks=relevant))
    again = nodes[GENERATE](state_with(relevant_chunks=relevant, grounding=report(False)))

    assert "regeneration_count" not in first
    assert again["regeneration_count"] == 1
    assert first["draft_answer"].cited_chunk_ids == ["refund-policy#01"]


def test_finalize_output_cites_only_the_chunks_the_answer_cites():
    nodes = make_nodes(MockLLM(), SpyStore(None), make_settings())
    relevant = [chunk("refund-policy#01"), chunk("transfers#01")]
    draft = DraftAnswer(
        answer="International transfers settle in 3 business days [transfers#01].",
        cited_chunk_ids=["transfers#01"],
    )
    state = state_with(
        retrieved_chunks=relevant,
        relevant_chunks=relevant,
        draft_answer=draft,
        grounding=report(True),
        rewrite_count=1,
        llm_calls=6,
    )

    out = nodes[FINALIZE](state)["final_output"]

    assert out.status == "answered"
    assert out.answer == draft.answer
    assert [c.chunk_id for c in out.citations] == ["transfers#01"]
    assert out.rewrites_used == 1
    assert out.run_metrics["chunks_retrieved"] == 2
    assert out.run_metrics["chunks_kept"] == 2
    assert out.run_metrics["llm_calls"] == 6


def test_finalize_output_never_marks_an_unverified_draft_as_answered():
    nodes = make_nodes(MockLLM(), SpyStore(None), make_settings())
    draft = DraftAnswer(
        answer="Refunds take 7 business days [refund-policy#01].",
        cited_chunk_ids=["refund-policy#01"],
    )
    relevant = [chunk("refund-policy#01")]

    for grounding in (None, report(False)):
        state = state_with(relevant_chunks=relevant, draft_answer=draft, grounding=grounding)
        out = nodes[FINALIZE](state)["final_output"]
        assert out.status == "abstained"
        assert out.citations == []
        assert "7 business days" not in out.answer
