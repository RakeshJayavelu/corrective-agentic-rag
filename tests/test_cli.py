"""The CLI end to end in mock mode. Every invocation runs in `tmp_path` with its own store."""

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from corrective_rag.cli import app
from corrective_rag.schemas import FinalRAGOutput

REPO = Path(__file__).resolve().parent.parent
KEY_NAMES = ("OPENAI_API_KEY", "GOOGLE_API_KEY", "GEMINI_API_KEY")

PINNED = {
    "CRAG_COLLECTION": "corpus",
    "CRAG_TOP_K": "5",
    "CRAG_MAX_REWRITES": "2",
    "CRAG_MAX_REGENERATIONS": "1",
    "CRAG_MIN_COVERAGE": "1.0",
}

REFUND = """# Refund policy

## Time limit

A refund must be requested within 30 days of the purchase date.

## Destination

A refund always goes back to the original payment method.
"""
LIMITS = """# Transaction limits

## Standard tier

The daily spending limit for the Standard tier is $5,000.
"""


@pytest.fixture
def runner(tmp_path, monkeypatch) -> CliRunner:
    """Work in an empty folder: no `.env`, and the store lives under `tmp_path`."""
    monkeypatch.chdir(tmp_path)
    for name in KEY_NAMES:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("CRAG_MODE", "mock")
    monkeypatch.setenv("CRAG_QDRANT_PATH", str(tmp_path / "qdrant"))
    monkeypatch.setenv("CRAG_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.delenv("CRAG_QDRANT_URL", raising=False)
    # Pin every setting the assertions depend on, so the shell's CRAG_* values cannot leak in.
    for name, value in PINNED.items():
        monkeypatch.setenv(name, value)
    monkeypatch.delenv("CRAG_RECURSION_LIMIT", raising=False)
    corpus = tmp_path / "data" / "corpus"
    corpus.mkdir(parents=True)
    (corpus / "refund-policy.md").write_text(REFUND, encoding="utf-8")
    (corpus / "transaction-limits.md").write_text(LIMITS, encoding="utf-8")
    return CliRunner()


def ask_json(runner: CliRunner, question: str) -> FinalRAGOutput:
    result = runner.invoke(app, ["ask", question, "--json"])
    assert result.exit_code == 0, result.output
    return FinalRAGOutput.model_validate_json(result.stdout)


def test_ingest_then_ask_in_separate_invocations_finds_the_data(runner, tmp_path):
    ingested = runner.invoke(app, ["ingest"])
    assert ingested.exit_code == 0, ingested.output
    assert "Indexed 3 chunks" in ingested.output
    assert (tmp_path / "qdrant").is_dir()

    output = ask_json(runner, "Within how many days must a refund be requested?")
    assert output.status == "answered"
    assert "30 days" in output.answer
    assert [chunk.source for chunk in output.citations] == ["refund-policy.md"]
    assert output.citations[0].chunk_id in output.answer
    assert output.grounding is not None and output.grounding.is_grounded
    assert output.rewrites_used == 0


def test_ingest_takes_an_explicit_path_and_is_idempotent(runner, tmp_path):
    other = tmp_path / "elsewhere"
    other.mkdir()
    (other / "refund-policy.md").write_text(REFUND, encoding="utf-8")

    first = runner.invoke(app, ["ingest", "--path", str(other)])
    second = runner.invoke(app, ["ingest", "--path", str(other)])
    assert first.exit_code == 0 and second.exit_code == 0, first.output + second.output
    assert "(2 in collection" in first.output
    assert "(2 in collection" in second.output


def test_ask_json_prints_only_a_final_rag_output(runner):
    assert runner.invoke(app, ["ingest"]).exit_code == 0
    result = runner.invoke(app, ["ask", "What is the daily spending limit?", "--json"])
    assert result.exit_code == 0, result.output

    payload = json.loads(result.stdout)
    assert set(payload) == set(FinalRAGOutput.model_fields)
    output = FinalRAGOutput.model_validate(payload)
    assert output.status == "answered"
    assert "$5,000" in output.answer
    assert output.run_metrics["llm_calls"] >= 3


def test_ask_shows_answer_status_citations_rewrites_and_grounding(runner):
    assert runner.invoke(app, ["ingest"]).exit_code == 0
    result = runner.invoke(app, ["ask", "Within how many days must a refund be requested?"])
    assert result.exit_code == 0, result.output
    for expected in ("30 days", "Status: answered", "Rewrites used: 0", "Citations", "grounded"):
        assert expected in result.output
    assert "refund-policy#" in result.output


def test_off_corpus_question_abstains(runner):
    assert runner.invoke(app, ["ingest"]).exit_code == 0
    output = ask_json(runner, "Who wrote the novel Pride and Prejudice?")
    assert output.status == "abstained"
    assert output.citations == []
    assert output.rewrites_used == 2
    assert "30 days" not in output.answer and "$5,000" not in output.answer


def test_rewrite_cap_above_the_default_recursion_limit_abstains(runner, monkeypatch):
    """3 * 7 + 2 * 1 + 7 = 30 node runs, more than the default recursion limit of 25."""
    monkeypatch.setenv("CRAG_MAX_REWRITES", "7")
    assert runner.invoke(app, ["ingest"]).exit_code == 0
    output = ask_json(runner, "Who wrote the novel Pride and Prejudice?")
    assert output.status == "abstained"
    assert output.rewrites_used == 7
    assert output.citations == []


def test_explicit_recursion_limit_below_the_longest_path_fails_with_a_message(
    runner, monkeypatch
):
    """An explicit limit is used as given; running out of steps is a message, not a traceback."""
    monkeypatch.setenv("CRAG_MAX_REWRITES", "7")
    monkeypatch.setenv("CRAG_RECURSION_LIMIT", "25")
    assert runner.invoke(app, ["ingest"]).exit_code == 0
    result = runner.invoke(app, ["ask", "Who wrote the novel Pride and Prejudice?", "--json"])
    assert result.exit_code == 1
    assert isinstance(result.exception, SystemExit)
    assert "CRAG_RECURSION_LIMIT" in result.output
    assert "CRAG_MAX_REWRITES" in result.output
    assert "Traceback" not in result.output


def test_ask_before_ingest_fails_with_a_message(runner):
    result = runner.invoke(app, ["ask", "What is the refund window?"])
    assert result.exit_code == 1
    assert "crag ingest" in result.output
    assert "Traceback" not in result.output


@pytest.mark.parametrize("command", [["ask", "What is the refund window?"], ["eval"]])
def test_live_mode_without_keys_exits_cleanly(runner, command):
    result = runner.invoke(app, [*command, "--mode", "live"])
    assert result.exit_code == 1
    assert isinstance(result.exception, SystemExit)
    assert "OPENAI_API_KEY" in result.output
    assert "Traceback" not in result.output


def test_eval_mock_prints_both_system_rows_and_writes_results(runner, tmp_path):
    out = tmp_path / "results"
    result = runner.invoke(app, ["eval", "--mode", "mock", "--out", str(out)])
    assert result.exit_code == 0, result.output

    rows = [line for line in result.output.splitlines() if line.startswith("|")]
    assert len(rows) == 4
    assert rows[2].startswith("| Baseline RAG |")
    assert rows[3].startswith("| Corrective Agentic RAG |")
    assert "not a quality result" in result.output

    report = json.loads((out / "mock.json").read_text(encoding="utf-8"))
    assert report["mode"] == "mock"
    assert set(report["systems"]) == {"baseline", "corrective"}
    for system in report["systems"].values():
        assert len(system["items"]) == 30
        assert system["metrics"]["abstention_accuracy"]["total"] == 8
        assert system["metrics"]["answered_rate"]["total"] == 22
    assert report["settings"] == {
        "top_k": 5, "max_rewrites": 2, "max_regenerations": 1, "min_coverage": 1.0,
    }  # fmt: skip

    # Invariants of the mechanics, not tuned numbers.
    corrective = report["systems"]["corrective"]["items"]
    released = [entry for entry in corrective if entry["status"] == "answered"]
    assert released, "the corrective pipeline abstained on every question"
    for entry in released:  # nothing is released unless the verifier passed it
        assert entry["grounded"] is True, entry["id"]
        assert entry["citations_valid"] is True, entry["id"]
    baseline = report["systems"]["baseline"]["items"]
    assert all(entry["rewrites"] == 0 for entry in baseline)  # single pass, never a rewrite
    assert any(entry["rewrites"] > 0 for entry in corrective)  # the two systems differ
