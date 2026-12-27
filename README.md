# corrective-agentic-rag

A retrieval-augmented question answering pipeline that checks its own work. It grades what it
retrieves, rewrites the query when nothing useful comes back, verifies every citation in the
draft answer, and abstains when it cannot produce a grounded answer.

## What it is, and is not

- **Is:** a CRAG-inspired corrective loop built as a LangGraph state machine, with a Qdrant
  vector store, a deterministic citation verifier, a single-pass baseline for comparison, and a
  CLI.
- **Is not:** an implementation of the CRAG paper. There is **no web-search fallback**: when
  the documents do not hold the answer, the pipeline abstains instead of searching elsewhere.
  There is no trained retrieval evaluator either; grading is an LLM call.
- **Status:** built and tested offline with scripted mock models. It has **not yet been run
  against a hosted LLM**, so there are no quality results yet (see [Results](#results)).

## How it works

```mermaid
flowchart TD
    START([question]) --> route_query
    route_query -->|greeting or meta question| direct_answer
    route_query -->|everything else| retrieve
    retrieve --> grade_documents
    grade_documents -->|relevant chunks found| generate_answer
    grade_documents -->|none, rewrites left| rewrite_query
    grade_documents -->|none, no rewrites left| abstain
    rewrite_query --> retrieve
    generate_answer --> verify_grounding
    verify_grounding -->|grounded| finalize_output
    verify_grounding -->|not grounded, regenerations left| generate_answer
    verify_grounding -->|not grounded, none left| abstain
    direct_answer --> finalize_output
    abstain --> finalize_output
    finalize_output --> END([FinalRAGOutput])
```

- Chunks are graded against the original question, in one LLM call per retrieval pass. Relevant
  chunks are kept across rewrites.
- At most `max_rewrites` (2) rewrites and `max_regenerations` (1) regenerations. Counters in the
  state enforce the caps; the recursion limit is only a backstop.
- An answer gets the status `answered` only if the verifier passes it: every cited id is a
  retrieved relevant chunk, every sentence carries a citation, and the faithfulness judge finds
  no unsupported claim. A failed draft is regenerated with the verifier's feedback.
- The output is a `FinalRAGOutput`: `status` (`answered`, `abstained` or `direct_answered`),
  the answer, the cited chunks, rewrites used, the grounding report and run metrics.

## Quickstart

Needs [uv](https://docs.astral.sh/uv/) and Python 3.11 to 3.14. Mock mode is the default and
needs no API key, no network and no model download.

```bash
uv sync
uv run crag ingest                                   # index data/corpus into ./.qdrant
uv run crag ask "Within how many days must a refund be requested?"
uv run crag ask "Is MDR waived during a dispute?"    # answered after one query rewrite
uv run crag ask "Who wrote Pride and Prejudice?"     # abstains
uv run crag ask "What is the weekend fee for FX?" --json
uv run crag eval --mode mock                         # or: uv run python -m evals.run_eval --mode mock
```

`crag ingest --path <folder>` indexes any folder of Markdown files. Settings are read from
`CRAG_*` environment variables or `.env` (see `.env.example`).

Checks: `scripts/check.sh` runs `ruff`, `pytest` and the mock eval.

## Results

### Live results: not yet run

The comparison that matters, with a real LLM and real embeddings, has not been run. To run it,
set a provider key and index with the live embedder (the first run downloads the
`BAAI/bge-small-en-v1.5` model, about 67 MB):

```bash
cp .env.example .env        # set CRAG_LLM_PROVIDER, CRAG_LLM_MODEL and OPENAI_API_KEY or GOOGLE_API_KEY
uv run crag eval --mode live
```

It prints the same table and writes `evals/results/live.json` with the model name, date and
package versions. In live mode Answer Correctness uses an LLM judge against the reference
answers. This code path is written but has never been executed. Without a key the command
exits with a message.

### Mock mode: pipeline check with scripted mock models, not a quality result

`MockLLM` is rule-based (word overlap, a small synonym map, keyword lists) and `MockEmbedder`
is a hashed bag of words. The table shows that every branch of the graph runs and that the
metrics are computed. It says nothing about answer quality with a real model.

30 questions (12 direct, 10 vague, 8 unanswerable) over 13 documents, 108 chunks:

| System | Citation Validity | Groundedness | Abstention Accuracy on Unanswerable | Answered Rate on Answerable | Answer Correctness on Answerable | Avg Rewrites | Avg Latency (s) | Avg LLM calls |
|---|---|---|---|---|---|---|---|---|
| Baseline RAG | 100.0% (28/28) | 100.0% (28/28) | 25.0% (2/8) | 100.0% (22/22) | 50.0% (11/22) | 0.00 | 0.0007 | 1.93 |
| Corrective Agentic RAG | 100.0% (22/22) | 100.0% (22/22) | 100.0% (8/8) | 100.0% (22/22) | 90.9% (20/22) | 0.87 | 0.0023 | 5.20 |

All 10 vague questions were answered by the corrective pipeline after one rewrite.

How to read this table:

- **Citation Validity** and **Groundedness** are over answered items. They are 100% for the
  corrective pipeline by construction, because it only labels an answer `answered` after the
  verifier passes it. They are 100% for the baseline here only because the mock generator copies
  sentences out of the chunks; a real model can invent ids and claims.
- **Abstention Accuracy** has n = 8 and **Answered Rate** has n = 22. A system that always
  abstains scores 0% on the second.
- **Answer Correctness** in mock mode is word overlap with the reference answer (at least 60%
  of its content words). It is a crude check. Items that were not answered count as not correct.
- The baseline gap comes from the mock's design: the baseline has no relevance grading, so
  the mock generator answers from any chunk that shares a word with the question. Do not read
  it as a measured benefit.
- Latency is in-process time with no network and changes slightly between runs.

## Limitations

- No live results yet. Nothing here measures quality with a real model.
- No web-search fallback and no trained retrieval evaluator, so this is not CRAG.
- The eval set is 30 self-written questions over one small, fictional corpus (a payments
  company). The questions and the corpus were written together, and the vague questions rely on
  abbreviations that the mock synonym map expands.
- In live mode the grader, the faithfulness judge and the correctness judge are LLMs and make
  mistakes; results will vary from run to run.
- The verifier checks that citations exist and that claims are supported by the cited chunks. A
  grounded answer can still be the wrong answer to the question.
- Dense search only; no hybrid or sparse retrieval.
- The on-disk Qdrant folder allows one process at a time. Set `CRAG_QDRANT_URL` to use a server.
- A store indexed in mock mode cannot be queried in live mode (different embeddings): use a
  different `CRAG_QDRANT_PATH` or collection per mode.
- CLI only; no web frontend.

## Project layout

```
src/corrective_rag/
  cli.py                  Typer CLI: ingest, ask, eval
  config.py               Settings (CRAG_* environment variables)
  schemas.py              Pydantic models, including FinalRAGOutput
  state.py                Graph state
  prompts.py              Prompt builders, one per LLM call
  llm.py                  StructuredLLM protocol, LiveLLM, MockLLM
  retrieval/              chunker, embedders, Qdrant vector store
  graph/                  nodes and the LangGraph workflow
  verifier/grounding.py   citation checks and the faithfulness judge
evals/
  dataset.json            30 questions with reference answers
  baseline.py             single-pass RAG: retrieve once, generate, same verifier
  run_eval.py             runs both systems, prints the table, writes results/<mode>.json
data/
  corpus/                 13 Markdown documents (fictional)
  mock_synonyms.json      abbreviations used by the mock query rewriter
tests/                    pytest suite; mock models and in-memory or temporary stores only
scripts/check.sh          ruff, pytest and the mock eval
```
