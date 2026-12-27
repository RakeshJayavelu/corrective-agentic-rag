"""Command line interface: `crag ingest`, `crag ask`, `crag eval`."""

import os
from pathlib import Path
from typing import Annotated, Literal

import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from corrective_rag.config import Settings
from corrective_rag.schemas import FinalRAGOutput

app = typer.Typer(
    add_completion=False,
    no_args_is_help=True,
    help="Corrective agentic RAG: retrieve, grade, rewrite, generate and verify, or abstain.",
)

Mode = Literal["mock", "live"]
ModeOption = Annotated[
    str | None,
    typer.Option("--mode", help="mock (scripted models, offline) or live. Default: CRAG_MODE."),
]
LIVE_KEYS = {"openai": ("OPENAI_API_KEY",), "google_genai": ("GOOGLE_API_KEY", "GEMINI_API_KEY")}


def _fail(message: str) -> typer.Exit:
    typer.echo(f"Error: {message}", err=True)
    return typer.Exit(code=1)


def _settings(mode: str | None) -> Settings:
    if mode is None:
        return Settings()
    if mode not in ("mock", "live"):
        raise _fail(f"--mode must be 'mock' or 'live', not {mode!r}.")
    return Settings(mode=mode)


def _load_env_file(path: str = ".env") -> None:
    """Copy keys from `.env` into the environment; values already set win."""
    if not Path(path).is_file():
        return
    from dotenv import dotenv_values

    for key, value in dotenv_values(path).items():
        if value and key not in os.environ:
            os.environ[key] = value


def _require_live_key(settings: Settings) -> None:
    """Exit with a readable message if live mode has no API key for the chosen provider."""
    if settings.mode != "live":
        return
    _load_env_file()
    names = LIVE_KEYS[settings.llm_provider]
    if not any(os.environ.get(name) for name in names):
        raise _fail(
            f"live mode needs an API key for provider {settings.llm_provider!r}: set "
            f"{' or '.join(names)} in the environment or in .env, or use --mode mock."
        )


def _open_store(settings: Settings):
    from corrective_rag.retrieval.embedder import get_embedder
    from corrective_rag.retrieval.vector_store import VectorStore, VectorStoreError

    try:
        return VectorStore(settings, get_embedder(settings))
    except VectorStoreError as error:
        raise _fail(str(error)) from error


def _show(output: FinalRAGOutput) -> None:
    """Human-readable result. Model text goes through `Text` so `[id]` is never read as markup."""
    console = Console()
    colour = {"answered": "green", "abstained": "yellow", "direct_answered": "cyan"}[output.status]
    console.print(Panel(Text(output.answer), title="Answer", border_style=colour))
    console.print(Text.assemble("Status: ", (output.status, colour)))
    console.print(Text(f"Rewrites used: {output.rewrites_used}"))

    if output.citations:
        table = Table(title="Citations", title_justify="left")
        for column in ("chunk_id", "source", "text"):
            table.add_column(column, overflow="fold")
        for chunk in output.citations:
            snippet = " ".join(chunk.text.split())
            snippet = snippet if len(snippet) <= 160 else f"{snippet[:157]}..."
            table.add_row(Text(chunk.chunk_id), Text(chunk.source), Text(snippet))
        console.print(table)
    else:
        console.print(Text("Citations: none"))

    grounding = output.grounding
    if grounding is None:
        console.print(Text("Grounding: not checked"))
    else:
        console.print(
            Text(
                f"Grounding: {'grounded' if grounding.is_grounded else 'not grounded'}, "
                f"citation coverage {grounding.citation_coverage_ratio:.2f}, "
                f"invalid ids {grounding.invalid_citation_ids or 'none'}, "
                f"unsupported claims {len(grounding.unsupported_claims)}"
            )
        )
    metrics = ", ".join(f"{key}={value}" for key, value in output.run_metrics.items())
    console.print(Text(f"Run: {metrics}"))


@app.command()
def ingest(
    path: Annotated[
        Path | None, typer.Option("--path", help="Folder of Markdown files. Default: data/corpus.")
    ] = None,
    mode: ModeOption = None,
) -> None:
    """Chunk the Markdown files in a folder and index them."""
    from corrective_rag.retrieval.chunker import load_corpus
    from corrective_rag.retrieval.vector_store import VectorStoreError

    settings = _settings(mode)
    corpus = path if path is not None else Path(settings.data_dir) / "corpus"
    if not corpus.is_dir():
        raise _fail(f"corpus folder not found: {corpus}")
    chunks = load_corpus(corpus)
    if not chunks:
        raise _fail(f"no Markdown content found in {corpus}")

    store = _open_store(settings)
    try:
        added = store.ingest(chunks)
        total = store.count()
    except VectorStoreError as error:
        raise _fail(str(error)) from error
    finally:
        store.close()
    typer.echo(
        f"Indexed {added} chunks from {corpus} ({total} in collection "
        f"{settings.collection!r}, mode {settings.mode})."
    )


@app.command()
def ask(
    question: Annotated[str, typer.Argument(help="The question to answer.")],
    as_json: Annotated[
        bool, typer.Option("--json", help="Print the FinalRAGOutput as JSON only.")
    ] = False,
    mode: ModeOption = None,
) -> None:
    """Answer a question from the indexed documents, with citations, or abstain."""
    from langgraph.errors import GraphRecursionError

    from corrective_rag.graph.workflow import run_pipeline
    from corrective_rag.llm import get_llm
    from corrective_rag.retrieval.vector_store import VectorStoreError

    settings = _settings(mode)
    if not question.strip():
        raise _fail("the question is empty.")
    _require_live_key(settings)

    store = _open_store(settings)
    try:
        if store.count() == 0:
            raise _fail("the index is empty. Run `crag ingest` first.")
        output = run_pipeline(question, get_llm(settings), store, settings)
    except VectorStoreError as error:
        raise _fail(str(error)) from error
    except GraphRecursionError as error:
        raise _fail(
            f"the graph hit CRAG_RECURSION_LIMIT={settings.recursion_limit} before finishing "
            f"(CRAG_MAX_REWRITES={settings.max_rewrites}, "
            f"CRAG_MAX_REGENERATIONS={settings.max_regenerations}). "
            "Raise or unset CRAG_RECURSION_LIMIT, or lower the caps."
        ) from error
    finally:
        store.close()

    if as_json:
        typer.echo(output.model_dump_json(indent=2))
    else:
        _show(output)


@app.command("eval")
def eval_(
    mode: ModeOption = None,
    out: Annotated[
        Path | None, typer.Option("--out", help="Folder for <mode>.json. Default: evals/results.")
    ] = None,
) -> None:
    """Compare the baseline and the corrective pipeline on evals/dataset.json."""
    settings = _settings(mode)
    _require_live_key(settings)
    try:
        from evals import run_eval
    except ImportError as error:
        raise _fail("the evals package is not importable; run from the repository.") from error

    try:
        report = run_eval.run_eval(settings.mode, out_dir=out or run_eval.RESULTS_DIR)
    except run_eval.LiveModeError as error:
        raise _fail(str(error)) from error
    typer.echo(run_eval.render(report))


if __name__ == "__main__":
    app()
