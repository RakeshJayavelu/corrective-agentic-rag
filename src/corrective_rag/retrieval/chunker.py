"""Markdown chunking: split by heading, then pack paragraphs up to about 800 characters.

Chunk ids are `<doc-slug>#<nn>`, numbered in document order, so the same text and source
always give the same ids.
"""

import re
from pathlib import Path

from corrective_rag.schemas import DocumentChunk

MAX_CHARS = 800

_HEADING = re.compile(r"^#{1,6}\s+\S")
_FENCE = re.compile(r"^(```|~~~)")
_SLUG_JUNK = re.compile(r"[^a-z0-9]+")
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")


def doc_slug(source: str) -> str:
    """`Refund Policy.md` -> `refund-policy`; `faq/Billing.md` -> `faq-billing`."""
    name = source.replace("\\", "/")
    if name.lower().endswith((".md", ".markdown")):
        name = name[: name.rindex(".")]
    return _SLUG_JUNK.sub("-", name.lower()).strip("-") or "doc"


def _sections(text: str) -> list[tuple[str, list[str]]]:
    """(heading line, paragraphs) per heading; text before the first heading has heading ''."""
    sections: list[tuple[str, list[str]]] = [("", [])]
    paragraph: list[str] = []
    in_fence = False

    def flush() -> None:
        if paragraph:
            sections[-1][1].append("\n".join(paragraph))
            paragraph.clear()

    for raw in text.replace("\r\n", "\n").replace("\r", "\n").split("\n"):
        line = raw.rstrip()
        if _FENCE.match(line.lstrip()):
            in_fence = not in_fence
            paragraph.append(line)
        elif in_fence:
            paragraph.append(line)
        elif _HEADING.match(line):
            flush()
            sections.append((line.strip(), []))
        elif not line.strip():
            flush()
        else:
            paragraph.append(line)
    flush()
    return sections


def _split_line(line: str, limit: int) -> list[str]:
    """Break one line longer than `limit` at sentence ends, then at spaces if needed."""
    pieces: list[str] = []
    current = ""
    for sentence in _SENTENCE_END.split(line):
        while len(sentence) > limit:  # one sentence longer than the limit: cut at a space
            if current:
                pieces.append(current)
                current = ""
            cut = sentence.rfind(" ", 1, limit + 1)
            cut = cut if cut > 0 else limit
            pieces.append(sentence[:cut].rstrip())
            sentence = sentence[cut:].lstrip()
        if not sentence:
            continue
        if current and len(current) + 1 + len(sentence) > limit:
            pieces.append(current)
            current = sentence
        else:
            current = f"{current} {sentence}" if current else sentence
    if current:
        pieces.append(current)
    return pieces


def _split_long(paragraph: str, limit: int) -> list[str]:
    """Break a paragraph longer than `limit` into pieces of at most `limit` characters.

    Whole lines are packed first and keep their line breaks, so a long list or table stays
    valid markdown. Only a single line longer than `limit` is cut inside the line.
    """
    if len(paragraph) <= limit:
        return [paragraph]
    pieces: list[str] = []
    current = ""
    for line in paragraph.split("\n"):
        if len(line) > limit:
            if current:
                pieces.append(current)
                current = ""
            pieces.extend(_split_line(line, limit))
        elif current and len(current) + 1 + len(line) > limit:
            pieces.append(current)
            current = line
        else:
            current = f"{current}\n{line}" if current else line
    if current.strip():
        pieces.append(current)
    return pieces


def _pack(paragraphs: list[str], limit: int) -> list[str]:
    """Join consecutive paragraphs into bodies of at most `limit` characters."""
    bodies: list[str] = []
    current = ""
    for paragraph in paragraphs:
        for piece in _split_long(paragraph, limit):
            if current and len(current) + 2 + len(piece) > limit:
                bodies.append(current)
                current = piece
            else:
                current = f"{current}\n\n{piece}" if current else piece
    if current:
        bodies.append(current)
    return bodies


def chunk_markdown(text: str, source: str) -> list[DocumentChunk]:
    """Split one markdown document into chunks with score 0.0.

    Every chunk starts with its section heading, so a chunk still says what it is about when
    read on its own. A heading with no body text produces no chunk.
    """
    slug = doc_slug(source)
    chunks: list[DocumentChunk] = []
    for heading, paragraphs in _sections(text):
        body_limit = max(MAX_CHARS - len(heading) - 2, MAX_CHARS // 2)
        for body in _pack(paragraphs, body_limit):
            chunk_text = f"{heading}\n\n{body}" if heading else body
            chunks.append(
                DocumentChunk(
                    chunk_id=f"{slug}#{len(chunks) + 1:02d}",
                    source=source,
                    text=chunk_text,
                    score=0.0,
                )
            )
    return chunks


def load_corpus(path: str | Path) -> list[DocumentChunk]:
    """Chunk one markdown file, or every `*.md` file under a directory (sorted, recursive).

    `source` is the path relative to the directory, with forward slashes.
    """
    root = Path(path)
    if root.is_file():
        files = [(root, root.name)]
    elif root.is_dir():
        files = [(file, file.relative_to(root).as_posix()) for file in sorted(root.rglob("*.md"))]
    else:
        raise FileNotFoundError(f"Corpus path does not exist: {root}")

    chunks: list[DocumentChunk] = []
    slug_owner: dict[str, str] = {}
    for file, source in files:
        slug = doc_slug(source)
        if slug in slug_owner:
            raise ValueError(
                f"{source!r} and {slug_owner[slug]!r} both map to the document slug {slug!r}; "
                "rename one so chunk ids stay unique."
            )
        slug_owner[slug] = source
        chunks.extend(chunk_markdown(file.read_text(encoding="utf-8"), source))
    return chunks
