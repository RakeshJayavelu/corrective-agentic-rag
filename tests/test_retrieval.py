"""Chunker and vector store behaviour. Uses MockEmbedder and tmp_path only: no network."""

import re
import uuid

import pytest

from corrective_rag.config import Settings
from corrective_rag.retrieval.chunker import MAX_CHARS, chunk_markdown, doc_slug, load_corpus
from corrective_rag.retrieval.embedder import MockEmbedder
from corrective_rag.retrieval.vector_store import (
    EmptyCollectionError,
    StoreLockedError,
    VectorStore,
    point_id,
)

REFUNDS = """# Refund Policy

Customers can request a refund within 30 days of purchase.

## Processing time

Approved refunds are returned to the original payment method within 5 business days.

## Exclusions

Gift cards and downloadable software licences are not refundable.
"""

SHIPPING = """# Shipping

## Delivery windows

Standard delivery takes 3 to 7 working days. Express parcels arrive the next morning.

## International orders

Parcels sent abroad may incur customs duties, which the recipient pays to the courier.
"""

PASSWORDS = """# Account security

## Password rules

Passwords need at least 12 characters and must be rotated every 90 days.
"""


def make_settings(tmp_path, **overrides) -> Settings:
    values = {"qdrant_path": str(tmp_path / "qdrant"), "qdrant_url": None, "collection": "test"}
    return Settings(_env_file=None, **{**values, **overrides})


def corpus_chunks():
    return (
        chunk_markdown(REFUNDS, "refund-policy.md")
        + chunk_markdown(SHIPPING, "shipping.md")
        + chunk_markdown(PASSWORDS, "account-security.md")
    )


@pytest.fixture
def store(tmp_path):
    with VectorStore(make_settings(tmp_path), MockEmbedder(), location=":memory:") as memory_store:
        yield memory_store


# --- chunker ---


def test_chunk_ids_are_stable_and_numbered_in_document_order():
    first = chunk_markdown(REFUNDS, "refund-policy.md")
    second = chunk_markdown(REFUNDS, "refund-policy.md")

    assert [chunk.chunk_id for chunk in first] == [
        "refund-policy#01",
        "refund-policy#02",
        "refund-policy#03",
    ]
    assert first == second
    assert all(chunk.source == "refund-policy.md" and chunk.score == 0.0 for chunk in first)


def test_chunks_split_on_headings_and_keep_their_heading():
    chunks = chunk_markdown(REFUNDS, "refund-policy.md")

    assert chunks[0].text == (
        "# Refund Policy\n\nCustomers can request a refund within 30 days of purchase."
    )
    assert chunks[1].text.startswith("## Processing time\n\n")
    assert "5 business days" in chunks[1].text
    assert "Gift cards" in chunks[2].text and "Gift cards" not in chunks[1].text


def test_long_section_is_split_by_paragraph_near_the_size_limit():
    paragraphs = [f"Paragraph {n} " + "lorem ipsum dolor sit amet " * 11 for n in range(6)]
    assert all(len(p) < MAX_CHARS for p in paragraphs)
    text = "## Long section\n\n" + "\n\n".join(p.strip() for p in paragraphs)

    chunks = chunk_markdown(text, "long.md")

    assert len(chunks) > 1
    assert all(len(chunk.text) <= MAX_CHARS for chunk in chunks)
    assert all(chunk.text.startswith("## Long section\n\n") for chunk in chunks)
    # No paragraph is lost or cut in half.
    bodies = [p for chunk in chunks for p in chunk.text.split("\n\n")[1:]]
    assert bodies == [p.strip() for p in paragraphs]


def test_single_oversized_paragraph_is_split_without_losing_words():
    sentences = [f"Sentence number {n} talks about topic {n} at some length." for n in range(60)]
    text = "## Wall of text\n\n" + " ".join(sentences)

    chunks = chunk_markdown(text, "wall.md")

    assert len(chunks) > 1
    assert all(len(chunk.text) <= MAX_CHARS for chunk in chunks)
    rejoined = " ".join(chunk.text.removeprefix("## Wall of text\n\n") for chunk in chunks)
    assert rejoined == " ".join(sentences)


def test_oversized_bullet_list_is_split_at_line_breaks_and_stays_a_list():
    items = [f"- item {n} is here. It has two sentences." for n in range(60)]
    text = "## A\n\n" + "\n".join(items)

    chunks = chunk_markdown(text, "list.md")

    assert len(chunks) > 1
    assert all(len(chunk.text) <= MAX_CHARS for chunk in chunks)
    lines = [ln for chunk in chunks for ln in chunk.text.removeprefix("## A\n\n").split("\n")]
    assert lines == items  # every bullet is whole, on its own line, in order


def test_over_long_line_inside_a_list_is_the_only_one_cut():
    long_item = "- " + " ".join(f"Sentence {n} of the long item." for n in range(60))
    text = "## A\n\n- short one.\n" + long_item + "\n- short two."

    chunks = chunk_markdown(text, "list.md")

    assert all(len(chunk.text) <= MAX_CHARS for chunk in chunks)
    pieces = [p for chunk in chunks for p in chunk.text.removeprefix("## A\n\n").split("\n\n")]
    assert pieces[0] == "- short one."
    assert pieces[-1] == "- short two."
    assert " ".join(pieces[1:-1]) == long_item


def test_hash_lines_inside_code_fences_are_not_headings():
    text = "## Setup\n\nRun this:\n\n```bash\n# install first\npip install thing\n```\n"

    chunks = chunk_markdown(text, "setup.md")

    assert len(chunks) == 1
    assert "# install first" in chunks[0].text


def test_doc_slug_normalises_file_names():
    assert doc_slug("Refund Policy.md") == "refund-policy"
    assert doc_slug("faq/Billing_FAQ.md") == "faq-billing-faq"


def test_load_corpus_reads_markdown_files_in_sorted_order(tmp_path):
    (tmp_path / "shipping.md").write_text(SHIPPING, encoding="utf-8")
    (tmp_path / "refund-policy.md").write_text(REFUNDS, encoding="utf-8")
    (tmp_path / "notes.txt").write_text("not markdown", encoding="utf-8")

    chunks = load_corpus(tmp_path)

    assert [chunk.chunk_id for chunk in chunks] == [
        "refund-policy#01",
        "refund-policy#02",
        "refund-policy#03",
        "shipping#01",
        "shipping#02",
    ]
    assert {chunk.source for chunk in chunks} == {"refund-policy.md", "shipping.md"}
    assert chunks == load_corpus(tmp_path)
    assert all(re.fullmatch(r"[a-z0-9-]+#\d{2}", chunk.chunk_id) for chunk in chunks)


def test_load_corpus_rejects_a_missing_path(tmp_path):
    with pytest.raises(FileNotFoundError, match="does not exist"):
        load_corpus(tmp_path / "nowhere")


# --- vector store ---


def test_ingest_twice_gives_the_same_count(store):
    chunks = corpus_chunks()

    assert store.ingest(chunks) == len(chunks)
    assert store.count() == len(chunks)
    assert store.ingest(corpus_chunks()) == len(chunks)
    assert store.count() == len(chunks)


def test_removed_chunk_is_deleted_on_reingest(store):
    chunks = corpus_chunks()
    store.ingest(chunks)
    removed = next(chunk for chunk in chunks if chunk.chunk_id == "refund-policy#03")
    remaining = [chunk for chunk in chunks if chunk is not removed]

    store.ingest(remaining)

    assert store.count() == len(chunks) - 1
    found = {chunk.chunk_id for chunk in store.search("gift cards refundable", top_k=50)}
    assert found == {chunk.chunk_id for chunk in remaining}


def test_changed_chunk_text_replaces_the_stored_text(store):
    store.ingest(chunk_markdown(PASSWORDS, "account-security.md"))

    updated = PASSWORDS.replace("12 characters", "16 characters")
    store.ingest(chunk_markdown(updated, "account-security.md"))

    results = store.search("password characters", top_k=5)
    assert [chunk.chunk_id for chunk in results] == ["account-security#01"]
    assert "16 characters" in results[0].text


def test_search_returns_the_expected_document_first(store):
    store.ingest(corpus_chunks())

    results = store.search("How long do approved refunds take to reach my payment method?", top_k=3)

    assert len(results) == 3
    top = results[0]
    assert (top.chunk_id, top.source) == ("refund-policy#02", "refund-policy.md")
    assert "5 business days" in top.text
    assert top.score > 0
    assert [chunk.score for chunk in results] == sorted((c.score for c in results), reverse=True)

    customs = store.search("customs duties on parcels sent abroad", top_k=1)
    assert [chunk.chunk_id for chunk in customs] == ["shipping#02"]


def test_search_respects_top_k(store):
    store.ingest(corpus_chunks())

    assert len(store.search("refund", top_k=2)) == 2


def test_points_use_uuid5_ids_and_carry_the_payload(store):
    chunks = corpus_chunks()
    store.ingest(chunks)
    target = chunks[0]

    assert point_id(target.chunk_id) == str(uuid.uuid5(uuid.NAMESPACE_URL, target.chunk_id))
    records = store._client.retrieve("test", ids=[point_id(target.chunk_id)], with_payload=True)
    assert [record.payload for record in records] == [
        {"chunk_id": target.chunk_id, "source": target.source, "text": target.text}
    ]


def test_collection_vector_size_follows_the_embedder(tmp_path):
    settings = make_settings(tmp_path)
    with VectorStore(settings, MockEmbedder(dim=64), location=":memory:") as small:
        small.ingest(corpus_chunks())
        assert small._client.get_collection("test").config.params.vectors.size == 64


def test_search_before_ingest_raises_a_clear_error(store):
    assert store.count() == 0
    with pytest.raises(EmptyCollectionError, match=r"empty or missing.*crag ingest"):
        store.search("refund", top_k=3)


def test_data_survives_close_and_reopen_in_path_mode(tmp_path):
    settings = make_settings(tmp_path)
    chunks = corpus_chunks()
    first = VectorStore(settings, MockEmbedder())
    first.ingest(chunks)
    first.close()

    reopened = VectorStore(settings, MockEmbedder())
    try:
        assert reopened.count() == len(chunks)
        results = reopened.search("password rotation characters", top_k=1)
        assert [chunk.chunk_id for chunk in results] == ["account-security#01"]
    finally:
        reopened.close()


def test_locked_path_gives_a_readable_error(tmp_path):
    settings = make_settings(tmp_path)
    holder = VectorStore(settings, MockEmbedder())
    try:
        with pytest.raises(StoreLockedError, match="locked by another process"):
            VectorStore(settings, MockEmbedder())
    finally:
        holder.close()
