"""Check evals/dataset.json against data/corpus. Exit code 1 if anything is wrong."""

import json
import sys
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
DATASET = REPO / "evals" / "dataset.json"
CORPUS = REPO / "data" / "corpus"
SYNONYMS = REPO / "data" / "mock_synonyms.json"

EXPECTED_COUNTS = {"direct": 12, "vague": 10, "unanswerable": 8}
FIELDS = {
    "id",
    "question",
    "category",
    "expected_status",
    "expected_sources",
    "reference_answer",
}
MIN_DOCS, MAX_DOCS = 12, 15
MIN_WORDS, MAX_WORDS = 300, 600


def check_corpus(errors: list[str]) -> set[str]:
    docs = sorted(CORPUS.glob("*.md"))
    if not MIN_DOCS <= len(docs) <= MAX_DOCS:
        errors.append(f"corpus has {len(docs)} documents, expected 12 to 15")
    for doc in docs:
        count = len(doc.read_text(encoding="utf-8").split())
        if not MIN_WORDS <= count <= MAX_WORDS:
            errors.append(f"{doc.name} has {count} words, expected 300 to 600")
    return {doc.stem for doc in docs}


def check_synonyms(errors: list[str]) -> None:
    try:
        synonyms = json.loads(SYNONYMS.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        errors.append(f"mock_synonyms.json is not readable JSON: {exc}")
        return
    if not isinstance(synonyms, dict):
        errors.append("mock_synonyms.json must be an object")
        return
    for term, expansion in synonyms.items():
        if term != term.lower():
            errors.append(f"synonym key {term!r} is not lower-case")
        if not isinstance(expansion, str) or not expansion.strip():
            errors.append(f"synonym {term!r} has no expansion")


def check_item(item: object, slugs: set[str], errors: list[str]) -> None:
    if not isinstance(item, dict):
        errors.append(f"item is not an object: {item!r}")
        return
    name = item.get("id", "<no id>")
    if set(item) != FIELDS:
        errors.append(f"{name}: fields are {sorted(item)}, expected {sorted(FIELDS)}")
        return
    if not isinstance(item["id"], str) or not item["id"].strip():
        errors.append(f"{name}: id must be a non-empty string")
    if not isinstance(item["question"], str) or not item["question"].strip():
        errors.append(f"{name}: question is empty")
    sources = item["expected_sources"]
    if not isinstance(sources, list) or not all(isinstance(s, str) for s in sources):
        errors.append(f"{name}: expected_sources must be a list of strings")
        return
    if item["category"] not in EXPECTED_COUNTS:
        errors.append(f"{name}: unknown category {item['category']!r}")
        return
    for slug in sources:
        if slug not in slugs:
            errors.append(f"{name}: expected source {slug!r} is not in data/corpus")

    answerable = item["category"] != "unanswerable"
    status = "answered" if answerable else "abstained"
    if item["expected_status"] != status:
        errors.append(f"{name}: expected_status should be {status!r}")
    reference = item["reference_answer"]
    if not isinstance(reference, str):
        errors.append(f"{name}: reference_answer must be a string")
    elif answerable and not reference.strip():
        errors.append(f"{name}: reference_answer is empty")
    if answerable and not sources:
        errors.append(f"{name}: an answerable item needs an expected source")
    if not answerable and sources:
        errors.append(f"{name}: an unanswerable item must have no expected source")


def main() -> int:
    errors: list[str] = []
    slugs = check_corpus(errors)
    check_synonyms(errors)
    try:
        items = json.loads(DATASET.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        print(f"FAIL: dataset.json is not readable JSON: {exc}")
        return 1
    if not isinstance(items, list):
        print("FAIL: dataset.json must be a list")
        return 1

    for item in items:
        check_item(item, slugs, errors)
    dicts = [item for item in items if isinstance(item, dict)]
    counts = Counter(item.get("category") for item in dicts)
    if dict(counts) != EXPECTED_COUNTS:
        errors.append(f"category counts are {dict(counts)}, expected {EXPECTED_COUNTS}")
    ids = Counter(str(item.get("id")) for item in dicts)
    for duplicate in sorted(name for name, seen in ids.items() if seen > 1):
        errors.append(f"duplicate id {duplicate!r}")

    if errors:
        print(f"FAIL: {len(errors)} problem(s)")
        for error in errors:
            print(f"  - {error}")
        return 1
    summary = ", ".join(f"{counts[c]} {c}" for c in EXPECTED_COUNTS)
    print(f"OK: {len(items)} items ({summary}); {len(slugs)} corpus documents")
    return 0


if __name__ == "__main__":
    sys.exit(main())
