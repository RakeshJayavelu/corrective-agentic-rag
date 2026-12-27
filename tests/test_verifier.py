"""Verifier: citation validity, coverage ratio, the is_grounded rule and the LLM judge."""

from corrective_rag.llm import MockLLM
from corrective_rag.schemas import DocumentChunk, DraftAnswer
from corrective_rag.verifier.grounding import (
    check_citations,
    extract_citation_ids,
    llm_judge,
    split_sentences,
    verify,
)

REFUND = DocumentChunk(
    chunk_id="refund-policy#01",
    source="refund-policy.md",
    text="Refunds are processed within 7 business days of approval.",
    score=0.9,
)
LIMITS = DocumentChunk(
    chunk_id="transfer-limits#02",
    source="transfer-limits.md",
    text="The daily transfer limit for verified accounts is Rs. 100000.",
    score=0.8,
)
CHUNKS = [REFUND, LIMITS]

GOOD_ANSWER = (
    "Refunds are processed within 7 business days of approval [refund-policy#01]. "
    "The daily transfer limit for verified accounts is Rs. 100000 [transfer-limits#02]."
)


def no_complaints(draft, cited_chunks):
    return []


class RecordingJudge:
    def __init__(self, claims=()):
        self.claims = list(claims)
        self.seen = []

    def __call__(self, draft, cited_chunks):
        self.seen.append([c.chunk_id for c in cited_chunks])
        return self.claims


def test_extract_citation_ids_keeps_order_and_drops_repeats_and_non_ids():
    text = "A [b-doc#02]. B [a-doc#01] and [b-doc#02]. See [the docs](http://x/y#z) and [1]."
    assert extract_citation_ids(text) == ["b-doc#02", "a-doc#01"]


def test_valid_citations_are_grounded():
    draft = DraftAnswer(answer=GOOD_ANSWER, cited_chunk_ids=[REFUND.chunk_id, LIMITS.chunk_id])
    judge = RecordingJudge()
    report = verify(draft, CHUNKS, judge, min_coverage=1.0)
    assert report.is_grounded is True
    assert report.invalid_citation_ids == []
    assert report.unsupported_claims == []
    assert report.citation_coverage_ratio == 1.0
    assert judge.seen == [[REFUND.chunk_id, LIMITS.chunk_id]]


def test_invented_chunk_id_is_invalid_and_not_grounded():
    draft = DraftAnswer(
        answer="Refunds are processed within 7 business days [invented-source#99].",
        cited_chunk_ids=["invented-source#99"],
    )
    report = verify(draft, CHUNKS, no_complaints, min_coverage=1.0)
    assert report.invalid_citation_ids == ["invented-source#99"]
    assert report.citation_coverage_ratio == 0.0
    assert report.is_grounded is False


def test_one_invented_id_fails_even_if_every_sentence_also_has_a_valid_one():
    draft = DraftAnswer(
        answer="Refunds take 7 business days [refund-policy#01] [invented-source#99].",
        cited_chunk_ids=[REFUND.chunk_id, "invented-source#99"],
    )
    report = verify(draft, CHUNKS, no_complaints, min_coverage=1.0)
    assert report.citation_coverage_ratio == 1.0
    assert report.invalid_citation_ids == ["invented-source#99"]
    assert report.is_grounded is False


def test_no_citations_at_all_fails_without_calling_the_judge():
    draft = DraftAnswer(answer="Refunds are processed within 7 business days.", cited_chunk_ids=[])
    judge = RecordingJudge()
    report = verify(draft, CHUNKS, judge, min_coverage=0.0)
    assert report.is_grounded is False
    assert report.invalid_citation_ids == []
    assert report.citation_coverage_ratio == 0.0
    assert judge.seen == []


def test_id_in_text_but_missing_from_cited_chunk_ids():
    # SPEC §5.6: cited_chunk_ids must be non-empty, even when the inline citation is valid.
    unlisted = DraftAnswer(
        answer="Refunds take 7 business days [refund-policy#01].", cited_chunk_ids=[]
    )
    assert check_citations(unlisted, CHUNKS) == ([], 1.0)
    assert verify(unlisted, CHUNKS, no_complaints, 1.0).is_grounded is False
    listed = unlisted.model_copy(update={"cited_chunk_ids": [REFUND.chunk_id]})
    assert verify(listed, CHUNKS, no_complaints, 1.0).is_grounded is True

    invented = DraftAnswer(
        answer="Refunds take 7 business days [refund-policy#01]. Fees are zero [fees#07].",
        cited_chunk_ids=[REFUND.chunk_id],
    )
    report = verify(invented, CHUNKS, no_complaints, 1.0)
    assert report.invalid_citation_ids == ["fees#07"]
    assert report.is_grounded is False


def test_id_in_cited_chunk_ids_but_missing_from_text():
    # A listed id does not cover any sentence, and an invented listed id is still invalid.
    listed_only = DraftAnswer(
        answer="Refunds take 7 business days.", cited_chunk_ids=[REFUND.chunk_id]
    )
    report = verify(listed_only, CHUNKS, no_complaints, 0.0)
    assert report.invalid_citation_ids == []
    assert report.citation_coverage_ratio == 0.0
    assert report.is_grounded is False

    invented = DraftAnswer(
        answer="Refunds take 7 business days [refund-policy#01].",
        cited_chunk_ids=[REFUND.chunk_id, "fees#07"],
    )
    report = verify(invented, CHUNKS, no_complaints, 1.0)
    assert report.invalid_citation_ids == ["fees#07"]
    assert report.citation_coverage_ratio == 1.0
    assert report.is_grounded is False


def test_coverage_ratio_on_a_mixed_answer():
    # Four sentences: two validly cited, one uncited, one citing an invented id.
    draft = DraftAnswer(
        answer=(
            "Refunds take 7 business days [refund-policy#01]. "
            "The daily limit is Rs. 100000 [transfer-limits#02]. "
            "Support is available at all hours. "
            "Disputes close in a week [invented-source#99]."
        ),
        cited_chunk_ids=[REFUND.chunk_id, LIMITS.chunk_id, "invented-source#99"],
    )
    invalid, coverage = check_citations(draft, CHUNKS)
    assert invalid == ["invented-source#99"]
    assert coverage == 0.5


def test_coverage_counts_a_citation_placed_after_the_full_stop_and_bullets():
    draft = DraftAnswer(
        answer=(
            "Refunds take 7 business days. [refund-policy#01] Support never sleeps.\n"
            "- The daily limit is Rs. 100000 [transfer-limits#02]."
        ),
        cited_chunk_ids=[REFUND.chunk_id, LIMITS.chunk_id],
    )
    invalid, coverage = check_citations(draft, CHUNKS)
    assert invalid == []
    assert coverage == 2 / 3


def test_unsupported_claim_makes_is_grounded_false():
    draft = DraftAnswer(answer=GOOD_ANSWER, cited_chunk_ids=[REFUND.chunk_id, LIMITS.chunk_id])
    report = verify(draft, CHUNKS, RecordingJudge(["Refunds are instant"]), min_coverage=1.0)
    assert report.invalid_citation_ids == []
    assert report.citation_coverage_ratio == 1.0
    assert report.unsupported_claims == ["Refunds are instant"]
    assert report.is_grounded is False


def test_judge_receives_only_validly_cited_chunks():
    draft = DraftAnswer(
        answer="Refunds take 7 business days [refund-policy#01] [invented-source#99].",
        cited_chunk_ids=[REFUND.chunk_id],
    )
    judge = RecordingJudge()
    verify(draft, CHUNKS, judge, 1.0)
    assert judge.seen == [[REFUND.chunk_id]]


def test_min_coverage_threshold_is_respected():
    draft = DraftAnswer(
        answer="Refunds take 7 business days [refund-policy#01]. Support is always available.",
        cited_chunk_ids=[REFUND.chunk_id],
    )
    strict = verify(draft, CHUNKS, no_complaints, min_coverage=1.0)
    assert strict.citation_coverage_ratio == 0.5
    assert strict.is_grounded is False
    assert verify(draft, CHUNKS, no_complaints, min_coverage=0.5).is_grounded is True
    assert verify(draft, CHUNKS, no_complaints, min_coverage=0.51).is_grounded is False


def test_llm_judge_with_mock_llm_flags_unsupported_and_passes_supported():
    llm = MockLLM()
    supported = "Refunds are processed within 7 business days of approval [refund-policy#01]."
    made_up = "Every customer receives a free laptop after each dispute [refund-policy#01]."

    good = DraftAnswer(answer=supported, cited_chunk_ids=[REFUND.chunk_id])
    report = verify(good, CHUNKS, llm_judge(llm), min_coverage=1.0)
    assert report.unsupported_claims == []
    assert report.is_grounded is True
    assert llm.calls == 1

    bad = DraftAnswer(answer=f"{supported} {made_up}", cited_chunk_ids=[REFUND.chunk_id])
    report = verify(bad, CHUNKS, llm_judge(llm), min_coverage=1.0)
    assert len(report.unsupported_claims) == 1
    assert "free laptop" in report.unsupported_claims[0]
    assert report.citation_coverage_ratio == 1.0
    assert report.is_grounded is False
    assert llm.calls == 2


def test_valid_id_listed_but_never_cited_inline_is_not_grounded():
    # Every sentence is validly cited, but the list also claims a chunk no sentence uses.
    draft = DraftAnswer(
        answer="Refunds take 7 business days [refund-policy#01].",
        cited_chunk_ids=[REFUND.chunk_id, LIMITS.chunk_id],
    )
    report = verify(draft, CHUNKS, no_complaints, 1.0)
    assert report.invalid_citation_ids == []
    assert report.citation_coverage_ratio == 1.0
    assert report.is_grounded is False


def test_yes_and_no_openers_are_treated_alike():
    for opener in ("Yes.", "No.", "Yes,", "No!"):
        draft = DraftAnswer(
            answer=f"{opener} Refunds take 7 business days [refund-policy#01].",
            cited_chunk_ids=[REFUND.chunk_id],
        )
        assert len(split_sentences(draft.answer)) == 1, opener
        assert check_citations(draft, CHUNKS) == ([], 1.0), opener
        assert verify(draft, CHUNKS, no_complaints, 1.0).is_grounded is True, opener

    # The opener does not hide an uncited claim, and alone it is an uncited sentence.
    uncited = DraftAnswer(
        answer="Yes. Refunds are instant. They take 7 days [refund-policy#01].",
        cited_chunk_ids=[REFUND.chunk_id],
    )
    assert check_citations(uncited, CHUNKS) == ([], 0.5)
    assert check_citations(DraftAnswer(answer="No.", cited_chunk_ids=[]), CHUNKS) == ([], 0.0)


def test_abbreviations_do_not_end_a_sentence():
    for text in (
        "The fee is approx. 5 dollars [refund-policy#01].",
        "Some fees apply, e.g. 5 dollars per refund [refund-policy#01].",
        "Card vs. Wallet refunds take the same time [refund-policy#01].",
        "Cards, wallets etc. Fees are refunded too [refund-policy#01].",
        "The limit is Rs. 100000 under rule No. 5 of the U.S. policy [refund-policy#01].",
    ):
        draft = DraftAnswer(answer=text, cited_chunk_ids=[REFUND.chunk_id])
        assert split_sentences(text) == [text]
        assert check_citations(draft, CHUNKS) == ([], 1.0), text


def test_uncited_sentence_starting_with_a_symbol_or_lower_case_lowers_coverage():
    for second in ("$5 is charged otherwise.", "a fee of 5 dollars is charged otherwise."):
        draft = DraftAnswer(
            answer=f"Refunds take 7 business days [refund-policy#01]. {second}",
            cited_chunk_ids=[REFUND.chunk_id],
        )
        assert split_sentences(draft.answer)[1] == second
        invalid, coverage = check_citations(draft, CHUNKS)
        assert (invalid, coverage) == ([], 0.5)
        assert verify(draft, CHUNKS, no_complaints, 1.0).is_grounded is False


def test_several_ids_in_one_bracket_are_separate_citations():
    both = [REFUND.chunk_id, LIMITS.chunk_id]
    for bracket in (
        "[refund-policy#01, transfer-limits#02]",
        "[refund-policy#01,transfer-limits#02]",
        "[refund-policy#01; transfer-limits#02]",
    ):
        draft = DraftAnswer(answer=f"Refunds and limits are fixed {bracket}.", cited_chunk_ids=both)
        assert extract_citation_ids(draft.answer) == both, bracket
        judge = RecordingJudge()
        report = verify(draft, CHUNKS, judge, 1.0)
        assert report.invalid_citation_ids == []
        assert report.citation_coverage_ratio == 1.0
        assert report.is_grounded is True
        assert judge.seen == [both]

    # An invented id inside a shared bracket is reported by its own name.
    mixed = DraftAnswer(
        answer="Refunds take 7 days [refund-policy#01, fees#07].", cited_chunk_ids=both[:1]
    )
    report = verify(mixed, CHUNKS, no_complaints, 1.0)
    assert report.invalid_citation_ids == ["fees#07"]
    assert report.is_grounded is False


def test_mock_judge_reads_several_ids_in_one_bracket():
    both = [REFUND.chunk_id, LIMITS.chunk_id]
    claim = (
        "Refunds are processed within 7 business days "
        "and the daily transfer limit is Rs. 100000"
    )
    for bracket in (
        "[refund-policy#01,transfer-limits#02]",
        "[refund-policy#01, transfer-limits#02]",
        "[refund-policy#01; transfer-limits#02]",
    ):
        draft = DraftAnswer(answer=f"{claim} {bracket}.", cited_chunk_ids=both)
        report = verify(draft, CHUNKS, llm_judge(MockLLM()), min_coverage=1.0)
        assert report.unsupported_claims == [], bracket
        assert report.is_grounded is True, bracket

        # An unsupported claim is still caught, and the shared bracket is removed from its text.
        bad = DraftAnswer(
            answer=f"Cashback vouchers expire after ninety calendar months {bracket}.",
            cited_chunk_ids=both,
        )
        report = verify(bad, CHUNKS, llm_judge(MockLLM()), min_coverage=1.0)
        assert len(report.unsupported_claims) == 1, bracket
        assert "#" not in report.unsupported_claims[0], bracket
        assert report.is_grounded is False, bracket
