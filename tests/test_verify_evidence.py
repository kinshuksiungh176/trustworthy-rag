"""verify_evidence catches bad golden-set records. Uses tiny pages in a temp folder; no network or index."""
import pytest

from scripts.verify_evidence import load_pages, verify

PAGE_A = ("<html><body><main>Asthma basics. Asthma is a chronic lung disease that makes breathing hard.<br>"
          "A doctor may do a <a href='#'>breathing test</a>, called spirometry, to check the lungs.</main>"
          "<footer>Footer only text about vaccines</footer></body></html>")
PAGE_B = "<html><body><main>Flu is a contagious respiratory illness caused by influenza viruses.</main></body></html>"


@pytest.fixture()
def pages(tmp_path):
    (tmp_path / "asthma.html").write_text(PAGE_A, encoding="utf-8")
    (tmp_path / "flu.html").write_text(PAGE_B, encoding="utf-8")
    return load_pages(str(tmp_path))


def record(**overrides):
    base = {"id": "q1", "type": "a", "question": "Which exam checks how well the lungs perform?",
            "relevant_sources": ["asthma.html"], "answerable": True, "reference_answer": "Spirometry.",
            "evidence": ["A doctor may do a breathing test, called spirometry, to check the lungs."]}
    base.update(overrides)
    return base


def problems_for(pages, **overrides):
    return verify([record(**overrides)], pages)[0]


def test_valid_record_passes_even_with_a_link_inside_the_quote(pages):
    assert problems_for(pages) == []


def test_quote_that_is_not_on_the_page_fails(pages):
    out = problems_for(pages, evidence=["Asthma is cured by a single vaccine."])
    assert len(out) == 1 and "not found" in out[0]


def test_quote_from_the_wrong_source_fails(pages):
    out = problems_for(pages, evidence=["Flu is a contagious respiratory illness caused by influenza viruses."])
    assert any("not found" in p for p in out)


def test_quote_outside_the_indexed_main_content_fails(pages):
    out = problems_for(pages, evidence=["Footer only text about vaccines"])
    assert len(out) == 1 and "not in the indexed text" in out[0]


def test_question_copied_from_the_page_fails(pages):
    out = problems_for(pages, question="Asthma is a chronic lung disease that makes breathing hard?")
    assert any("copies page wording" in p for p in out)


def test_unanswerable_question_must_have_no_evidence_or_sources(pages):
    out = problems_for(pages, type="d", answerable=False)
    assert any("type d" in p for p in out)
    assert problems_for(pages, type="d", answerable=False, relevant_sources=[], evidence=[]) == []


def test_two_document_question_needs_evidence_from_each_source(pages):
    out = problems_for(pages, type="b", relevant_sources=["asthma.html", "flu.html"])
    assert any("no evidence quote comes from flu.html" in p for p in out)


def test_missing_field_and_duplicate_id_are_reported(pages):
    problems, _ = verify([{"id": "q1"}, record(), record()], pages)
    assert any("missing fields" in p for p in problems)
    assert any("duplicate id" in p for p in problems)
