"""Offline tests: no API keys or downloads needed. The documents below are tiny test fixtures."""
import json

import pytest

from rag.config import Config
from rag.embed import TfidfEmbedder
from rag.evaluate import evaluate, retrieval_metrics
from rag.ingest import load_corpus, split_text
from rag.llm import OfflineLLM
from rag.pipeline import RAGPipeline, redact_pii
from rag.store import HybridIndex

DOCS = {
    "flu.txt": "Influenza basics\nInfluenza is a contagious respiratory illness caused by influenza viruses. "
               "Annual vaccination is the best way to reduce the risk of flu.",
    "asthma.txt": "Asthma basics\nAsthma is a chronic lung disease. Common triggers include tobacco smoke, "
                  "dust mites, and outdoor air pollution.",
    "bp.txt": "Blood pressure basics\nHigh blood pressure often has no warning signs. Measuring blood pressure "
              "regularly is the only way to know if it is high.",
}


@pytest.fixture()
def pipeline(tmp_path):
    for name, text in DOCS.items():
        (tmp_path / name).write_text(text)
    chunks = load_corpus(str(tmp_path), size=300, overlap=50)
    index = HybridIndex(TfidfEmbedder())
    index.build(chunks)
    cfg = Config()
    cfg.trace_file = str(tmp_path / "traces.jsonl")
    cfg.min_retrieval_score = 0.05
    return RAGPipeline(index, OfflineLLM(), cfg)


def test_split_text_respects_size():
    chunks = split_text("word " * 500, size=200, overlap=40)
    assert all(len(c) <= 240 for c in chunks)
    assert len(chunks) > 1


def test_retrieves_correct_source(pipeline):
    hits = pipeline.index.search("What triggers asthma?", top_k=2)
    assert hits[0]["chunk"].source == "asthma.txt"


def test_answer_has_valid_citation(pipeline):
    res = pipeline.ask("How can I reduce my risk of flu?")
    assert not res.abstained
    assert res.citations and res.citations[0]["source"] == "flu.txt"


def test_abstains_when_nothing_relevant(pipeline):
    res = pipeline.ask("Who won the football world cup?")
    assert res.abstained


def test_pii_is_redacted():
    text = redact_pii("My SSN is 123-45-6789 and email a.b@example.com, call 617-555-0100")
    assert "123-45-6789" not in text and "[SSN]" in text and "[EMAIL]" in text and "[PHONE]" in text


def test_order_id_is_not_redacted_as_a_phone_number():
    assert redact_pii("order 1234567890 shipped") == "order 1234567890 shipped"


@pytest.mark.parametrize("phone", [
    "617-555-0100", "617.555.0100", "617 555 0100", "(617) 555-0100", "(617)555-0100",
    "+1 617 555 0100", "1-617-555-0100", "+16175550100",
])
def test_real_phone_formats_are_fully_redacted(phone):
    assert redact_pii(f"call {phone} today") == "call [PHONE] today"   # no stray "(" or "+" left behind


def test_phone_with_extension_is_redacted():
    assert redact_pii("call 617-555-0100x12") == "call [PHONE]x12"


@pytest.mark.parametrize("text", [
    "tracking 123456789012",      # 12 plain digits
    "claim 123,456,7890",         # commas are not phone separators
    "ids 123*456*7890",
    "code 617-555-01001",         # one digit too many
    "dose 120/80 mmHg",
])
def test_other_digit_strings_are_not_redacted(text):
    assert redact_pii(text) == text


def test_bare_ten_digit_number_is_a_known_unredacted_case():
    """Trade-off: without separators or +1 we cannot tell a phone number from an order ID."""
    assert redact_pii("my number is 6175550100") == "my number is 6175550100"


def test_retry_on_invalid_json(pipeline):
    class FlakyLLM:
        calls = 0
        def generate(self, system, user):
            FlakyLLM.calls += 1
            if FlakyLLM.calls == 1:
                return "not json at all", {}
            return json.dumps({"answer": "Vaccination.", "citations": [1], "confidence": "high"}), {}
    pipeline.llm = FlakyLLM()
    res = pipeline.ask("How can I reduce my risk of flu?")
    assert res.retries == 1 and not res.abstained


def test_retrieval_metrics():
    m = retrieval_metrics(["a", "b", "c"], ["b"])
    assert m == {"hit": 1.0, "recall": 1.0, "rr": 0.5}


def test_evaluate_runs(pipeline):
    golden = [
        {"id": "q1", "question": "What triggers asthma?", "relevant_sources": ["asthma.txt"], "answerable": True},
        {"id": "q2", "question": "Who won the football world cup?", "relevant_sources": [], "answerable": False},
    ]
    report = evaluate(pipeline, golden)
    assert report["summary"]["hit_rate@k"] == 1.0
    assert report["summary"]["correct_abstention_rate"] == 1.0
