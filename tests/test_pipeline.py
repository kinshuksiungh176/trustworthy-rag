"""Offline tests: no API keys or downloads needed. The tiny corpus and the `pipeline` fixture are in conftest.py."""
import json

import pytest

from rag.evaluate import evaluate, retrieval_metrics
from rag.ingest import split_text
from rag.pipeline import redact_pii

FLU_QUESTION = "How can I reduce my risk of flu?"


class ScriptedLLM:
    """Test double: returns the scripted replies in order (the last one repeats) and records every prompt."""

    def __init__(self, *replies):
        self.replies = replies
        self.prompts = []

    def generate(self, system, user):
        self.prompts.append(user)
        return self.replies[min(len(self.prompts), len(self.replies)) - 1], {}


def reply(answer, citations, confidence="high"):
    return json.dumps({"answer": answer, "citations": citations, "confidence": confidence})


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


# ---------- retrieval and output guardrails ----------

def test_low_similarity_abstains_without_calling_the_llm(pipeline):
    llm = ScriptedLLM(reply("Anything.", [1]))
    pipeline.llm = llm
    res = pipeline.ask("Who won the football world cup?")
    assert res.abstained and res.abstain_reason.startswith("low retrieval similarity")
    assert llm.prompts == []                                    # refused before spending a model call


@pytest.mark.parametrize("citations", [[99], [0], [-1], []])
def test_answer_without_a_valid_citation_is_rejected(pipeline, citations):
    llm = ScriptedLLM(reply("Flu is harmless.", citations))
    pipeline.llm = llm
    res = pipeline.ask(FLU_QUESTION)
    assert res.abstained and res.citations == []
    assert res.answer == "I don't know."                       # the rejected text never reaches the user
    assert "no valid citations" in res.abstain_reason
    assert len(llm.prompts) == pipeline.cfg.max_retries + 1


def test_invalid_citation_triggers_a_retry_and_the_error_is_fed_back(pipeline):
    llm = ScriptedLLM(reply("Vaccination.", [99]), reply("Vaccination.", [1]))
    pipeline.llm = llm
    res = pipeline.ask(FLU_QUESTION)
    assert not res.abstained and res.retries == 1
    assert [c["n"] for c in res.citations] == [1]
    assert "answer had no valid citations" not in llm.prompts[0]
    assert "answer had no valid citations" in llm.prompts[1]


def test_out_of_range_citations_are_dropped_when_another_one_is_valid(pipeline):
    pipeline.llm = ScriptedLLM(reply("Vaccination.", [1, 99]))
    res = pipeline.ask(FLU_QUESTION)
    assert not res.abstained
    assert [c["n"] for c in res.citations] == [1]


@pytest.mark.parametrize("bad_reply", [
    "not json at all",
    json.dumps({"citations": [1]}),                              # valid JSON, "answer" is missing
    json.dumps({"answer": "Vaccination.", "citations": "one"}),  # "citations" has the wrong type
])
def test_abstains_after_retries_are_exhausted(pipeline, bad_reply):
    llm = ScriptedLLM(bad_reply)
    pipeline.llm = llm
    res = pipeline.ask(FLU_QUESTION)
    assert len(llm.prompts) == pipeline.cfg.max_retries + 1     # first try plus the retries, then stop
    assert res.abstained and res.citations == []
    assert res.answer == "I don't know."
    assert res.abstain_reason.startswith("no valid answer after retries")


def test_retries_counts_retries_actually_made(pipeline):
    first_try = ScriptedLLM(reply("Vaccination.", [1]))
    pipeline.llm = first_try
    assert pipeline.ask(FLU_QUESTION).retries == 0              # worked first time: no retries

    one_retry = ScriptedLLM("not json at all", reply("Vaccination.", [1]))
    pipeline.llm = one_retry
    assert pipeline.ask(FLU_QUESTION).retries == 1

    pipeline.cfg.max_retries = 2
    pipeline.llm = ScriptedLLM("not json at all")
    assert pipeline.ask(FLU_QUESTION).retries == 2              # 3 calls in total = original + 2 retries


@pytest.mark.parametrize("max_retries", [0, 1, 3])
def test_max_retries_caps_the_number_of_llm_calls(pipeline, max_retries):
    pipeline.cfg.max_retries = max_retries
    llm = ScriptedLLM("not json at all")
    pipeline.llm = llm
    pipeline.ask(FLU_QUESTION)
    assert len(llm.prompts) == max_retries + 1


@pytest.mark.parametrize("answer", [
    "I don't know.",
    "  i DON'T KNOW based on these passages.",
    "I don\u2019t know.",                      # curly apostrophe
])
def test_model_saying_i_dont_know_is_an_abstention_not_a_retry(pipeline, answer):
    llm = ScriptedLLM(reply(answer, [], "low"))
    pipeline.llm = llm
    res = pipeline.ask(FLU_QUESTION)
    assert res.abstained and res.citations == []
    assert res.abstain_reason == "model said the context does not contain the answer"
    assert res.retries == 0 and len(llm.prompts) == 1          # a valid refusal is not retried
