"""API tests: the real FastAPI app, loading a small saved temp index and answering with the offline LLM."""
import pytest
from fastapi.testclient import TestClient

import api


@pytest.fixture()
def client(index, tmp_path, monkeypatch):
    """A TestClient whose pipeline is loaded, as in production, from an index saved on disk."""
    index_dir = tmp_path / "index"
    index.save(str(index_dir))
    settings = {
        "RAG_INDEX_DIR": str(index_dir),
        "RAG_EMBEDDER": "tfidf",
        "RAG_LLM": "offline",
        "RAG_MIN_SCORE": "0.05",
        "RAG_TOP_K": "5",
        "RAG_TRACE_FILE": str(tmp_path / "traces.jsonl"),     # never write to the real data/traces.jsonl
    }
    for key, value in settings.items():
        monkeypatch.setenv(key, value)
    monkeypatch.setattr(api, "_pipeline", None)               # drop any cached pipeline; restored after the test
    return TestClient(api.app)


def test_health():
    client = TestClient(api.app)
    assert client.get("/health").json() == {"status": "ok"}


def test_home_page_is_served():
    resp = TestClient(api.app).get("/")
    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("text/html")
    assert "Trustworthy RAG" in resp.text
    assert 'id="question"' in resp.text                       # the question box is on the page


def test_page_assets_are_served():
    client = TestClient(api.app)
    css = client.get("/static/style.css")
    js = client.get("/static/app.js")
    assert css.status_code == 200 and "text/css" in css.headers["content-type"]
    assert js.status_code == 200 and 'fetch("/ask"' in js.text   # the page calls the real endpoint


def test_ask_returns_a_cited_answer(client):
    resp = client.post("/ask", json={"question": "What triggers asthma?"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["abstained"] is False
    assert body["answer"]
    assert body["citations"][0]["source"] == "asthma.txt"
    assert "asthma.txt" in body["retrieved_sources"]


def test_ask_abstains_on_an_unrelated_question(client):
    resp = client.post("/ask", json={"question": "Who won the football world cup?"})
    assert resp.status_code == 200                            # an abstention is a normal answer, not an error
    body = resp.json()
    assert body["abstained"] is True and body["citations"] == []
    assert body["abstain_reason"].startswith("low retrieval similarity")


@pytest.mark.parametrize("payload", [
    {"question": "hi"},               # shorter than 3 characters
    {"question": "x" * 1001},         # longer than 1000 characters
    {},                               # missing field
])
def test_ask_rejects_invalid_requests(client, payload):
    assert client.post("/ask", json=payload).status_code == 422


def test_ask_returns_503_when_the_index_is_missing(client, tmp_path, monkeypatch):
    monkeypatch.setenv("RAG_INDEX_DIR", str(tmp_path / "no-such-index"))
    resp = client.post("/ask", json={"question": "What triggers asthma?"})
    assert resp.status_code == 503
    assert "build_index" in resp.json()["detail"]


def test_ask_keeps_pii_out_of_the_response_and_the_trace(client, tmp_path):
    resp = client.post("/ask", json={"question": "My SSN is 123-45-6789. What triggers asthma?"})
    assert resp.status_code == 200
    assert "123-45-6789" not in resp.text
    assert "[SSN]" in resp.json()["question"]
    trace = (tmp_path / "traces.jsonl").read_text(encoding="utf-8")
    assert "123-45-6789" not in trace and "[SSN]" in trace
