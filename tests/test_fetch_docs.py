"""fetch_docs must save the page bytes as the server sent them, with no network access in the test."""
import requests

from scripts import fetch_docs

HTML = '<html><head><meta charset="UTF-8"><title>Test</title></head><body><main>Español, Alzheimer’s</main></body></html>'


class FakeResponse:
    """Mimics CDC: UTF-8 bytes, no charset in the headers, so .text wrongly decodes them as ISO-8859-1."""

    def __init__(self, data: bytes):
        self.content = data
        self.text = data.decode("iso-8859-1")

    def raise_for_status(self):
        pass


def test_saved_page_keeps_utf8_characters(tmp_path, monkeypatch):
    monkeypatch.setattr(requests, "get", lambda url, timeout: FakeResponse(HTML.encode("utf-8")))
    monkeypatch.setattr(fetch_docs.time, "sleep", lambda s: None)
    urls = tmp_path / "urls.txt"
    urls.write_text("https://example.org/topic/about/index.html\n", encoding="utf-8")
    out_dir = tmp_path / "raw"

    fetch_docs.main(str(urls), str(out_dir))

    saved = (out_dir / "topic_about.html").read_text(encoding="utf-8")
    assert "Español" in saved and "Alzheimer’s" in saved
    assert "Ã" not in saved                                   # the telltale mojibake character
