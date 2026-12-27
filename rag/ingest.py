"""Load documents (.txt, .md, .html, .pdf) and split them into overlapping chunks with metadata."""
from __future__ import annotations

import hashlib
import json
import os
import re
from dataclasses import dataclass, asdict

from bs4 import BeautifulSoup


@dataclass
class Chunk:
    chunk_id: str
    source: str      # file name, used for citations and retrieval evaluation
    title: str
    text: str
    position: int    # chunk number within the source


def _read_file(path: str) -> tuple[str, str]:
    """Return (title, plain_text) for a supported file."""
    name = os.path.basename(path)
    ext = os.path.splitext(name)[1].lower()
    if ext in {".txt", ".md"}:
        with open(path, encoding="utf-8", errors="ignore") as f:
            text = f.read()
        first = text.strip().splitlines()[0] if text.strip() else name
        return first.lstrip("# ").strip()[:120], text
    if ext in {".html", ".htm"}:
        with open(path, encoding="utf-8", errors="ignore") as f:
            soup = BeautifulSoup(f.read(), "html.parser")
        for tag in soup(["script", "style", "nav", "header", "footer", "aside", "form"]):
            tag.decompose()
        main = soup.find("main") or soup.body or soup
        title = soup.title.get_text(strip=True) if soup.title else name
        return title, main.get_text("\n", strip=True)
    if ext == ".pdf":
        from pypdf import PdfReader
        reader = PdfReader(path)
        text = "\n".join(page.extract_text() or "" for page in reader.pages)
        return name, text
    raise ValueError(f"Unsupported file type: {path}")


def _clean(text: str) -> str:
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def split_text(text: str, size: int, overlap: int) -> list[str]:
    """Split on paragraph boundaries where possible, with character overlap between chunks."""
    if overlap >= size:
        raise ValueError("chunk_overlap must be smaller than chunk_size")
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n|\n", text) if p.strip()]
    chunks, current = [], ""
    for para in paragraphs:
        if len(current) + len(para) + 1 <= size:
            current = f"{current}\n{para}".strip()
            continue
        if current:
            chunks.append(current)
            current = current[-overlap:] if overlap else ""
        while len(para) > size:                      # very long paragraph: hard split
            piece = para[: size - len(current)]
            chunks.append(f"{current}\n{piece}".strip())
            para = para[len(piece):]
            current = chunks[-1][-overlap:] if overlap else ""
        current = f"{current}\n{para}".strip()
    if current:
        chunks.append(current)
    return chunks


def load_corpus(data_dir: str, size: int = 800, overlap: int = 150) -> list[Chunk]:
    chunks: list[Chunk] = []
    for name in sorted(os.listdir(data_dir)):
        path = os.path.join(data_dir, name)
        if not os.path.isfile(path) or name.startswith("."):
            continue
        try:
            title, raw = _read_file(path)
        except ValueError:
            continue
        for i, piece in enumerate(split_text(_clean(raw), size, overlap)):
            cid = hashlib.sha1(f"{name}:{i}:{piece[:50]}".encode()).hexdigest()[:12]
            chunks.append(Chunk(cid, name, title, piece, i))
    return chunks


def save_chunks(chunks: list[Chunk], path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(asdict(c)) + "\n")


def read_chunks(path: str) -> list[Chunk]:
    with open(path, encoding="utf-8") as f:
        return [Chunk(**json.loads(line)) for line in f if line.strip()]
