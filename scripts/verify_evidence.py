"""Check a golden-set file: structure, that every evidence quote really appears in its source page,
and that questions are paraphrased rather than copied from the pages.

Usage: python -m scripts.verify_evidence data/eval/golden_draft.jsonl
"""
import json
import os
import re
import sys

from bs4 import BeautifulSoup

from rag.ingest import _clean, _read_file, read_chunks

REQUIRED = ["id", "type", "question", "relevant_sources", "answerable", "reference_answer", "evidence"]
COPY_WORDS = 6        # a question sharing this many consecutive words with a page counts as copied


def squash(text: str) -> str:
    """Remove all whitespace, so line breaks around links in the HTML don't break quote matching."""
    return re.sub(r"\s+", "", text)


def words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def ngrams(tokens: list[str], n: int) -> set[tuple]:
    return {tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1)}


def load_pages(raw_dir: str) -> dict[str, dict]:
    """For each file: its whole text, the text the index sees (main content only), and its word n-grams."""
    pages = {}
    for name in sorted(os.listdir(raw_dir)):
        path = os.path.join(raw_dir, name)
        if name.startswith(".") or not os.path.isfile(path):
            continue
        with open(path, encoding="utf-8", errors="ignore") as f:
            raw = f.read()
        full = BeautifulSoup(raw, "html.parser").get_text(" ") if name.endswith((".html", ".htm")) else raw
        pages[name] = {
            "full": squash(full),
            "indexed": squash(_clean(_read_file(path)[1])),
            "grams": ngrams(words(full), COPY_WORDS),
        }
    return pages


def verify(records: list[dict], pages: dict[str, dict], chunks: list[str] = ()) -> tuple[list[str], list[str]]:
    """Return (problems, warnings). `chunks` are whitespace-squashed chunk texts, if an index exists."""
    problems, warnings, seen = [], [], set()
    for r in records:
        rid = r.get("id", "?")
        missing = [k for k in REQUIRED if k not in r]
        if missing:
            problems.append(f"{rid}: missing fields {missing}")
            continue
        if rid in seen:
            problems.append(f"{rid}: duplicate id")
        seen.add(rid)

        kind, sources, evidence = r["type"], r["relevant_sources"], r["evidence"]
        if kind not in {"a", "b", "c", "d"}:
            problems.append(f"{rid}: type must be a, b, c or d, got {kind!r}")
        if kind == "d":
            if r["answerable"] or sources or evidence:
                problems.append(f"{rid}: type d needs answerable=false, no sources and no evidence")
        else:
            if not r["answerable"] or not sources or not evidence:
                problems.append(f"{rid}: type {kind} needs answerable=true, sources and evidence")
            if kind == "a" and len(sources) != 1:
                problems.append(f"{rid}: type a needs exactly one source")
            if kind == "b" and len(sources) < 2:
                problems.append(f"{rid}: type b needs at least two sources")

        unknown = [s for s in sources if s not in pages]
        if unknown:
            problems.append(f"{rid}: source file not in data/raw: {unknown}")
        sources = [s for s in sources if s in pages]

        supported = set()
        for quote in evidence:
            sq = squash(quote)
            if not sq:
                problems.append(f"{rid}: empty evidence quote")
                continue
            found = [s for s in sources if sq in pages[s]["full"]]
            if not found:
                problems.append(f"{rid}: quote not found in {sources}: {quote[:70]!r}")
                continue
            supported.update(found)
            if not any(sq in pages[s]["indexed"] for s in found):
                problems.append(f"{rid}: quote is on the page but not in the indexed text: {quote[:70]!r}")
            elif chunks and not any(sq in c for c in chunks):
                warnings.append(f"{rid}: quote spans two chunks, retrieval needs both: {quote[:70]!r}")
        if kind == "b":
            for s in sources:
                if s not in supported:
                    problems.append(f"{rid}: type b but no evidence quote comes from {s}")

        q_grams = ngrams(words(r["question"]), COPY_WORDS)
        for name, page in pages.items():
            shared = q_grams & page["grams"]
            if shared:
                problems.append(f"{rid}: question copies page wording from {name}: {' '.join(next(iter(shared)))!r}")
    return problems, warnings


def main(path: str, raw_dir: str = "data/raw", index_dir: str = "data/index") -> int:
    with open(path, encoding="utf-8") as f:
        records = [json.loads(line) for line in f if line.strip()]
    chunk_file = os.path.join(index_dir, "chunks.jsonl")
    chunks = [squash(c.text) for c in read_chunks(chunk_file)] if os.path.exists(chunk_file) else []
    problems, warnings = verify(records, load_pages(raw_dir), chunks)

    counts = {k: sum(r.get("type") == k for r in records) for k in "abcd"}
    quotes = sum(len(r.get("evidence", [])) for r in records)
    print(f"{len(records)} questions {counts}, {quotes} evidence quotes checked, chunk check: {'on' if chunks else 'off (no index)'}")
    for w in warnings:
        print("WARN  ", w)
    for p in problems:
        print("FAIL  ", p)
    print(f"{len(problems)} problems, {len(warnings)} warnings")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else "data/eval/golden.jsonl"))
