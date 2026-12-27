"""Hybrid retrieval: dense vector search + BM25 keyword search, fused with Reciprocal Rank Fusion."""
from __future__ import annotations

import json
import os
import re

import numpy as np
from rank_bm25 import BM25Okapi

from .ingest import Chunk, read_chunks, save_chunks

_TOKEN = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    return _TOKEN.findall(text.lower())


class HybridIndex:
    def __init__(self, embedder):
        self.embedder = embedder
        self.chunks: list[Chunk] = []
        self.vectors: np.ndarray | None = None
        self.bm25: BM25Okapi | None = None

    # ---------- build / persist ----------
    def build(self, chunks: list[Chunk]) -> None:
        if not chunks:
            raise ValueError("No chunks to index. Add documents to the data folder first.")
        self.chunks = chunks
        texts = [c.text for c in chunks]
        self.embedder.fit(texts)
        self.vectors = self.embedder.embed(texts)
        self.bm25 = BM25Okapi([tokenize(t) for t in texts])

    def save(self, index_dir: str) -> None:
        os.makedirs(index_dir, exist_ok=True)
        save_chunks(self.chunks, os.path.join(index_dir, "chunks.jsonl"))
        np.save(os.path.join(index_dir, "vectors.npy"), self.vectors)
        self.embedder.save(os.path.join(index_dir, "embedder.pkl"))
        with open(os.path.join(index_dir, "meta.json"), "w") as f:
            json.dump({"embedder": self.embedder.name, "n_chunks": len(self.chunks)}, f)

    def load(self, index_dir: str) -> None:
        self.chunks = read_chunks(os.path.join(index_dir, "chunks.jsonl"))
        self.vectors = np.load(os.path.join(index_dir, "vectors.npy"))
        self.embedder.load(os.path.join(index_dir, "embedder.pkl"))
        self.bm25 = BM25Okapi([tokenize(c.text) for c in self.chunks])

    # ---------- search ----------
    def search(self, query: str, top_k: int = 5, rrf_k: int = 60) -> list[dict]:
        """Return top_k chunks with fused rank score and the raw dense cosine similarity."""
        q = self.embedder.embed([query])[0]
        dense = self.vectors @ q
        sparse = self.bm25.get_scores(tokenize(query))
        dense_rank = np.argsort(-dense)
        sparse_rank = np.argsort(-sparse)
        fused: dict[int, float] = {}
        for rank, idx in enumerate(dense_rank[: top_k * 4]):
            fused[idx] = fused.get(idx, 0.0) + 1.0 / (rrf_k + rank + 1)
        for rank, idx in enumerate(sparse_rank[: top_k * 4]):
            if sparse[idx] > 0:
                fused[idx] = fused.get(idx, 0.0) + 1.0 / (rrf_k + rank + 1)
        best = sorted(fused, key=fused.get, reverse=True)[:top_k]
        return [
            {"chunk": self.chunks[i], "rrf": round(fused[i], 5), "similarity": round(float(dense[i]), 4)}
            for i in best
        ]
