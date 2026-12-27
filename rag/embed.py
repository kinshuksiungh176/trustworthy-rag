"""Embedding backends. TF-IDF works offline with no downloads; the others are drop-in upgrades."""
from __future__ import annotations

import os
import pickle

import numpy as np


class TfidfEmbedder:
    """Offline baseline. Fit on the corpus, then embed queries in the same space."""

    name = "tfidf"

    def __init__(self):
        from sklearn.feature_extraction.text import TfidfVectorizer
        self.vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, stop_words="english")

    def fit(self, texts: list[str]) -> None:
        self.vec.fit(texts)

    def embed(self, texts: list[str]) -> np.ndarray:
        m = self.vec.transform(texts).toarray().astype("float32")
        return _normalize(m)

    def save(self, path: str) -> None:
        with open(path, "wb") as f:
            pickle.dump(self.vec, f)

    def load(self, path: str) -> None:
        with open(path, "rb") as f:
            self.vec = pickle.load(f)


class SentenceEmbedder:
    """Dense embeddings with sentence-transformers (downloads a small model on first use)."""

    name = "sentence"

    def __init__(self, model: str = "sentence-transformers/all-MiniLM-L6-v2"):
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(model)

    def fit(self, texts):  # no fitting needed
        pass

    def embed(self, texts: list[str]) -> np.ndarray:
        return _normalize(np.asarray(self.model.encode(texts, batch_size=32), dtype="float32"))

    def save(self, path):
        pass

    def load(self, path):
        pass


class AzureOpenAIEmbedder:
    """Azure OpenAI embeddings. Needs AZURE_OPENAI_ENDPOINT, AZURE_OPENAI_API_KEY,
    AZURE_OPENAI_EMBED_DEPLOYMENT (and optionally AZURE_OPENAI_API_VERSION)."""

    name = "azure"

    def __init__(self):
        from openai import AzureOpenAI
        self.client = AzureOpenAI(
            azure_endpoint=os.environ["AZURE_OPENAI_ENDPOINT"],
            api_key=os.environ["AZURE_OPENAI_API_KEY"],
            api_version=os.getenv("AZURE_OPENAI_API_VERSION", "2024-06-01"),
        )
        self.deployment = os.environ["AZURE_OPENAI_EMBED_DEPLOYMENT"]

    def fit(self, texts):
        pass

    def embed(self, texts: list[str]) -> np.ndarray:
        out = []
        for i in range(0, len(texts), 64):
            resp = self.client.embeddings.create(model=self.deployment, input=texts[i:i + 64])
            out.extend(d.embedding for d in resp.data)
        return _normalize(np.asarray(out, dtype="float32"))

    def save(self, path):
        pass

    def load(self, path):
        pass


def _normalize(m: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(m, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return m / norms


def get_embedder(name: str):
    return {"tfidf": TfidfEmbedder, "sentence": SentenceEmbedder, "azure": AzureOpenAIEmbedder}[name]()
