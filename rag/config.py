"""Central configuration. Every value can be overridden with an environment variable."""
from dataclasses import dataclass, field
from pathlib import Path
import os

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def load_env(path: str | Path | None = None) -> bool:
    """Load KEY=VALUE pairs from a .env file into os.environ.

    Defaults to the .env in the project root, so it works from any working directory.
    override=False: a variable already set in the real environment (shell, CI, Docker) wins,
    so .env only fills in what is missing. Returns True if the file was found and had values.
    """
    return load_dotenv(path or PROJECT_ROOT / ".env", override=False)


def _env(name: str, default):
    value = os.getenv(name)
    if value is None:
        return default
    return type(default)(value)


@dataclass
class Config:
    data_dir: str = field(default_factory=lambda: _env("RAG_DATA_DIR", "data/raw"))
    index_dir: str = field(default_factory=lambda: _env("RAG_INDEX_DIR", "data/index"))
    chunk_size: int = field(default_factory=lambda: _env("RAG_CHUNK_SIZE", 800))       # characters
    chunk_overlap: int = field(default_factory=lambda: _env("RAG_CHUNK_OVERLAP", 150))
    top_k: int = field(default_factory=lambda: _env("RAG_TOP_K", 5))
    # Guardrail: abstain when the best retrieval score is below this value (0 to 1).
    min_retrieval_score: float = field(default_factory=lambda: _env("RAG_MIN_SCORE", 0.15))
    embedder: str = field(default_factory=lambda: _env("RAG_EMBEDDER", "tfidf"))       # tfidf | sentence | azure
    llm: str = field(default_factory=lambda: _env("RAG_LLM", "anthropic"))             # anthropic | azure | offline
    anthropic_model: str = field(default_factory=lambda: _env("ANTHROPIC_MODEL", "claude-sonnet-4-6"))
    max_retries: int = field(default_factory=lambda: _env("RAG_MAX_RETRIES", 2))
    trace_file: str = field(default_factory=lambda: _env("RAG_TRACE_FILE", "data/traces.jsonl"))
