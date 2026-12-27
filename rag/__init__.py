"""Trustworthy RAG: retrieval-augmented generation with citations, guardrails and evaluation."""
from .config import load_env

# Read API keys and RAG_* settings from .env before any other module touches os.environ.
load_env()
