"""Shared fixtures: a tiny three-document corpus indexed in a temp folder. Offline, no API keys."""
import pytest

from rag.config import Config
from rag.embed import TfidfEmbedder
from rag.ingest import load_corpus
from rag.llm import OfflineLLM
from rag.pipeline import RAGPipeline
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
def index(tmp_path):
    """A hybrid index over DOCS."""
    docs_dir = tmp_path / "docs"
    docs_dir.mkdir()
    for name, text in DOCS.items():
        (docs_dir / name).write_text(text, encoding="utf-8")
    idx = HybridIndex(TfidfEmbedder())
    idx.build(load_corpus(str(docs_dir), size=300, overlap=50))
    return idx


@pytest.fixture()
def pipeline(index, tmp_path):
    """A pipeline over that index using the offline LLM. Values a developer's .env could change are pinned."""
    cfg = Config()
    cfg.trace_file = str(tmp_path / "traces.jsonl")
    cfg.min_retrieval_score = 0.05
    cfg.top_k = 5
    cfg.max_retries = 2
    return RAGPipeline(index, OfflineLLM(), cfg)
