"""Ask a question from the command line: python -m scripts.ask "your question" """
import json
import sys
from dataclasses import asdict

from rag.config import Config
from rag.embed import get_embedder
from rag.llm import get_llm
from rag.pipeline import RAGPipeline
from rag.store import HybridIndex

def load_pipeline(cfg: Config | None = None) -> RAGPipeline:
    cfg = cfg or Config()
    index = HybridIndex(get_embedder(cfg.embedder))
    index.load(cfg.index_dir)
    return RAGPipeline(index, get_llm(cfg.llm, cfg.anthropic_model), cfg)

if __name__ == "__main__":
    result = load_pipeline().ask(" ".join(sys.argv[1:]) or "What is this corpus about?")
    print(json.dumps(asdict(result), indent=2))
