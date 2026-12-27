"""Chunk the documents in data/raw, embed them, and save a hybrid index."""
from rag.config import Config
from rag.embed import get_embedder
from rag.ingest import load_corpus
from rag.store import HybridIndex

def main():
    cfg = Config()
    chunks = load_corpus(cfg.data_dir, cfg.chunk_size, cfg.chunk_overlap)
    index = HybridIndex(get_embedder(cfg.embedder))
    index.build(chunks)
    index.save(cfg.index_dir)
    sources = len({c.source for c in chunks})
    print(f"Indexed {len(chunks)} chunks from {sources} documents with the '{cfg.embedder}' embedder -> {cfg.index_dir}")

if __name__ == "__main__":
    main()
