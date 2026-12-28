"""run_eval names its report files so that runs with different settings never overwrite each other."""
from rag.config import Config
from scripts.run_eval import report_tag


def make_cfg(**overrides):
    cfg = Config()
    cfg.embedder, cfg.llm, cfg.top_k, cfg.min_retrieval_score = "tfidf", "anthropic", 5, 0.15
    for key, value in overrides.items():
        setattr(cfg, key, value)
    return cfg


def test_tag_contains_every_swept_setting():
    assert report_tag(make_cfg()) == "tfidf_anthropic_k5_min0.15"


def test_different_settings_give_different_tags():
    tags = {
        report_tag(make_cfg()),
        report_tag(make_cfg(min_retrieval_score=0.05)),
        report_tag(make_cfg(min_retrieval_score=0.0)),
        report_tag(make_cfg(embedder="sentence")),
        report_tag(make_cfg(top_k=3)),
        report_tag(make_cfg(llm="azure")),
    }
    assert len(tags) == 6
