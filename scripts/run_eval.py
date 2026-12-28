"""Run the evaluation: python -m scripts.run_eval data/eval/golden.jsonl [--judge]"""
import json
import os
import sys

from rag.config import Config
from rag.evaluate import evaluate, load_golden, to_markdown
from rag.llm import get_llm
from scripts.ask import load_pipeline

def report_tag(cfg: Config) -> str:
    """Name for a run's report files. It includes every setting the sweeps change, so runs never overwrite each other."""
    return f"{cfg.embedder}_{cfg.llm}_k{cfg.top_k}_min{cfg.min_retrieval_score}"


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    golden_path = args[0] if args else "data/eval/golden.jsonl"
    cfg = Config()
    pipeline = load_pipeline(cfg)
    judge = get_llm(cfg.llm, cfg.anthropic_model) if "--judge" in sys.argv else None
    report = evaluate(pipeline, load_golden(golden_path), judge_llm=judge)
    os.makedirs("reports", exist_ok=True)
    tag = report_tag(cfg)
    with open(f"reports/eval_{tag}.json", "w") as f:
        json.dump(report, f, indent=2)
    with open(f"reports/eval_{tag}.md", "w") as f:
        f.write(to_markdown(report, f"Evaluation ({tag})"))
    print(json.dumps(report["summary"], indent=2))
    print(f"Saved reports/eval_{tag}.md")

if __name__ == "__main__":
    main()
