"""Evaluate retrieval and answers against a golden question set you write and review yourself.

Golden file format (JSON Lines), one question per line:
{"id": "q1", "question": "...", "relevant_sources": ["file.html"], "reference_answer": "...", "answerable": true}
Set "answerable": false for questions the corpus cannot answer; the system should abstain on those.
"""
from __future__ import annotations

import json
import statistics

JUDGE_PROMPT = """You are grading a question-answering system. Using ONLY the passages, decide whether
every factual claim in the ANSWER is supported. Reply with JSON only: {"supported": true or false, "reason": "<short>"}"""


def load_golden(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip() and not line.startswith("//")]
    for r in rows:
        r.setdefault("answerable", True)
        r.setdefault("relevant_sources", [])
    return rows


def retrieval_metrics(retrieved: list[str], relevant: list[str]) -> dict:
    rel = set(relevant)
    if not rel:
        return {}
    hit = any(s in rel for s in retrieved)
    recall = len(rel & set(retrieved)) / len(rel)
    rr = next((1.0 / (i + 1) for i, s in enumerate(retrieved) if s in rel), 0.0)
    return {"hit": float(hit), "recall": recall, "rr": rr}


def judge_faithfulness(llm, index, question: str, answer: str, top_k: int) -> bool | None:
    hits = index.search(question, top_k=top_k)
    passages = "\n\n".join(f"[{i}] {h['chunk'].text}" for i, h in enumerate(hits, 1))
    try:
        raw, _ = llm.generate(JUDGE_PROMPT, f"PASSAGES:\n{passages}\n\nANSWER:\n{answer}")
        start, end = raw.find("{"), raw.rfind("}")
        return bool(json.loads(raw[start:end + 1]).get("supported"))
    except Exception:
        return None


def evaluate(pipeline, golden: list[dict], judge_llm=None) -> dict:
    per_q, ret, latencies = [], [], []
    tokens_in = tokens_out = 0
    for g in golden:
        res = pipeline.ask(g["question"])
        latencies.append(res.latency_ms)
        tokens_in += res.usage.get("input_tokens", 0)
        tokens_out += res.usage.get("output_tokens", 0)
        row = {"id": g.get("id"), "question": g["question"], "answer": res.answer,
               "abstained": res.abstained, "answerable": g["answerable"],
               "retrieved": res.retrieved_sources, "cited": [c["source"] for c in res.citations]}
        if g["answerable"] and g["relevant_sources"]:
            m = retrieval_metrics(res.retrieved_sources, g["relevant_sources"])
            ret.append(m)
            row.update(m)
            if res.citations:
                rel = set(g["relevant_sources"])
                row["citation_precision"] = sum(c in rel for c in row["cited"]) / len(row["cited"])
        if judge_llm is not None and g["answerable"] and not res.abstained:
            row["faithful"] = judge_faithfulness(judge_llm, pipeline.index, g["question"], res.answer, pipeline.cfg.top_k)
        per_q.append(row)

    def mean(key, rows):
        vals = [r[key] for r in rows if r.get(key) is not None]
        return round(sum(vals) / len(vals), 3) if vals else None

    answerable = [r for r in per_q if r["answerable"]]
    unanswerable = [r for r in per_q if not r["answerable"]]
    summary = {
        "n_questions": len(per_q),
        "hit_rate@k": mean("hit", ret),
        "recall@k": mean("recall", ret),
        "mrr": mean("rr", ret),
        "citation_precision": mean("citation_precision", per_q),
        "faithfulness": mean("faithful", per_q),
        "false_abstention_rate": round(sum(r["abstained"] for r in answerable) / len(answerable), 3) if answerable else None,
        "correct_abstention_rate": round(sum(r["abstained"] for r in unanswerable) / len(unanswerable), 3) if unanswerable else None,
        "latency_p50_ms": int(statistics.median(latencies)) if latencies else None,
        "latency_p95_ms": int(sorted(latencies)[max(0, int(len(latencies) * 0.95) - 1)]) if latencies else None,
        "total_input_tokens": tokens_in,
        "total_output_tokens": tokens_out,
    }
    return {"summary": summary, "per_question": per_q}


def to_markdown(report: dict, title: str = "Evaluation report") -> str:
    s = report["summary"]
    lines = [f"# {title}", "", "| Metric | Value |", "|---|---|"]
    lines += [f"| {k} | {v} |" for k, v in s.items()]
    lines += ["", "## Questions needing attention", ""]
    for r in report["per_question"]:
        problem = (r["answerable"] and (r["abstained"] or r.get("hit") == 0.0)) or (not r["answerable"] and not r["abstained"]) or r.get("faithful") is False
        if problem:
            lines.append(f"- **{r['id']}**: {r['question']} | abstained={r['abstained']} | retrieved={r['retrieved'][:3]}")
    return "\n".join(lines) + "\n"
