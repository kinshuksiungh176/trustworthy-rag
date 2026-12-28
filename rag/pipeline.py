"""The RAG pipeline: retrieve, guard, generate a cited JSON answer, validate, retry, and trace."""
from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass, field, asdict

from pydantic import BaseModel, Field, ValidationError

from .config import Config

SYSTEM_PROMPT = """You answer questions using ONLY the numbered context passages provided.
Rules:
1. Every factual claim must be supported by the passages. Cite passage numbers in "citations".
2. If the passages do not contain the answer, reply exactly with answer "I don't know." and an empty citations list.
3. Do not give personal medical advice; summarize what the sources say.
4. Respond with a single JSON object and nothing else, in this format:
{"answer": "<concise answer>", "citations": [<passage numbers>], "confidence": "high" | "medium" | "low"}"""

# US phone numbers. A number must have separators, parentheses or an explicit +1, so a plain
# digit run such as an order or tracking ID (1234567890) is NOT mistaken for a phone number.
_PHONE = re.compile(
    r"""
    (?<!\w)                                # not in the middle of a word or number
    (?:
        \+1\d{10}                          # +16175550100: explicit country code, no separators
      |
        (?:\+?1[\s.-])?                    # optional country code, must be followed by a separator
        (?:\(\d{3}\)[\s.-]?|\d{3}[\s.-])   # area code: (617) or 617-
        \d{3}[\s.-]\d{4}                   # exchange + line: 555-0100
    )
    (?!\d)                                 # not followed by more digits
    """,
    re.VERBOSE,
)

_PII = [
    (re.compile(r"\b\d{3}-\d{2}-\d{4}\b"), "[SSN]"),
    (re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.]+\b"), "[EMAIL]"),
    (_PHONE, "[PHONE]"),
]


class AnswerSchema(BaseModel):
    answer: str
    citations: list[int] = Field(default_factory=list)
    confidence: str = "medium"


@dataclass
class RAGResult:
    question: str
    answer: str
    citations: list[dict] = field(default_factory=list)   # [{"n": 1, "source": ..., "chunk_id": ...}]
    confidence: str = "low"
    abstained: bool = False
    abstain_reason: str = ""
    retrieved_sources: list[str] = field(default_factory=list)
    latency_ms: int = 0
    usage: dict = field(default_factory=dict)
    retries: int = 0


def redact_pii(text: str) -> str:
    """Input guardrail: mask obvious personal identifiers before they reach the model or logs."""
    for pattern, token in _PII:
        text = pattern.sub(token, text)
    return text


def _extract_json(text: str) -> dict:
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        raise ValueError("No JSON object in model output")
    return json.loads(match.group(0))


class RAGPipeline:
    def __init__(self, index, llm, config: Config | None = None):
        self.index = index
        self.llm = llm
        self.cfg = config or Config()

    def _build_prompt(self, question: str, hits: list[dict]) -> str:
        blocks = [f"[{i}] (source: {h['chunk'].source})\n{h['chunk'].text}" for i, h in enumerate(hits, 1)]
        return "Context passages:\n\n" + "\n\n".join(blocks) + f"\n\nQuestion: {question}"

    def ask(self, question: str) -> RAGResult:
        start = time.perf_counter()
        question = redact_pii(question.strip())
        result = RAGResult(question=question, answer="I don't know.")

        hits = self.index.search(question, top_k=self.cfg.top_k)
        result.retrieved_sources = [h["chunk"].source for h in hits]

        # Retrieval guardrail: refuse instead of guessing when nothing relevant was found.
        best = max((h["similarity"] for h in hits), default=0.0)
        if not hits or best < self.cfg.min_retrieval_score:
            result.abstained = True
            result.abstain_reason = f"low retrieval similarity ({best:.2f})"
            return self._finish(result, start)

        prompt = self._build_prompt(question, hits)
        last_error = ""
        for attempt in range(self.cfg.max_retries + 1):
            result.retries = attempt                     # attempt 0 is the original call; later ones are retries
            user =prompt if not last_error else prompt + f"\n\nYour last reply was invalid ({last_error}). Return only valid JSON."
            raw, usage = self.llm.generate(SYSTEM_PROMPT, user)
            for k, v in (usage or {}).items():
                result.usage[k] = result.usage.get(k, 0) + v
            try:
                parsed = AnswerSchema(**_extract_json(raw))
            except (ValueError, ValidationError, json.JSONDecodeError) as exc:
                last_error = type(exc).__name__
                continue
            # Output guardrail: every citation must point to a passage we actually retrieved.
            valid = [n for n in parsed.citations if 1 <= n <= len(hits)]
            # Models sometimes write a typographic apostrophe (don’t), so normalise it before comparing.
            is_idk = parsed.answer.strip().lower().replace("\u2019", "'").startswith("i don't know")
            if not valid and not is_idk:
                last_error = "answer had no valid citations"
                continue
            result.answer = parsed.answer.strip()
            result.confidence = parsed.confidence
            result.abstained = is_idk
            if is_idk:
                result.abstain_reason = "model said the context does not contain the answer"
            result.citations = [
                {"n": n, "source": hits[n - 1]["chunk"].source, "chunk_id": hits[n - 1]["chunk"].chunk_id}
                for n in valid
            ]
            return self._finish(result, start)

        result.abstained = True
        result.abstain_reason = f"no valid answer after retries ({last_error})"
        return self._finish(result, start)

    def _finish(self, result: RAGResult, start: float) -> RAGResult:
        result.latency_ms = int((time.perf_counter() - start) * 1000)
        if self.cfg.trace_file:                                  # observability: one JSON line per query
            os.makedirs(os.path.dirname(self.cfg.trace_file) or ".", exist_ok=True)
            with open(self.cfg.trace_file, "a", encoding="utf-8") as f:
                f.write(json.dumps({"ts": time.time(), **asdict(result)}) + "\n")
        return result
