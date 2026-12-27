"""LLM providers behind one tiny interface: generate(system, user) -> (text, usage)."""
from __future__ import annotations

import json
import os


class AnthropicLLM:
    def __init__(self, model: str):
        import anthropic
        self.client = anthropic.Anthropic()          # reads ANTHROPIC_API_KEY
        self.model = model

    def generate(self, system: str, user: str) -> tuple[str, dict]:
        msg = self.client.messages.create(
            model=self.model, max_tokens=800, system=system,
            messages=[{"role": "user", "content": user}],
        )
        text = "".join(b.text for b in msg.content if getattr(b, "type", "") == "text")
        return text, {"input_tokens": msg.usage.input_tokens, "output_tokens": msg.usage.output_tokens}


class AzureOpenAILLM:
    """Needs AZURE_OPENAI_ENDPOINT, AZURE_OPENAI_API_KEY, AZURE_OPENAI_CHAT_DEPLOYMENT."""

    def __init__(self):
        from openai import AzureOpenAI
        self.client = AzureOpenAI(
            azure_endpoint=os.environ["AZURE_OPENAI_ENDPOINT"],
            api_key=os.environ["AZURE_OPENAI_API_KEY"],
            api_version=os.getenv("AZURE_OPENAI_API_VERSION", "2024-06-01"),
        )
        self.deployment = os.environ["AZURE_OPENAI_CHAT_DEPLOYMENT"]

    def generate(self, system: str, user: str) -> tuple[str, dict]:
        resp = self.client.chat.completions.create(
            model=self.deployment, temperature=0, max_tokens=800,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
        )
        u = resp.usage
        return resp.choices[0].message.content, {"input_tokens": u.prompt_tokens, "output_tokens": u.completion_tokens}


class OfflineLLM:
    """Deterministic stand-in for tests and CI: answers with the first retrieved passage."""

    def generate(self, system: str, user: str) -> tuple[str, dict]:
        start = user.find("[1]")
        if start == -1:
            return json.dumps({"answer": "I don't know.", "citations": [], "confidence": "low"}), {}
        passage = user[start + 3:].split("\n[2]")[0].strip()
        snippet = " ".join(passage.split()[:40])
        return json.dumps({"answer": snippet, "citations": [1], "confidence": "medium"}), {}


def get_llm(name: str, anthropic_model: str = "claude-sonnet-4-6"):
    if name == "anthropic":
        return AnthropicLLM(anthropic_model)
    if name == "azure":
        return AzureOpenAILLM()
    if name == "offline":
        return OfflineLLM()
    raise ValueError(f"Unknown LLM provider: {name}")
