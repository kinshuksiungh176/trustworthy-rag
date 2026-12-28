# CLAUDE.md

## Project

This is a healthcare-document RAG portfolio project: hybrid retrieval, cited JSON answers, guardrails, and evaluation. The owner must be able to explain every line in interviews, so keep code simple, readable, and free of anything that can't be justified.

## Rules

1. **Explain before changing.** Explain each change before making it: what it does and why. No silent edits.
2. **Tests stay green.** Keep `pytest` passing, and add tests for every new feature.
3. **No invented numbers.** Never make up evaluation numbers (recall, precision, faithfulness, latency, etc.). Results come only from `scripts/run_eval.py`. If it hasn't been run, say so rather than estimating.
4. **Secrets in `.env` only.** API keys live in `.env` and nowhere else (not in code, tests, docs, or commit messages). Never commit `.env`; only `.env.example` with placeholder values is tracked.
5. **Windows + PowerShell.** Use PowerShell syntax for commands (no bash-only idioms in instructions to the user). Python runs from the virtual environment in `.venv`:
   - Activate: `.\.venv\Scripts\Activate.ps1`
   - Run tests: `python -m pytest`
