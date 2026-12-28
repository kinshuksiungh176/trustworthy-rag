# Trustworthy RAG: cited answers, guardrails and evaluation

A retrieval-augmented generation (RAG) system that answers questions from a document collection
**with citations**, **refuses when the sources don't support an answer**, and is **measured with a
reproducible evaluation suite**. The default corpus is public CDC health guidance, but any folder of
`.html`, `.md`, `.txt` or `.pdf` files works.

## Why this project
Most RAG demos stop at "it answers." This one focuses on what production teams care about:
- **Hybrid retrieval:** dense vectors + BM25 keyword search, fused with Reciprocal Rank Fusion.
- **Grounded, structured output:** the model must return JSON with passage citations, validated with Pydantic and retried on failure.
- **Guardrails:** abstain when retrieval similarity is low, reject answers with invalid citations, redact PII (SSNs, emails, phone numbers) before anything reaches the model or logs.
- **Evaluation:** hit rate@k, recall@k, MRR, citation precision, LLM-as-judge faithfulness, correct vs. false abstention, latency p50/p95, token usage.
- **Observability:** every query is traced to `data/traces.jsonl` (sources, latency, tokens, retries, abstention reason).
- **Provider-agnostic:** Anthropic Claude or Azure OpenAI for generation; TF-IDF (offline), sentence-transformers, or Azure OpenAI for embeddings.
- **Engineering:** FastAPI service, Dockerfile, offline unit tests, GitHub Actions CI.

## Architecture
```
documents -> ingest (clean, chunk with overlap) -> embed -> hybrid index (vectors + BM25)
question -> PII redaction -> hybrid search (RRF) -> retrieval guardrail -> LLM (JSON + citations)
         -> schema validation + citation check (retry on failure) -> answer + sources -> trace log
```

## Quick start
Commands are for Windows PowerShell, run from the project root.
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env                             # then open .env and set ANTHROPIC_API_KEY (or the Azure settings)

python scripts/fetch_docs.py data/urls.txt             # download the public pages into data/raw
python -m scripts.build_index                           # chunk, embed, build the hybrid index
python -m scripts.ask "What are common asthma triggers?"
uvicorn api:app --reload                                # then POST http://localhost:8000/ask
python -m pytest -q                                     # offline tests, no API key needed
```
`.env` is loaded automatically at startup (via `python-dotenv`), so there is no step to export keys by hand.
A variable already set in your shell wins over `.env`, e.g. `$env:RAG_TOP_K = "8"` for the current session.
Never commit `.env`; it is listed in `.gitignore`.

If PowerShell refuses to run `Activate.ps1` ("running scripts is disabled"), allow local scripts for your user once:
`Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`.

No API key yet? Set `RAG_LLM=offline` in `.env` to run the whole pipeline with a deterministic stand-in model.

## Evaluation
1. Read your documents and write **30 to 50 questions** in `data/eval/golden.jsonl`
   (see `golden_template.jsonl`). Include about 5 questions the documents **cannot** answer.
2. Run `python -m scripts.run_eval data/eval/golden.jsonl --judge`.
3. Reports are saved to `reports/` as JSON and Markdown, including the questions that need attention.

### Experiments to run (and record in your results table)
| Experiment | How |
|---|---|
| Embeddings: TF-IDF vs sentence-transformers vs Azure | `$env:RAG_EMBEDDER = "sentence"; python -m scripts.build_index` then re-run eval |
| Retrieval depth | `$env:RAG_TOP_K = "3"` vs `"5"` vs `"8"` |
| Abstention threshold | `$env:RAG_MIN_SCORE = "0.10"` vs `"0.15"` vs `"0.25"` (trade-off: false vs correct abstention) |
| Chunk size | `$env:RAG_CHUNK_SIZE = "500"` vs `"800"` vs `"1200"` (rebuild the index with `python -m scripts.build_index`) |
| Generator: Claude vs Azure OpenAI | `$env:RAG_LLM = "azure"` |

`$env:NAME = "value"` lasts for the current PowerShell session and beats `.env`. Reset one with
`Remove-Item Env:RAG_TOP_K` (or open a new terminal) before the next experiment so settings don't carry over.

## Results
_Fill this in with your own runs. Never publish numbers you did not measure._

| Configuration | Hit@k | Recall@k | MRR | Citation precision | Faithfulness | Correct abstention | p95 latency |
|---|---|---|---|---|---|---|---|
| tfidf + claude, k=5 | | | | | | | |
| sentence + claude, k=5 | | | | | | | |

## Limitations and next steps
- The golden set is small and written by one person; results are directional.
- LLM-as-judge can be biased; spot-check its verdicts by hand.
- Next: a re-ranker (cross-encoder), query rewriting, a knowledge-graph layer for linked entities, and a LangGraph agent with tool use.

## Disclaimer
Educational project. Answers summarize public sources and are **not medical advice**.
