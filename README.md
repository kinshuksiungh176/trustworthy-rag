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

### Writing the golden questions
**How the golden set was made:** it was AI-drafted (by Claude) from the pages in `data/raw`, with a verbatim
`evidence` quote from the source page for every answerable question, and then human-reviewed before use. The draft
was reviewed and promoted to `data/eval/golden.jsonl`. Because an AI wrote the questions and an AI answers them,
review them with the sources open and rewrite any that are too easy or too close to the page wording.

Reviewed by Kinshuk Singh: 10 of 40 questions spot-checked against the live CDC pages (all correct), 3 edited or replaced after review; every evidence quote is verified automatically by verify_evidence.

Run `python -m scripts.verify_evidence data/eval/golden.jsonl` after any edit. It checks
that every evidence quote appears in its source file and in the indexed text, that each question's type matches its
sources, and that no question copies six or more consecutive words from a page. Paraphrase instead of copying page
sentences, or retrieval will look better than it is. Use four types, one JSON object per line:

| Type | `relevant_sources` | `answerable` | What it tests |
|---|---|---|---|
| (a) Answerable from one document | that one file | `true` | Basic retrieval (hit rate, MRR) and citation precision |
| (b) Needs two documents | both files | `true` | Whether retrieval finds every needed source (recall@k below 1 means one was missed) |
| (c) Partly answerable | the file(s) covering the part that *is* answered | `true` | Whether the answer sticks to the documents and admits the gap instead of inventing the rest |
| (d) Unanswerable: on-topic or off-topic | `[]` | `false` | Abstention. On-topic ones (e.g. a medication dose when the pages never give one) are only stopped by the model's own "I don't know"; off-topic ones are stopped by the similarity threshold |

Notes:
- For (c), write `reference_answer` for the covered part only. The harness has no "partial" flag: it scores these as
  answerable, so an abstention on one counts as a false abstention. Judge them by reading the answers, not only the rate.
- Keep (d) to a real minority, about 5 of 30 to 50, and include both on-topic and off-topic kinds.
- Check each question against the page itself: the answer, or the lack of one, must be visible in the source file.
- Run `python -m scripts.run_eval data/eval/golden.jsonl --judge` only once the file has your questions in it.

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
| tfidf + claude, k=5 | 1.0 | 1.0 | 0.938 | 0.982 | 0.964 | 1.0 | 2395 ms |
| sentence + claude, k=5 | | | | | | | |

First row: `python -m scripts.run_eval data/eval/golden.jsonl --judge` on the 40-question golden set, with `RAG_MIN_SCORE=0.15`
(report: `reports/eval_tfidf_anthropic_k5.md`). Read it together with the other numbers from that run: the **false
abstention rate was 0.2** (7 of 35 answerable questions refused) and p50 latency was 1402 ms. Retrieval metrics cover
the 35 answerable questions; the faithfulness judge is the same Claude model and scored the 28 answers that were not
abstentions. This is a single run: Anthropic calls use the API's default temperature, so a re-run can differ slightly.

## Limitations and next steps
- The golden set is small and written by one person; results are directional.
- LLM-as-judge can be biased; spot-check its verdicts by hand.
- Next: a re-ranker (cross-encoder), query rewriting, a knowledge-graph layer for linked entities, and a LangGraph agent with tool use.

## Disclaimer
Educational project. Answers summarize public sources and are **not medical advice**.
