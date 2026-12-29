# Trustworthy RAG: cited answers, guardrails and evaluation

## Summary
A question-answering system over public CDC health pages. It retrieves with dense vectors plus BM25, answers in JSON
with citations to the passages it used, and **refuses instead of guessing** when the sources don't support an answer.
Guardrails cover low retrieval similarity, invalid citations, malformed output and PII, and every change is measured
with a reproducible evaluation script.

**Headline result** (40-question evaluation set: 35 answerable, 5 not; LLM judge is the same Claude model):
moving from the baseline (tf-idf embeddings, similarity cutoff 0.15) to sentence embeddings with a 0.30 cutoff cut
**false refusals from 20% to 0%**, with **100% correct refusals** and **97% faithfulness**. The cutoff was tuned on
the same 40 questions, so treat these numbers as optimistic; each is a single run (details in [Results](#results)).

**Run it** (Windows PowerShell, details in [Quick start](#quick-start)):
```powershell
python -m venv .venv; .\.venv\Scripts\Activate.ps1; pip install -r requirements.txt
Copy-Item .env.example .env            # add your ANTHROPIC_API_KEY, or set RAG_LLM=offline
python scripts/fetch_docs.py data/urls.txt; python -m scripts.build_index
python -m scripts.ask "What are the two major types of stroke?"
python -m pytest -q                    # offline tests, no API key needed
```

Educational project, licensed under the MIT License. Answers summarize public sources and are not medical advice.

## Overview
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
uvicorn api:app --reload                                # web UI at http://localhost:8000, API at POST /ask
python -m pytest -q                                     # offline tests, no API key needed
```
`.env` is loaded automatically at startup (via `python-dotenv`), so there is no step to export keys by hand.
A variable already set in your shell wins over `.env`, e.g. `$env:RAG_TOP_K = "8"` for the current session.
Never commit `.env`; it is listed in `.gitignore`.

If PowerShell refuses to run `Activate.ps1` ("running scripts is disabled"), allow local scripts for your user once:
`Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`.

No API key yet? Set `RAG_LLM=offline` in `.env` to run the whole pipeline with a deterministic stand-in model.

## Web UI
Start the server (`uvicorn api:app --reload`) and open <http://localhost:8000>. The page is plain HTML, CSS and
vanilla JavaScript in `static/`, served by FastAPI, and it calls the same `POST /ask` endpoint as any other client.

*Screenshot description (no image captured yet):* a single centred column. A title and one-line description sit at
the top, a chat log fills the middle, and a labelled question box with an **Ask** button sits below it.
Your question appears as a blue-tinted bubble on the right. An answer appears as a white card headed **Answer**,
followed by a **Sources** list such as `[1] asthma.txt`, and a line with the confidence and latency. When the system
abstains, the card changes to an amber box with a thick border and a **? I don't know** heading, a sentence saying it
won't guess, and the abstain reason. Errors (for example the index is not built) show in a red box headed **! Error**.

Accessibility: semantic landmarks, a visible label and focus ring, a skip link, a live region so screen readers
announce new messages, and abstain/error states that use an icon and text as well as colour.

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
| (d) Unanswerable: on-topic or off-topic | `[]` | `false` | Abstention. Either guardrail can stop them. In the baseline run (min score 0.15) the similarity threshold stopped most of the on-topic ones (e.g. a medication dose, because words like "hydroxychloroquine" are absent from the pages) and all the off-topic ones; only d02 was stopped by the model's own "I don't know" |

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

**Selection rule (fixed before running the sweep):** Best configuration = lowest false abstention rate, subject to correct abstention = 1.0 and faithfulness >= 0.95.

| Configuration | Hit@k | Recall@k | MRR | Citation precision | Faithfulness | Correct abstention | False abstention | p95 latency |
|---|---|---|---|---|---|---|---|---|
| tfidf + claude, k=5, min 0.00 | 1.0 | 1.0 | 0.938 | 0.985 | 0.971 | 1.0 | 0.029 | 6085 ms |
| tfidf + claude, k=5, min 0.05 | 1.0 | 1.0 | 0.938 | 0.985 | 0.971 | 1.0 | 0.029 | 3117 ms |
| tfidf + claude, k=5, min 0.10 | 1.0 | 1.0 | 0.938 | 0.985 | 0.970 | 1.0 | 0.057 | 2645 ms |
| tfidf + claude, k=5, min 0.15 (baseline) | 1.0 | 1.0 | 0.938 | 0.982 | 0.964 | 1.0 | 0.200 | 2395 ms |
| **sentence + claude, k=5, min 0.30 (selected)** | 1.0 | 0.986 | 0.977 | 1.0 | 0.971 | 1.0 | **0.000** | 2879 ms |
| sentence + claude, k=5, min 0.52 | 1.0 | 0.986 | 0.977 | 1.0 | 0.968 | 1.0 | 0.114 | 3553 ms |

Every row is `python -m scripts.run_eval data/eval/golden.jsonl --judge` on the 40-question golden set, with the settings
in the first column (PowerShell: `$env:RAG_MIN_SCORE = "0.05"`; for the sentence rows also `$env:RAG_EMBEDDER = "sentence"`
and `$env:RAG_INDEX_DIR = "data/index/sentence"` after building that index). Reports are `reports/eval_<embedder>_<llm>_k<top_k>_min<score>.md`;
the baseline predates that naming and is `reports/eval_tfidf_anthropic_k5.md`. Retrieval metrics cover the 35 answerable
questions; the faithfulness judge is the same Claude model and scores the answers that were not abstentions. Each row is
a single run, and Anthropic calls use the API's default temperature, so a re-run can differ slightly.

**Result of the selection rule:** all six rows meet both constraints (correct abstention 1.0, faithfulness 0.964 to 0.971),
so the lowest false abstention wins: **sentence + claude, k=5, min 0.30** (0.000). Its margin over tfidf at min 0.05 or 0.00
(0.029, one question) is within what a re-run could change.

**Trade-off.** The similarity threshold refuses questions before the model sees them. On the tfidf scale answerable
questions score only 0.08 to 0.30, so min 0.15 refused 7 of 35 of them (false abstention 0.2), and lowering it to 0.10, 0.05
and 0.00 cut that to 0.057, 0.029 and 0.029 (the one left at 0.00 and 0.05, a24, was refused by the model itself). Correct
abstention stayed 1.0 in every row, even at min 0.00 where the threshold is off, because the model refused all 5 unanswerable
questions on its own; on this set the threshold mostly saved model calls, not safety, and 5 unanswerable questions are too
few to trust that more widely. With sentence embeddings the off-topic questions score 0.12 to 0.14 and the answerable ones
0.46 to 0.75, so min 0.30 stops the off-topic ones without refusing any answerable one. The on-topic unanswerable questions
score 0.51 to 0.57, inside the answerable range, so no threshold can separate them: min 0.52 refused 4 answerable questions
(0.114) to stop just one of them (d02). Caveats: min 0.30 was chosen from this same 40-question set (the gap is defined by two
off-topic questions), so its 0.000 is optimistic; and p95 latency is noisy (the min 0.00 figure comes from two API calls of about 8.6 s).

## Limitations and next steps
- The golden set is small and written by one person; results are directional.
- LLM-as-judge can be biased; spot-check its verdicts by hand.
- Next: a re-ranker (cross-encoder), query rewriting, a knowledge-graph layer for linked entities, and a LangGraph agent with tool use.

## Disclaimer
Educational project. Answers summarize public sources and are **not medical advice**.
