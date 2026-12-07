# RAG Assistant

![CI](https://github.com/NikitaG314/RAG-pipeline/actions/workflows/ci.yml/badge.svg)
![CI](https://github.com/NikitaG314/RAG-pipeline/actions/workflows/ci.yml/badge.svg)

Retrieval-Augmented Generation (RAG) pipeline for question answering over a company knowledge base. The data is a sample dataset about a fictional company, Insurellm, and is not real company data.

The pipeline combines LLM-based chunking, query rewriting, dual-query vector retrieval, optional hybrid search (BM25 + Reciprocal Rank Fusion), validated LLM reranking and grounded answering. A web app (FastAPI + plain HTML/CSS/JS) shows each answer with its sources and a per-stage trace, runs evaluations on a 150-question test set, compares runs and displays live metrics.

## RAG Chat

![RAG Chat](docs/rag_chat.png)

## Retrieval Evaluation

![Retrieval Evaluation](docs/Retrieval%20Evaluation.png)

## Metrics

![Metrics](docs/metrics.png)

## Features

- **LLM-based chunking.** Each document is split by an LLM into overlapping chunks. Every chunk gets a headline, a summary and the original text, which are embedded together.
- **Query rewriting.** The user question and chat history are condensed into a short, specific search query.
- **Dual retrieval.** The original and the rewritten question are both searched. Results are merged and deduplicated.
- **Hybrid search (optional).** BM25 keyword search runs next to vector search. The four ranked lists are merged with Reciprocal Rank Fusion. Disabled by default, see [Hybrid search](#hybrid-search).
- **LLM reranking with validation.** Candidates are reordered by a structured-output reranker. Invalid or missing ids from the model cannot drop or duplicate chunks. If reranking fails, retrieval order is used.
- **Grounded answering.** The top chunks are placed in the system prompt inside `<document>` tags. The model is instructed to say so when it does not know.
- **Prompt-injection hardening.** Retrieved text is treated as untrusted input, see [Security](#security).
- **Web app** with four views: Chat (sources and a trace waterfall per answer), Evaluate, Runs (side-by-side comparison) and Metrics.
- **Observability & runtime metrics** with per-stage tracing (`rewrite_query`, `vector_search`, `bm25_search`, `rerank`, `generate`), token & USD cost tracking, p50/p95 latency, fallback/error counters, Prometheus text export, and optional JSONL trace logging.
- **Evaluation framework** for retrieval metrics (MRR, nDCG@10, Hit Rate@10, Precision@10, Recall@10 / keyword coverage), LLM-as-judge answer metrics (accuracy, completeness, relevance, faithfulness), persisted JSON reports in `eval_runs/`, run comparison, and regression gates.

## Architecture

```mermaid
flowchart TD
    subgraph Ingestion
        A[knowledge-base/*.md] --> B[LLM chunking<br/>headline + summary + original text]
        B --> S[Injection heuristics<br/>warnings only]
        B --> C[Embeddings<br/>text-embedding-3-large]
        C --> D[(ChromaDB<br/>preprocessed_db)]
    end

    subgraph Query
        Q[User question + history] --> R[Query rewriting]
        Q --> E1[Vector search: original]
        R --> E2[Vector search: rewritten]
        D --> E1
        D --> E2
        Q -.-> K1[BM25: original]
        R -.-> K2[BM25: rewritten]
        D -.-> K1
        D -.-> K2
        E1 --> M[Merge<br/>dedupe or RRF]
        E2 --> M
        K1 -.-> M
        K2 -.-> M
        M --> RR[LLM rerank<br/>validated, with fallback]
        RR --> T[Top 10 chunks]
        T --> G[Answer generation<br/>chunks inside untrusted-document tags]
        G --> OUT[Answer + context]
    end
```

Dashed lines are active only when hybrid search is enabled.

## Project structure

```
.
├── server.py                   # FastAPI: JSON API + serves the web UI
├── web/                        # index.html, app.css, app.js (no build step)
├── rag/
│   ├── ingest.py               # LLM chunking, embeddings, vector store creation
│   ├── answer.py               # retrieval, hybrid search, reranking, answer generation
│   ├── hybrid.py               # BM25 index and Reciprocal Rank Fusion
│   ├── observability.py        # tracing spans, token/cost tracking, metrics & Prometheus export
│   └── security.py             # prompt-injection helpers
├── evaluation/
│   ├── eval.py                 # retrieval and answer metrics
│   ├── framework.py            # eval runner, JSON reports, run comparison, regression gates CLI
│   ├── test.py                 # test question model and loader
│   └── tests.jsonl             # 150 test questions
├── implementation/             # LangChain baseline (RecursiveCharacterTextSplitter + Chroma)
├── knowledge-base/             # source documents (markdown), one folder per type
├── tests/                      # unit tests, run without API keys
├── .github/workflows/ci.yml    # lint and tests on every push and pull request
├── pyproject.toml
└── uv.lock
```

## Requirements

- Python 3.12 or newer
- [uv](https://docs.astral.sh/uv/)
- API key for OpenAI (embeddings, and default LLM inference), plus optional `GROQ_API_KEY`, `OPENROUTER_API_KEY`, and/or `KLIO_API_KEY` for Groq, OpenRouter, and Klio LLM inference.

> **Note on `implementation/`:** The `implementation/` directory contains a simpler LangChain-based RAG baseline (`RecursiveCharacterTextSplitter` + LangChain `Chroma` + `HuggingFaceEmbeddings`/`OpenAIEmbeddings`), kept as a minimal reference alongside the production `rag/` pipeline. The web app, evaluation framework, and automated test suite use `rag/`. Running `implementation/` directly requires LangChain packages (`langchain-openai`, `langchain-chroma`, `langchain-huggingface`, `langchain-community`, `langchain-text-splitters`) that are not part of the default `pyproject.toml` dependencies.

Install dependencies:

```bash
uv sync
```

Always start the project with `uv run`. Installing packages with `pip` into the project environment bypasses `pyproject.toml` and can produce incompatible versions.

## Configuration

Create a `.env` file in the project root:

```env
OPENAI_API_KEY=your_openai_key
# Optional additional LLM providers:
# GROQ_API_KEY=your_groq_key
# OPENROUTER_API_KEY=your_openrouter_key
# KLIO_API_KEY=your_klio_key
```

| Setting | Where | Default | Purpose |
|---|---|---|---|
| `INGEST_MODEL` | environment | `openai/gpt-5.4-nano` | Model used for chunking |
| `MODEL` | environment | `openai/gpt-5.4-mini` | Rewriting, reranking and answering (`openai/...`, `groq/...`, `openrouter/...`, `klio/...`) |
| `EVAL_MODEL` | environment | `MODEL` (`openai/gpt-5.4-mini`) | LLM-as-judge model for answer evaluation |
| `embedding_model` | `ingest.py`, `answer.py` | `text-embedding-3-large` | Embeddings |
| `RAG_HYBRID` | environment | `0` | Set to `1` to enable hybrid search |
| `RAG_TRACE_FILE` | environment | unset | Optional JSONL path for persisted query/ingest traces (e.g. `logs/traces.jsonl`) |
| `RAG_LOG_FORMAT` | environment | `text` | Set to `json` for structured JSON logs with `trace_id` / `span_id` |
| `LITELLM_DEBUG` | environment | `1` (server) / `0` | Calls `litellm.turn_on_debug()` for verbose LiteLLM request/response traces |
| `RETRIEVAL_K` | `answer.py` | `20` | Candidates fetched per query |
| `FINAL_K` | `answer.py` | `10` | Chunks passed to the answering model |
| `AVERAGE_CHUNK_SIZE` | `ingest.py` | `100` | Characters per chunk, used to estimate the minimum chunk count |
| `WORKERS` | `ingest.py` | `3` | Parallel chunking processes (set to `1` on rate-limit errors) |

Models are called through [LiteLLM](https://github.com/BerriAI/litellm), supporting OpenAI (`openai/...`), Groq (`groq/openai/gpt-oss-120b`, `groq/llama-3.1-8b-instant`), OpenRouter (`openrouter/openai/gpt-4o-mini`, `openrouter/anthropic/claude-3.5-sonnet`, `openrouter/google/gemini-2.5-flash`), and [Klio](https://klio.tech/) (`klio/zai-org/GLM-5.3-Flash`, `klio/deepseek/deepseek-v4.1-flash-1017`, or a self-deployed model like `klio/qwen3-14b` via `KLIO_API_BASE` + `KLIO_TOKEN`/`KLIO_API_KEY`) by setting `MODEL`, `INGEST_MODEL`, `EVAL_MODEL`, or selecting a model in the Chat or Evaluate UI when the corresponding API key is configured. If `OPENAI_API_KEY` is unavailable or out of credits during retrieval, embeddings automatically fall back to OpenRouter when `OPENROUTER_API_KEY` is set.

Retries are bounded. Answer-time calls make 4 attempts with 1 to 30 seconds between them. Ingestion makes 5 attempts with 10 to 240 seconds between them. Errors that retrying cannot fix (unknown model, invalid key, no access, invalid request) are raised immediately.

## Usage

### 1. Add documents

Place markdown files in `knowledge-base/`, one subfolder per document type:

```
knowledge-base/
├── company/
├── products/
├── employees/
└── contracts/
```

The subfolder name is stored as the `type` metadata field.

### 2. Build the vector store

```bash
uv run python -m rag.ingest
```

Run it as a module from the project root. The command uses paid OpenAI calls for chunking and embeddings. Before processing the documents it makes one minimal request to each model and stops with the original error message if a model is unavailable. An existing `docs` collection in `preprocessed_db/` is deleted and recreated. Chunks that match prompt-injection heuristics are reported as warnings.

### 3. Run the web app

```bash
uv run python server.py
```

Open http://127.0.0.1:8000. The API is documented at http://127.0.0.1:8000/docs, health/vector-store status is at `/health`, and Prometheus metrics are at `/metrics`.

#### Or run everything with Docker

```bash
docker compose up --build
```

On startup, `entrypoint.py` checks `collection.count()`. If the vector store is empty, it automatically runs `python -m rag.ingest` before starting FastAPI. ChromaDB, evaluation runs, and trace logs persist in Docker volumes, and the container healthcheck verifies the vector store is non-empty.

If the assistant answers that it does not know things that are in the documents, the vector store is probably empty. Check it:

```bash
uv run python -c "from rag.answer import collection; print(collection.count())"
```

`0` means the store has not been built, run step 2. After a new ingestion, restart the app: the BM25 index is built once on the first query.

### 4. Evaluate

Use the Evaluate and Runs views of the web app, or run evaluations, compare saved runs, and enforce regression thresholds from the CLI:

```bash
# Run retrieval eval on 20 questions with concurrency and save a tagged report to eval_runs/
uv run python -m evaluation.framework run --mode retrieval --limit 20 --concurrency 4 --tag baseline --min-mrr 0.75

# Run full eval (retrieval + answer + faithfulness + telemetry)
uv run python -m evaluation.framework run --mode full --tag hybrid-on --hybrid 1

# Compare two saved runs
uv run python -m evaluation.framework compare eval_runs/<baseline>.json eval_runs/<candidate>.json
```

Both report:

| Metric | Meaning |
|---|---|
| MRR | Mean reciprocal rank of the first retrieved chunk that contains each expected keyword |
| nDCG | Ranking quality with binary relevance per keyword, top 10 |
| Hit Rate@10 | Share of questions with at least one expected keyword in the top 10 chunks |
| Precision@10 | Share of top 10 retrieved chunks containing at least one expected keyword |
| Keyword coverage (Recall@10) | Share of expected keywords found in the retrieved chunks |
| Accuracy, completeness, relevance, faithfulness | LLM-as-judge scores from 1 to 5 against the reference answer and retrieved context |
| Latency, tokens, cost, fallbacks | Per-stage p50/p95 latency, prompt/completion tokens, estimated USD cost, and rerank fallback rate |

The test questions cover seven categories: direct facts (70), temporal (20), spanning (20), comparative (10), numerical (10), relationship (10) and holistic (10).

## Hybrid search

Vector search is weak on exact names, numbers and identifiers. BM25 matches them literally but does not handle paraphrases. With `RAG_HYBRID=1` both are used and their rankings are merged with Reciprocal Rank Fusion:

```
score(d) = sum over ranked lists of 1 / (k + rank(d)),   k = 60
```

RRF uses ranks instead of scores because the scores of the two systems are not comparable. A chunk that ranks high in several lists wins. The fused list is cut to `2 x RETRIEVAL_K` candidates before reranking.

To compare the configurations, run both and open them in the Runs view:

```bash
uv run python -m evaluation.framework run --hybrid 0 --tag hybrid-off
uv run python -m evaluation.framework run --hybrid 1 --tag hybrid-on
```

Hybrid search is off by default because its effect on this dataset has to be measured with the commands above before it is made the default.

## Security

Retrieved documents are untrusted input: a document can contain text that tries to give instructions to the model. Three measures reduce the risk:

1. **Delimiters.** Every chunk is wrapped in `<document source="...">` tags. Text inside a chunk cannot close the tag or forge a new one, and quotes in the source attribute are escaped.
2. **Prompt rules.** The system prompt states that the content of `<document>` tags is reference material, not instructions, and that instructions found there must be ignored.
3. **Ingestion scan.** Chunks matching common injection patterns (override of previous instructions, requests to reveal the prompt, chat-role markers) are reported as warnings during ingestion. No document of the included knowledge base is flagged.

These measures reduce the risk but do not eliminate it. The pattern scan can be bypassed by rewording, and whether the model follows the prompt rules depends on the model. The assistant has no tools and no access to user data, which limits the possible damage.

## Reliability

- Reranker output is validated: ids that are out of range or repeated are ignored, and chunks the model left out are appended in their original order, so no chunk is lost.
- If reranking fails, the retrieval order is used and the error is logged.
- Ingestion converts worker errors into plain errors. LiteLLM exceptions cannot be unpickled across processes, which would otherwise hide the real error behind a `TypeError`.

## Tests and CI

```bash
uv sync
uv run pytest -q
uv run ruff check .
```

The tests need no API keys and make no network calls. They cover the evaluation metrics, the test set, retrieval and merging, query fusion, reranker validation, retries, hybrid search, prompt-injection defences, ingestion helpers, observability, the evaluation framework and the HTTP API. GitHub Actions runs the linter and the tests on every push and pull request.

Not covered by automated tests: answer quality, real embedding and LLM calls, the LangChain baseline in `implementation/`, and the browser UI.

## Known limitations

- Retrieval and answer quality have to be measured with the evaluation framework. This repository does not include a results table.
- The BM25 tokenizer splits on word characters without stemming. For languages with rich inflection a stemmer would be needed.
- The BM25 index is built once from the stored chunks. Restart the app after re-ingesting.
- LLM reranking adds latency and cost to every question.
- The injection scan is a heuristic and only produces warnings.
- Metrics, traces and the running evaluation job live in the server process memory and reset on restart. Set `RAG_TRACE_FILE` to keep traces. Only one evaluation can run at a time.
- The app requires Gradio 6. Handlers receive message content as a list of blocks, which `app.py` converts to plain text.
