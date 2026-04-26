# Multi-Agent Research Assistant

A four-helper research assistant built with FastAPI and LangGraph-style orchestration. The system routes each question through the smallest useful path: stored knowledge, fresh web search, or both. It is designed to be easy to run locally, easy to observe, and easy to evaluate before deployment.

## What this project does

The assistant breaks question answering into four focused helpers:

1. `router`
   - inspects the user question
   - decides whether to use stored knowledge, live web search, or a hybrid path

2. `knowledge_helper`
   - searches indexed local documents
   - returns the most relevant chunks
   - drafts a grounded answer from those chunks

3. `internet_helper`
   - searches the web for fresh or missing information
   - summarizes the strongest results
   - falls back to an offline demo web corpus when live web access is unavailable

4. `final_writer`
   - merges helper drafts into one answer
   - removes duplication
   - preserves citations and resolves inconsistencies

The assistant is exposed through a single API entrypoint, `POST /ask`, and a lightweight browser UI at `/`.

## Why it is useful

This project is a good fit for:

- internal knowledge assistants
- research copilots
- document-grounded Q&A systems
- support tools that need both company docs and current web context
- demo or portfolio systems that show orchestration, observability, evaluation, and deployment in one stack

The main benefit over a single LLM call is control. You can see which helper ran, what evidence was used, how long each step took, and when the system should say, "I don't know."

## System flow

```text
User Question
    |
    v
 Router ---------------------------+
    |                              |
    | knowledge                    | internet
    v                              v
Knowledge Helper            Internet Helper
    |                              |
    +-----------+------------------+
                |
                v
           Final Writer
                |
                v
          API / UI Response
```

## Core features

- FastAPI service with `POST /ask`
- browser UI at `/`
- Swagger docs at `/docs`
- health endpoints for runtime inspection
- document upload and automatic reindexing
- local retrieval with optional Pinecone
- live Tavily search with offline fallback
- JSONL tracing with optional Langfuse mirroring
- deterministic 200-question evaluation harness
- Docker, EC2 systemd, and GitHub Actions support

## Tech stack

- Python 3.11+
- FastAPI
- Uvicorn
- LangGraph (optional but enabled when installed)
- Pinecone (optional managed vector store)
- Tavily (optional live web search)
- Langfuse (optional tracing backend)
- RAGAS (optional evaluation backend)
- Docker
- GitHub Actions

## Project structure

```text
app/
  agents/           router, knowledge, internet, final writer, workflow
  api/              FastAPI routes
  core/             config, models, cache, text utilities
  evaluation/       dataset and evaluator
  observability/    trace recorder
  retrieval/        document store, embeddings, web search
  ui/               browser interface
data/
  knowledge/        local knowledge documents
  web/              offline demo web corpus
deploy/
  EC2.md            EC2 deployment notes
  systemd/          service definition
scripts/
  generate_eval_dataset.py
  run_eval.py
tests/
  API, workflow, retrieval, and evaluation coverage
```

## Local modes

This project supports two practical operating modes.

### 1. Demo mode

Runs without external providers.

- local knowledge files under `data/knowledge`
- static web corpus under `data/web/demo_web_results.json`
- JSONL traces in `logs/traces.jsonl`

This mode is useful for offline testing, demos, and CI.

### 2. Live mode

Runs with external providers when keys are present in `.env`.

- Tavily for live web search
- Pinecone for managed vector retrieval
- Langfuse for hosted traces
- RAGAS for richer answer quality evaluation

The app automatically falls back to local behavior if a live provider is unavailable during startup or testing.

## Setup

### Quick start

From the project root:

```bash
python3 -m venv .venv
.venv/bin/pip install -e .
.venv/bin/python scripts/generate_eval_dataset.py
.venv/bin/uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Open:

- [http://127.0.0.1:8000/](http://127.0.0.1:8000/)
- [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)

### Install production extras

If you want LangGraph, Pinecone, Langfuse, RAGAS, and PDF ingestion:

```bash
.venv/bin/pip install -e '.[prod]'
```

## Configuration

Copy `.env.example` to `.env` and fill in the providers you want.

Key settings:

- `WEB_SEARCH_PROVIDER=static|tavily`
- `TAVILY_API_KEY`
- `PINECONE_API_KEY`
- `PINECONE_INDEX_NAME`
- `PINECONE_NAMESPACE`
- `LANGFUSE_PUBLIC_KEY`
- `LANGFUSE_SECRET_KEY`
- `CACHE_TTL_SECONDS`
- `DEFAULT_TOP_K`
- `ROUTE_KNOWLEDGE_THRESHOLD`
- `ROUTE_HYBRID_THRESHOLD`

Notes:

- the app auto-loads the repo-root `.env`
- if Pinecone is enabled, the app reads the live index dimension and generates matching vectors automatically
- if Tavily is enabled but unavailable during a test run, the app falls back to the demo web corpus

## Using the app

### Browser UI

The root route serves the Research Console. From there you can:

- ask questions
- inspect route, latency, sources, and helper steps
- reindex the knowledge base
- upload knowledge files
- see which providers are active

### API endpoints

#### Ask a question

`POST /ask`

Example request:

```bash
curl -X POST http://127.0.0.1:8000/ask \
  -H "Content-Type: application/json" \
  -d '{
    "query": "How long are repeated queries cached?",
    "top_k": 3,
    "use_cache": true
  }'
```

Example response shape:

```json
{
  "answer": "Repeated queries are cached in memory for 10 minutes to reduce latency.",
  "route": "knowledge",
  "reason": "Stored knowledge cleared the routing confidence threshold.",
  "sources": [],
  "steps": [],
  "trace_id": "trace-id",
  "latency_ms": 123.45,
  "confidence": 0.82,
  "cache_hit": false,
  "workflow_backend": "langgraph"
}
```

#### Health

- `GET /health`
- `GET /health/details`

`/health/details` reports:

- workflow backend
- knowledge store backend
- web search backend
- provider activation
- upload support
- cache TTL
- routing thresholds

#### Reindex

`POST /admin/reindex`

Rebuilds the document index and, when Pinecone is active, upserts the current chunks into the configured namespace.

#### Upload knowledge

`POST /admin/upload`

Supported file types:

- `.md`
- `.txt`
- `.json`
- `.pdf`

Uploaded files are saved into the knowledge uploads directory and automatically reindexed.

## Retrieval behavior

### Local document retrieval

In local mode, the assistant:

- chunks stored documents
- builds hashed embeddings
- blends lexical and semantic similarity
- returns top-k matching chunks

### Pinecone retrieval

In managed mode, the assistant:

- reindexes local files
- upserts embeddings into Pinecone
- queries Pinecone for top-k matches
- reports index name, namespace, chunk count, and vector dimension in health output

## Observability

Every helper step emits a trace containing:

- helper name
- route
- duration
- token estimate
- estimated cost
- input preview
- output preview
- metadata such as hit count or score

Traces are written to:

- `logs/traces.jsonl`

If Langfuse credentials are configured, traces are also mirrored to Langfuse.

## Evaluation

The repository includes a deterministic dataset of 200 questions and an evaluation runner that measures:

- faithfulness
- answer relevance
- latency
- route accuracy

Run:

```bash
python3 scripts/run_eval.py --enforce-thresholds
```

or from the validated virtual environment:

```bash
.venv/bin/python scripts/run_eval.py --enforce-thresholds
```

### Current validated results

Latest local validation:

- faithfulness: `0.9908`
- answer relevance: `0.798`
- average latency: `2.05 ms`
- route accuracy: `0.80`

These values come from the included deterministic evaluator. If `ragas` is installed and configured, the project can attach richer evaluation details as well.

## Tests

Run the test suite:

```bash
python3 -m unittest discover -s tests
```

or:

```bash
.venv/bin/python -m unittest discover -s tests
```

Covered areas include:

- API behavior
- workflow routing
- evaluation report shape
- Pinecone dimension adaptation
- upload handling

## Deployment

### Docker

Build and run:

```bash
docker build -t multi-agent-research-assistant .
docker run -p 8000:8000 multi-agent-research-assistant
```

### EC2

See:

- `deploy/EC2.md`
- `deploy/systemd/research-assistant.service`

The included deployment artifacts support:

- service startup on boot
- restart on failure
- repeatable containerized deployment

### CI

GitHub Actions is configured to run:

- tests
- evaluation regression checks

This helps block low-quality updates before they land.

## Good demo questions

Knowledge:

- `How long are repeated queries cached?`
- `What fields are logged for each helper step?`
- `What is the default top-k retrieval value?`

Internet:

- `What does the latest demo web note say about search latency?`

Hybrid:

- `What do the stored docs say about router path selection and what does the latest note say about search latency?`

## Known constraints

- without live API keys, the system runs in demo mode
- without GitHub auth and a configured remote, publish automation cannot push code
- Langfuse and Tavily calls may be unavailable in offline or sandboxed environments, so the app includes safe fallbacks
- the included local evaluator is deterministic and lightweight by design; it is not a full substitute for human review

## Summary

This repository is meant to show an end-to-end multi-agent research system, not just an API wrapper. It includes orchestration, retrieval, web search, synthesis, observability, evaluation, deployment artifacts, and a simple operator UI in one project.
