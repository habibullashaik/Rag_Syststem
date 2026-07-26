# Production RAG System

A production-style Retrieval-Augmented Generation API built to demonstrate real GenAI engineering skills:
FastAPI, LangChain, ChromaDB, cross-encoder reranking, Groq-served LLM inference, RAGAS evaluation, and Docker deployment.

**Why this stack:**
- **Groq** for generation — free tier, extremely fast inference, no cost.
- **Local embeddings** (`BAAI/bge-small-en-v1.5`) and **local reranker** (`cross-encoder/ms-marco-MiniLM-L-6-v2`) — run on CPU, cost nothing, don't touch your Groq quota.
- **ChromaDB** — persistent, embedded vector store, no external service to manage.
- **Retrieve → Rerank → Generate** — over-retrieves 15 candidates via vector similarity, then a cross-encoder reranks down to the best 4 before they reach the LLM. This is a standard production pattern that measurably improves answer relevance over naive top-k retrieval.

---

## 1. Project structure

```
rag-system/
├── app/
│   ├── main.py                  # FastAPI app, middleware, CORS
│   ├── config.py                # Settings (env-driven, pydantic-settings)
│   ├── api/
│   │   ├── routes.py            # /ingest, /query, /health, /collection
│   │   └── schemas.py           # Request/response models
│   ├── core/
│   │   ├── embeddings.py        # Local HF embedding model
│   │   ├── llm.py                # Groq LLM wrapper
│   │   ├── vectorstore.py       # ChromaDB ingestion + retrieval
│   │   ├── reranker.py          # Cross-encoder reranking
│   │   └── rag_pipeline.py      # Orchestrates retrieve -> rerank -> generate
│   ├── evaluation/
│   │   └── ragas_eval.py        # RAGAS metrics (faithfulness, relevancy, etc.)
│   └── utils/
│       └── document_loader.py   # txt/md/pdf ingestion
├── scripts/run_eval.py          # CLI: run RAGAS eval, save CSV/JSON results
├── data/sample_docs/            # Sample doc to test ingestion immediately
├── tests/test_api.py            # 10 tests, all mocked (no network/API needed)
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
└── .env.example
```

---

## 2. Local setup (no Docker)

```bash
cd rag-system
python3 -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

pip install -r requirements.txt

cp .env.example .env
# Edit .env and paste your Groq key:
#   GROQ_API_KEY=gsk_your_actual_key_here
# Get a free key at https://console.groq.com/keys

uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

Open **http://localhost:8000/docs** for interactive Swagger UI, or **http://localhost:8000/ui/**
for the chat interface.

**First run note:** the first request downloads the embedding model (~130MB) and reranker
model (~80MB) from HuggingFace and caches them locally. This needs internet access once;
after that they're cached and load offline.

### Quick smoke test

```bash
# 1. Health check
curl http://localhost:8000/api/v1/health

# 2. Ingest the sample doc
curl -X POST http://localhost:8000/api/v1/ingest \
  -F "files=@data/sample_docs/rag_intro.txt"

# 3. Ask a question
curl -X POST http://localhost:8000/api/v1/query \
  -H "Content-Type: application/json" \
  -d '{"question": "Why is reranking used in RAG systems?"}'
```

You should get back a grounded answer plus the source chunks it was built from.

---

## 3. The chat UI

A static frontend lives in `frontend/` and is served by FastAPI itself at **`/ui/`** —
no separate build step, no Node toolchain, no extra server. It's plain HTML/CSS/JS.

What it does:
- Drag-and-drop or click-to-upload document ingestion, with a live list of what's indexed
- A chat thread with your questions and grounded answers
- **Source chips under every answer** — click one to see the exact chunk it came from and its
  rerank score. This is the actual point of the UI: most chatbot demos hide retrieval; this one
  makes it inspectable, which is the thing worth showing off about a RAG project.
- Toggles for reranking on/off and how many source chunks to retrieve, so you can visibly compare
  answer quality with and without reranking — good for a live demo.

If you ever want to run the frontend against a *different* backend host (e.g. frontend open
locally, API deployed elsewhere), edit `API_BASE` at the top of `frontend/app.js`.

The visual design intentionally echoes a warm, editorial chat-product aesthetic (cream
background, terracotta accent, serif display type) — it is an original design, not a copy of
any specific product's UI or logo.

---

## 4. Run with Docker

```bash
cp .env.example .env     # add your GROQ_API_KEY first
docker compose up --build
```

The API is on `http://localhost:8000`. Chroma data persists in `./chroma_db` on your host,
so it survives container restarts and rebuilds.

To stop: `docker compose down`. To wipe vector data: also delete `./chroma_db`.

---

## 5. Running tests

```bash
pip install pytest pytest-asyncio httpx
pytest tests/ -v
```

All 10 tests use mocked embeddings/LLM/reranker, so they run in ~15 seconds with **no network
access and no Groq key required** — this is what you'd wire into CI (GitHub Actions, etc.).

---

## 6. RAGAS evaluation

Once you've ingested some documents and have `GROQ_API_KEY` set:

```bash
python scripts/run_eval.py
```

This runs a small hand-written eval set through the full pipeline and scores it on:
- **Faithfulness** — is the answer actually supported by the retrieved context (no hallucination)?
- **Answer relevancy** — does the answer address the question asked?
- **Context precision** — are the retrieved chunks relevant?
- **Context recall** — did retrieval find what was needed to answer correctly?

Results are saved to `eval_results/ragas_summary.json` and `ragas_detailed_results.csv`.
Edit `EVAL_SET` in `app/evaluation/ragas_eval.py` to test against your own documents and
expected answers — for a real project, grow this to 30+ examples.

---

## 7. API reference

| Method | Path | Description |
|---|---|---|
| GET | `/api/v1/health` | Service + vector store status |
| GET | `/ui/` | Chat interface |
| POST | `/api/v1/ingest` | Upload one or more `.txt`/`.md`/`.pdf` files |
| POST | `/api/v1/query` | Ask a question — body: `{"question": "...", "top_k": 4, "use_reranker": true}` |
| DELETE | `/api/v1/collection` | Wipe the vector store and start fresh |

Full interactive docs at `/docs` (Swagger) or `/redoc`.

**Optional auth:** set `API_KEY` in `.env` to require an `X-API-Key` header on `/ingest`,
`/query`, and `/collection`. Leave it blank to disable auth for local/demo use.

---

## 8. Deploying this as a portfolio project

A few free/cheap options that work well with this repo as-is:

- **Render** or **Railway** — connect your GitHub repo, they build from the `Dockerfile`
  automatically. Add `GROQ_API_KEY` as an environment variable in their dashboard. Free tiers
  exist on both; note free-tier containers usually sleep after inactivity.
- **Fly.io** — `fly launch` picks up the Dockerfile; has a free allowance.
- **Hugging Face Spaces (Docker SDK)** — free, and puts your project right next to your
  portfolio if you're already using HF.

Whichever you pick: set `GROQ_API_KEY` as a secret/environment variable in that platform's
dashboard — never commit `.env` to git (`.gitignore` already excludes it).

For the vector store on a free-tier host with ephemeral disk, re-run `/ingest` after each
cold start, or mount a persistent volume if the platform offers one (Render and Fly.io both do).

---

## 9. What to put on your resume / in your project writeup

This project demonstrates:
- End-to-end RAG architecture (ingestion, chunking, embedding, retrieval, reranking, generation)
- Two-stage retrieval (bi-encoder + cross-encoder) — a real production technique, not just naive top-k
- Systematic evaluation with RAGAS rather than "it looked right when I tried it"
- Clean API design with FastAPI (validation, error handling, auth, health checks)
- Containerized, reproducible deployment (Docker, docker-compose, non-root container user, healthchecks)
- A tested codebase (10 passing unit tests with mocked externalities — shows you think about CI, not just demos)

---

## 10. Troubleshooting

**"GROQ_API_KEY is not set"** — you queried before adding a key to `.env`, or the container
doesn't have it. Check `docker compose config` shows the var, or `echo $GROQ_API_KEY` locally.

**First request is slow** — that's the embedding/reranker models downloading and loading into
memory. Subsequent requests are fast. In Docker, this happens on container start of the first
request, not on `docker compose up` itself (models load lazily).

**`chromadb` errors about telemetry / posthog** — harmless; ChromaDB's anonymous telemetry
call fails in restricted network environments. It doesn't affect functionality.

**Out of memory in Docker** — the embedding + reranker models need roughly 1–1.5GB RAM combined.
If deploying to a very small free-tier instance, consider `EMBEDDING_DEVICE=cpu` (already default)
and give the container at least 2GB if possible.
