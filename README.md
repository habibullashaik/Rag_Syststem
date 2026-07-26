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

### What we found in practice

Render's **free** tier is 512MB RAM / 0.1 CPU. This stack loads PyTorch plus two models
(embedding + reranker), and in testing it **hits an out-of-memory kill on Render's free tier**
(`Out of memory (used over 512Mi)` in the deploy logs). Render's paid tiers that actually add
RAM start at **Standard, $25/mo** (the $7/mo Starter tier is still 512MB — it doesn't fix this).

**Hugging Face Spaces' free CPU Basic tier gives 16GB RAM**, which comfortably fits this stack
at no cost. That's the recommended free path for this project. Steps for both are below.

---

### Option A: Hugging Face Spaces (recommended — free, 16GB RAM)

1. Create a free account at **huggingface.co** if you don't have one.
2. Go to **huggingface.co/new-space**.
   - **Space name**: e.g. `production-rag-system`
   - **License**: your choice
   - **Select the Space SDK**: **Docker** → choose the **Blank** Docker template
   - **Space hardware**: **CPU basic · Free**
   - **Visibility**: Public (so it's linkable from your resume)
3. Click **Create Space**. HF creates a new git repo for it (separate from your GitHub repo —
   this is normal; Spaces are their own git remote).
4. Clone it locally and copy in the deployment-specific files:
   ```bash
   git clone https://huggingface.co/spaces/YOUR_HF_USERNAME/production-rag-system
   cd production-rag-system

   # Copy your project files in
   cp -r /path/to/rag-system/app .
   cp -r /path/to/rag-system/frontend .
   cp -r /path/to/rag-system/scripts .
   cp /path/to/rag-system/requirements.txt .

   # Use the HF-specific Dockerfile and README (port 7860, UID 1000, YAML frontmatter)
   cp /path/to/rag-system/deploy/huggingface/Dockerfile .
   cp /path/to/rag-system/deploy/huggingface/README.md .
   ```
   Edit the `README.md` you just copied — replace `YOUR_USERNAME` in the GitHub link with your
   actual GitHub username (or remove the line if you haven't pushed to GitHub separately).
5. Commit and push:
   ```bash
   git add .
   git commit -m "Deploy production RAG system"
   git push
   ```
6. In the Space's web page, go to **Settings → Variables and secrets** → **New secret**:
   - Name: `GROQ_API_KEY`, Value: your actual key
   - (Optional) add `EMBEDDING_MODEL`, `RERANKER_MODEL`, etc. as **Variables** if you want to
     override the defaults in `app/config.py` — otherwise the built-in defaults are used.
7. The Space rebuilds automatically on push. Watch the **Logs** tab (via the "..." menu or the
   Space's build view) — first build takes a few minutes (installing torch + downloading models).
8. Once it says **Running**, your app is live at:
   `https://YOUR_HF_USERNAME-production-rag-system.hf.space`
   - Chat UI: that URL + `/ui/`
   - API docs: that URL + `/docs`

**Known limitation:** like Render's free tier, Spaces' disk resets on rebuild/sleep — re-ingest
a document if you're demoing this after it's been idle a while. This doesn't affect RAM/OOM.

---

### Option B: Render (works, but needs a paid tier to avoid OOM)

If you'd rather stay on Render — e.g. because you want the `render.yaml` Blueprint / IaC story
for your resume — you have two ways to make it actually run:

1. **Upgrade to Standard ($25/mo, 2GB RAM)** in the instance type selector, keeping everything
   else identical to the free-tier steps. This is the simplest fix but costs money.
2. **Shrink the memory footprint** to try to fit in 512MB (not guaranteed, but worth trying
   before paying):
   - Swap `EMBEDDING_MODEL` to a smaller one, e.g. `sentence-transformers/all-MiniLM-L6-v2`
     (~90MB vs bge-small's ~130MB)
   - Consider disabling the reranker by default (`use_reranker: false`) to skip loading the
     cross-encoder model entirely — you lose the reranking feature but keep the rest working
   - Neither is guaranteed to get you under 512MB once PyTorch's own overhead is included

Given the tradeoffs, Hugging Face Spaces is the more reliable free option for this specific
project — Render is a fine choice for lighter FastAPI services that don't load ML models.

---

### Either way

Never commit `.env` to git (`.gitignore` already excludes it) — always set `GROQ_API_KEY`
through the platform's secret/environment variable UI.

---

## 9. What to put on your resume / in your project writeup

This project demonstrates:
- End-to-end RAG architecture (ingestion, chunking, embedding, retrieval, reranking, generation)
- Two-stage retrieval (bi-encoder + cross-encoder) — a real production technique, not just naive top-k
- Systematic evaluation with RAGAS rather than "it looked right when I tried it"
- Clean API design with FastAPI (validation, error handling, auth, health checks)
- Containerized, reproducible deployment (Docker, docker-compose, IaC via Render Blueprint, non-root container user, healthchecks)
- A tested codebase (10 passing unit tests with mocked externalities — shows you think about CI, not just demos)
- Debugging a real production constraint (diagnosed and worked around a memory-limited free-tier
  deployment rather than just accepting the first error) — a good, honest story for an interview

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
