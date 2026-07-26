---
title: Production RAG System
emoji: 📚
colorFrom: yellow
colorTo: red
sdk: docker
app_port: 7860
pinned: false
---

# Production RAG System

A Retrieval-Augmented Generation API: ChromaDB vector store, local embeddings,
cross-encoder reranking, and Groq-served LLM generation — with a chat UI at `/ui/`.

- **API docs:** `/docs`
- **Chat UI:** `/ui/`
- **Health check:** `/api/v1/health`

Full source, architecture notes, and local setup instructions:
https://github.com/YOUR_USERNAME/production-rag-system

## Configuration

Set `GROQ_API_KEY` under this Space's **Settings → Variables and secrets** as a
**secret** (never commit it). Get a free key at https://console.groq.com/keys
