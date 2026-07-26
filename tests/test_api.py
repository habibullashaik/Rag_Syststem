"""
Test suite for the RAG API.

Embeddings, the reranker, and the LLM are mocked so these tests run fast,
offline, and without needing a real Groq key or downloading model weights —
useful for CI/CD.

Note on the fixture design: `get_settings()` is process-wide `lru_cache`'d and
several modules bind `settings = get_settings()` once at import time. Since
lru_cache returns the *same* Settings instance to every caller, the cleanest
way to change config for a single test is to mutate attributes directly on
that shared instance via monkeypatch.setattr (which auto-restores them after
the test) rather than juggling env vars and module reloads.
"""
import io
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient
from langchain_core.documents import Document

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import get_settings  # noqa: E402
from app.core.vectorstore import get_vectorstore  # noqa: E402


@pytest.fixture
def fake_embeddings():
    mock = MagicMock()
    mock.embed_documents.side_effect = lambda texts: [[0.1] * 384 for _ in texts]
    mock.embed_query.return_value = [0.1] * 384
    return mock


@pytest.fixture
def client(monkeypatch, fake_embeddings, tmp_path):
    settings = get_settings()  # the one shared instance every module imported
    monkeypatch.setattr(settings, "GROQ_API_KEY", "test-key-not-real")
    monkeypatch.setattr(settings, "CHROMA_PERSIST_DIR", str(tmp_path / "chroma_test"))
    monkeypatch.setattr(settings, "CHROMA_COLLECTION_NAME", "test_collection")
    monkeypatch.setattr(settings, "API_KEY", "")

    get_vectorstore.cache_clear()  # force a fresh Chroma client bound to tmp_path

    with patch("app.core.vectorstore.get_embedding_model", return_value=fake_embeddings):
        from app.core.embeddings import get_embedding_model
        get_embedding_model.cache_clear()

        import app.main as main_module
        test_client = TestClient(main_module.app)
        yield test_client

    get_vectorstore.cache_clear()


def test_health_check(client):
    response = client.get("/api/v1/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert "vectorstore_documents" in body


def test_root(client):
    response = client.get("/")
    assert response.status_code == 200
    assert "service" in response.json()


def test_ingest_txt_file(client):
    file_content = b"This is a test document about retrieval augmented generation."
    files = {"files": ("test.txt", io.BytesIO(file_content), "text/plain")}
    response = client.post("/api/v1/ingest", files=files)
    assert response.status_code == 200
    body = response.json()
    assert body["documents_processed"] == 1
    assert body["chunks_created"] >= 1


def test_ingest_rejects_unsupported_file_type(client):
    files = {"files": ("test.exe", io.BytesIO(b"binary"), "application/octet-stream")}
    response = client.post("/api/v1/ingest", files=files)
    assert response.status_code == 400


def test_ingest_rejects_empty_file_list(client):
    response = client.post("/api/v1/ingest", files=[])
    assert response.status_code in (400, 422)


def test_query_without_documents_returns_graceful_message(client):
    response = client.post("/api/v1/query", json={"question": "What is RAG?"})
    assert response.status_code == 200
    body = response.json()
    assert "don't have any documents" in body["answer"].lower()
    assert body["sources"] == []


def test_query_validation_rejects_short_question(client):
    response = client.post("/api/v1/query", json={"question": "?"})
    assert response.status_code == 422


@patch("app.core.rag_pipeline.get_llm")
@patch("app.core.rag_pipeline.rerank")
def test_query_with_documents_uses_reranker_and_llm(mock_rerank, mock_get_llm, client):
    # Ingest first
    file_content = b"RAG combines retrieval with generation for grounded answers."
    files = {"files": ("test.txt", io.BytesIO(file_content), "text/plain")}
    client.post("/api/v1/ingest", files=files)

    fake_doc = Document(page_content="RAG combines retrieval with generation.", metadata={"source": "test.txt"})
    mock_rerank.return_value = [(fake_doc, 0.95)]

    mock_llm = MagicMock()
    mock_llm.invoke.return_value = MagicMock(content="RAG stands for Retrieval-Augmented Generation.")
    mock_get_llm.return_value = mock_llm

    response = client.post("/api/v1/query", json={"question": "What is RAG?", "use_reranker": True})
    assert response.status_code == 200
    body = response.json()
    assert "Retrieval-Augmented Generation" in body["answer"]
    assert len(body["sources"]) == 1
    assert body["sources"][0]["score"] == 0.95
    mock_rerank.assert_called_once()
    mock_llm.invoke.assert_called_once()


def test_delete_collection(client):
    response = client.delete("/api/v1/collection")
    assert response.status_code == 200


def test_api_key_auth_enforced_when_configured(client):
    settings = get_settings()
    settings.API_KEY = "secret123"
    try:
        # No key -> rejected
        response = client.post("/api/v1/query", json={"question": "test question"})
        assert response.status_code == 401

        # Wrong key -> rejected
        response = client.post(
            "/api/v1/query",
            json={"question": "test question"},
            headers={"X-API-Key": "wrong"},
        )
        assert response.status_code == 401

        # Correct key -> passes auth (not a 401; may be 200 with the graceful
        # "no documents" message since nothing was ingested in this test)
        response = client.post(
            "/api/v1/query",
            json={"question": "test question"},
            headers={"X-API-Key": "secret123"},
        )
        assert response.status_code != 401
    finally:
        settings.API_KEY = ""
