"""
Cross-encoder reranking.

Bi-encoder retrieval (Chroma similarity search) is fast but approximate.
A cross-encoder scores (query, chunk) pairs jointly, which is slower but
far more accurate — so we over-retrieve with the vector store, then rerank
down to the best few chunks before they ever reach the LLM. This measurably
improves answer relevance and is a standard production RAG pattern.
"""
from functools import lru_cache
from typing import List, Tuple

from langchain_core.documents import Document
from sentence_transformers import CrossEncoder
from loguru import logger

from app.config import get_settings

settings = get_settings()


@lru_cache
def get_reranker() -> CrossEncoder:
    return CrossEncoder(settings.RERANKER_MODEL, device=settings.EMBEDDING_DEVICE)


def rerank(query: str, documents: List[Document], top_k: int) -> List[Tuple[Document, float]]:
    """Returns the top_k (document, score) pairs sorted by relevance, highest first."""
    if not documents:
        return []

    model = get_reranker()
    pairs = [[query, doc.page_content] for doc in documents]
    scores = model.predict(pairs)

    scored = list(zip(documents, scores))
    scored.sort(key=lambda x: x[1], reverse=True)

    top = scored[:top_k]
    logger.debug(f"Reranked {len(documents)} chunks -> kept top {len(top)}.")
    return [(doc, float(score)) for doc, score in top]
