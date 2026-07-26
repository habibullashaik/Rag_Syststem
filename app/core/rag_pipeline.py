"""
End-to-end RAG pipeline: retrieve -> (optional) rerank -> generate.
"""
import time
from typing import List, Optional

from langchain_core.documents import Document
from langchain_core.messages import HumanMessage, SystemMessage
from loguru import logger

from app.config import get_settings
from app.core.llm import get_llm
from app.core.reranker import rerank
from app.core.vectorstore import similarity_search

settings = get_settings()

SYSTEM_PROMPT = (
    "You are a precise, helpful assistant that answers questions using ONLY the "
    "provided context. If the answer is not contained in the context, say clearly "
    "that you don't have enough information — do not make anything up. "
    "Keep answers concise and cite which part of the context you used when relevant."
)


def _build_context(chunks: List[Document]) -> str:
    parts = []
    for i, doc in enumerate(chunks, start=1):
        source = doc.metadata.get("source", "unknown")
        parts.append(f"[Source {i}: {source}]\n{doc.page_content}")
    return "\n\n---\n\n".join(parts)


def run_rag_query(
    question: str,
    top_k: Optional[int] = None,
    use_reranker: bool = True,
) -> dict:
    """
    Runs the full pipeline and returns answer + source chunks + timing.
    Kept as a plain function (not a class) so it's trivial to unit test
    and to reuse from the RAGAS evaluation script.
    """
    start = time.perf_counter()

    retrieval_k = settings.RETRIEVAL_TOP_K if use_reranker else (top_k or settings.RERANK_TOP_K)
    candidates = similarity_search(question, k=retrieval_k)

    if not candidates:
        latency_ms = (time.perf_counter() - start) * 1000
        return {
            "question": question,
            "answer": "I don't have any documents to answer this question. Please ingest some documents first.",
            "sources": [],
            "latency_ms": latency_ms,
        }

    final_k = top_k or settings.RERANK_TOP_K

    if use_reranker:
        reranked = rerank(question, candidates, top_k=final_k)
        top_chunks = [doc for doc, _ in reranked]
        scores = [score for _, score in reranked]
    else:
        top_chunks = candidates[:final_k]
        scores = [None] * len(top_chunks)

    context = _build_context(top_chunks)

    llm = get_llm()
    messages = [
        SystemMessage(content=SYSTEM_PROMPT),
        HumanMessage(content=f"Context:\n{context}\n\nQuestion: {question}\n\nAnswer:"),
    ]
    response = llm.invoke(messages)
    answer = response.content

    latency_ms = (time.perf_counter() - start) * 1000
    logger.info(f"RAG query answered in {latency_ms:.1f}ms ({len(top_chunks)} chunks used)")

    sources = [
        {
            "content": doc.page_content,
            "source": doc.metadata.get("source", "unknown"),
            "score": scores[i],
            "metadata": doc.metadata,
        }
        for i, doc in enumerate(top_chunks)
    ]

    return {
        "question": question,
        "answer": answer,
        "sources": sources,
        "latency_ms": latency_ms,
    }
