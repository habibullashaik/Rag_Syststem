"""
Chroma vector store wrapper: ingestion, persistence, and retrieval.
"""
import os
from functools import lru_cache
from typing import List

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from loguru import logger

from app.config import get_settings
from app.core.embeddings import get_embedding_model

settings = get_settings()


@lru_cache
def get_vectorstore() -> Chroma:
    os.makedirs(settings.CHROMA_PERSIST_DIR, exist_ok=True)
    return Chroma(
        collection_name=settings.CHROMA_COLLECTION_NAME,
        embedding_function=get_embedding_model(),
        persist_directory=settings.CHROMA_PERSIST_DIR,
    )


def get_text_splitter() -> RecursiveCharacterTextSplitter:
    return RecursiveCharacterTextSplitter(
        chunk_size=settings.CHUNK_SIZE,
        chunk_overlap=settings.CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )


def ingest_documents(documents: List[Document]) -> int:
    """Splits documents into chunks and adds them to the persistent Chroma store."""
    splitter = get_text_splitter()
    chunks = splitter.split_documents(documents)

    if not chunks:
        logger.warning("No chunks produced from provided documents.")
        return 0

    vectorstore = get_vectorstore()
    vectorstore.add_documents(chunks)
    logger.info(f"Ingested {len(chunks)} chunks from {len(documents)} document(s).")
    return len(chunks)


def similarity_search(query: str, k: int) -> List[Document]:
    vectorstore = get_vectorstore()
    return vectorstore.similarity_search(query, k=k)


def collection_count() -> int:
    try:
        vectorstore = get_vectorstore()
        return vectorstore._collection.count()
    except Exception as e:  # pragma: no cover - defensive
        logger.error(f"Could not read collection count: {e}")
        return 0


def delete_collection() -> None:
    vectorstore = get_vectorstore()
    vectorstore.delete_collection()
    get_vectorstore.cache_clear()
