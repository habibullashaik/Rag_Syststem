"""
Embedding model wrapper.

Uses a local HuggingFace sentence-transformers model so embedding costs
nothing and doesn't depend on any paid API (Groq is only used for the LLM).
"""
from functools import lru_cache
from langchain_huggingface import HuggingFaceEmbeddings
from app.config import get_settings

settings = get_settings()


@lru_cache
def get_embedding_model() -> HuggingFaceEmbeddings:
    """
    Cached so the model is loaded into memory exactly once per process,
    not once per request.
    """
    return HuggingFaceEmbeddings(
        model_name=settings.EMBEDDING_MODEL,
        model_kwargs={"device": settings.EMBEDDING_DEVICE},
        encode_kwargs={"normalize_embeddings": True},
    )
