"""
Groq LLM wrapper. Groq is used purely for generation (fast + free-tier friendly),
while embeddings and reranking run locally at no cost.
"""
from functools import lru_cache
from langchain_groq import ChatGroq
from app.config import get_settings

settings = get_settings()


@lru_cache
def get_llm() -> ChatGroq:
    if not settings.GROQ_API_KEY:
        raise RuntimeError(
            "GROQ_API_KEY is not set. Add it to your .env file or environment "
            "variables. Get a free key at https://console.groq.com/keys"
        )
    return ChatGroq(
        api_key=settings.GROQ_API_KEY,
        model=settings.GROQ_MODEL,
        temperature=settings.LLM_TEMPERATURE,
        max_tokens=settings.LLM_MAX_TOKENS,
    )
