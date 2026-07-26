from typing import List, Optional
from pydantic import BaseModel, Field


class IngestResponse(BaseModel):
    message: str
    documents_processed: int
    chunks_created: int
    collection_name: str


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=3, description="The user's question")
    top_k: Optional[int] = Field(None, ge=1, le=20, description="Override number of chunks retrieved")
    use_reranker: bool = Field(True, description="Whether to apply cross-encoder reranking")


class SourceChunk(BaseModel):
    content: str
    source: str
    score: Optional[float] = None
    metadata: dict = {}


class QueryResponse(BaseModel):
    question: str
    answer: str
    sources: List[SourceChunk]
    latency_ms: float


class HealthResponse(BaseModel):
    status: str
    version: str
    vectorstore_documents: int
    llm_configured: bool


class DeleteCollectionResponse(BaseModel):
    message: str
