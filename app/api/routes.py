from typing import List, Optional

from fastapi import APIRouter, Depends, File, Header, HTTPException, UploadFile, status
from loguru import logger

from app.api.schemas import (
    DeleteCollectionResponse,
    HealthResponse,
    IngestResponse,
    QueryRequest,
    QueryResponse,
    SourceChunk,
)
from app.config import get_settings
from app.core.rag_pipeline import run_rag_query
from app.core.vectorstore import collection_count, delete_collection, ingest_documents
from app.utils.document_loader import load_uploaded_files

router = APIRouter()
settings = get_settings()


def verify_api_key(x_api_key: Optional[str] = Header(default=None)) -> None:
    """No-op if API_KEY is unset (useful for local dev); enforced if set."""
    if settings.API_KEY and x_api_key != settings.API_KEY:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid or missing API key")


@router.get("/health", response_model=HealthResponse, tags=["System"])
def health_check():
    return HealthResponse(
        status="ok",
        version=settings.APP_VERSION,
        vectorstore_documents=collection_count(),
        llm_configured=bool(settings.GROQ_API_KEY),
    )


@router.post(
    "/ingest",
    response_model=IngestResponse,
    tags=["Ingestion"],
    dependencies=[Depends(verify_api_key)],
)
async def ingest(files: List[UploadFile] = File(...)):
    if not files:
        raise HTTPException(status_code=400, detail="No files provided.")

    try:
        documents = await load_uploaded_files(files)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    if not documents:
        raise HTTPException(status_code=400, detail="No content could be extracted from the uploaded files.")

    try:
        chunks_created = ingest_documents(documents)
    except Exception as e:
        logger.exception("Ingestion failed")
        raise HTTPException(status_code=500, detail=f"Ingestion failed: {e}")

    return IngestResponse(
        message="Documents ingested successfully.",
        documents_processed=len(files),
        chunks_created=chunks_created,
        collection_name=settings.CHROMA_COLLECTION_NAME,
    )


@router.post(
    "/query",
    response_model=QueryResponse,
    tags=["Query"],
    dependencies=[Depends(verify_api_key)],
)
def query(request: QueryRequest):
    try:
        result = run_rag_query(
            question=request.question,
            top_k=request.top_k,
            use_reranker=request.use_reranker,
        )
    except RuntimeError as e:
        # e.g. missing GROQ_API_KEY
        raise HTTPException(status_code=503, detail=str(e))
    except Exception as e:
        logger.exception("Query failed")
        raise HTTPException(status_code=500, detail=f"Query failed: {e}")

    return QueryResponse(
        question=result["question"],
        answer=result["answer"],
        sources=[SourceChunk(**s) for s in result["sources"]],
        latency_ms=result["latency_ms"],
    )


@router.delete(
    "/collection",
    response_model=DeleteCollectionResponse,
    tags=["Ingestion"],
    dependencies=[Depends(verify_api_key)],
)
def reset_collection():
    try:
        delete_collection()
    except Exception as e:
        logger.exception("Failed to delete collection")
        raise HTTPException(status_code=500, detail=str(e))
    return DeleteCollectionResponse(message="Collection deleted. Ingest new documents to start fresh.")
