from __future__ import annotations

import logging
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException, Request, Security
from fastapi.security import APIKeyHeader

from api.schemas import (
    CitationResponse,
    IngestRequest,
    IngestResponse,
    QueryRequest,
    QueryResponse,
)
from rag.ingest.pipeline import ingest_directory
from rag.observability import new_correlation_id

log = logging.getLogger(__name__)
router = APIRouter()

_api_key_header = APIKeyHeader(name="x-api-key", auto_error=False)


def _require_ingest_key(request: Request, key: str | None = Security(_api_key_header)) -> None:
    expected = request.app.state.settings.ingest_api_key
    if not expected:
        raise HTTPException(status_code=503, detail="Ingest endpoint not configured")
    if key != expected:
        raise HTTPException(status_code=403, detail="Invalid API key")


@router.post("/v1/query", response_model=QueryResponse)
async def query(body: QueryRequest, request: Request):
    pipeline = request.app.state.pipeline
    result = pipeline.answer(body.question)
    return QueryResponse(
        answer=result.answer,
        refused=result.refused,
        citations=[
            CitationResponse(
                marker=c.marker,
                chunk_id=c.chunk_id,
                source=c.source,
                title=c.title,
                section=c.section,
                page=c.page,
            )
            for c in result.citations
        ],
        diagnostics=result.diagnostics,
    )


@router.post("/v1/ingest", response_model=IngestResponse, dependencies=[Depends(_require_ingest_key)])
async def ingest(body: IngestRequest, request: Request):
    components = request.app.state.components
    settings = request.app.state.settings
    corpus_dir = Path(body.corpus_dir)
    if not corpus_dir.exists():
        raise HTTPException(status_code=400, detail=f"Corpus directory not found: {corpus_dir}")
    stats = ingest_directory(corpus_dir, components, settings, rebuild=body.rebuild)
    return IngestResponse(
        documents=stats.documents,
        chunks=stats.chunks,
        total_redactions=stats.total_redactions,
    )


@router.get("/healthz")
async def healthz():
    return {"status": "ok"}


@router.get("/readyz")
async def readyz(request: Request):
    store = request.app.state.components.store
    if not store.ping():
        raise HTTPException(status_code=503, detail="Store unreachable")
    return {"status": "ready", "indexed_chunks": store.count()}
