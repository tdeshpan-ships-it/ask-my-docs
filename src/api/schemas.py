from __future__ import annotations

from pydantic import BaseModel


class QueryRequest(BaseModel):
    question: str


class CitationResponse(BaseModel):
    marker: str
    chunk_id: str
    source: str
    title: str
    section: str | None = None
    page: int | None = None


class QueryResponse(BaseModel):
    answer: str
    refused: bool
    citations: list[CitationResponse]
    diagnostics: dict


class IngestRequest(BaseModel):
    corpus_dir: str
    rebuild: bool = False


class IngestResponse(BaseModel):
    documents: int
    chunks: int
    total_redactions: int
