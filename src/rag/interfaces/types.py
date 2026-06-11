from __future__ import annotations

from dataclasses import dataclass, field

Vector = list[float]


@dataclass(slots=True)
class Chunk:
    chunk_id: str
    text: str
    source: str
    title: str
    section: str | None = None
    page: int | None = None
    version: str | None = None
    effective_date: str | None = None
    content_hash: str | None = None
    embedding_model: str | None = None


@dataclass(slots=True)
class ScoredChunk:
    chunk: Chunk
    score: float


@dataclass(slots=True)
class ChatMessage:
    role: str
    content: str


@dataclass(slots=True)
class Completion:
    text: str
    model: str
    input_tokens: int
    output_tokens: int
    refusal: bool = False
