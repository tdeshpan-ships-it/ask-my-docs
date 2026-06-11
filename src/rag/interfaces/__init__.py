from __future__ import annotations

from typing import Protocol, runtime_checkable

from rag.interfaces.types import Chunk, Completion, ScoredChunk, Vector


@runtime_checkable
class Embedder(Protocol):
    model_id: str
    dimension: int

    def embed(self, texts: list[str]) -> list[Vector]: ...


@runtime_checkable
class Reranker(Protocol):
    model_id: str

    def rerank(self, query: str, chunks: list[Chunk]) -> list[ScoredChunk]: ...


@runtime_checkable
class LLMClient(Protocol):
    model_id: str

    def generate(
        self,
        messages: list,
        *,
        system: str,
        max_tokens: int,
    ) -> Completion: ...


@runtime_checkable
class VectorStore(Protocol):
    def ensure_index(self, dimension: int) -> None: ...
    def index(self, chunks: list[Chunk], embeddings: list[Vector]) -> int: ...
    def hybrid_search(
        self, query: str, query_vector: Vector, k: int
    ) -> list[ScoredChunk]: ...
    def count(self) -> int: ...
    def ping(self) -> bool: ...
