"""In-memory VectorStore double. Implements the same interface as OpenSearchStore
so every component that works with the real store works here with no code changes.
Used in tests, the eval harness, and the offline default.
"""
from __future__ import annotations

import math
import re
from collections import Counter

from rag.interfaces.types import Chunk, ScoredChunk, Vector
from rag.retrieve.fusion import reciprocal_rank_fusion

_WORD_RE = re.compile(r"[a-z0-9]+")


class InMemoryStore:
    def __init__(self) -> None:
        self._chunks: dict[str, Chunk] = {}
        self._embeddings: dict[str, Vector] = {}

    def ensure_index(self, dimension: int) -> None:
        pass

    def delete_index(self) -> None:
        self._chunks.clear()
        self._embeddings.clear()

    def index(self, chunks: list[Chunk], embeddings: list[Vector]) -> int:
        for chunk, embedding in zip(chunks, embeddings):
            self._chunks[chunk.chunk_id] = chunk
            self._embeddings[chunk.chunk_id] = embedding
        return len(chunks)

    def _bm25_lite(self, query: str, k: int) -> list[ScoredChunk]:
        q_terms = _WORD_RE.findall(query.lower())
        if not q_terms:
            return []
        doc_freqs: Counter[str] = Counter()
        for chunk in self._chunks.values():
            terms = set(_WORD_RE.findall(chunk.text.lower()))
            for t in q_terms:
                if t in terms:
                    doc_freqs[t] += 1
        n = len(self._chunks)
        scores = []
        for chunk in self._chunks.values():
            tf = Counter(_WORD_RE.findall(chunk.text.lower()))
            score = 0.0
            for term in q_terms:
                if tf[term]:
                    idf = math.log((n - doc_freqs[term] + 0.5) / (doc_freqs[term] + 0.5) + 1)
                    score += idf * (tf[term] * 2.2) / (tf[term] + 1.2)
            if score > 0:
                scores.append(ScoredChunk(chunk, score))
        scores.sort(key=lambda s: s.score, reverse=True)
        return scores[:k]

    def _knn(self, query_vector: Vector, k: int) -> list[ScoredChunk]:
        def cosine(a: Vector, b: Vector) -> float:
            dot = sum(x * y for x, y in zip(a, b))
            na = math.sqrt(sum(x * x for x in a)) or 1.0
            nb = math.sqrt(sum(x * x for x in b)) or 1.0
            return dot / (na * nb)

        scores = [
            ScoredChunk(self._chunks[cid], cosine(query_vector, emb))
            for cid, emb in self._embeddings.items()
        ]
        scores.sort(key=lambda s: s.score, reverse=True)
        return scores[:k]

    def hybrid_search(self, query: str, query_vector: Vector, k: int = 20) -> list[ScoredChunk]:
        bm25 = self._bm25_lite(query, k)
        knn = self._knn(query_vector, k)
        return reciprocal_rank_fusion([bm25, knn])

    def count(self) -> int:
        return len(self._chunks)

    def ping(self) -> bool:
        return True
