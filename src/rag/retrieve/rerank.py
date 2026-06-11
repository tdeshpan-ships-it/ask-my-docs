from __future__ import annotations

import math
import re
from collections import Counter

from rag.interfaces.types import Chunk, ScoredChunk

_WORD_RE = re.compile(r"[a-z0-9]+")


class LexicalOverlapReranker:
    """IDF-weighted query coverage + bigram bonus. Zero dependencies."""

    model_id = "lexical-overlap-v1"

    def rerank(self, query: str, chunks: list[Chunk]) -> list[ScoredChunk]:
        q_tokens = _WORD_RE.findall(query.lower())
        q_bigrams = {f"{a}_{b}" for a, b in zip(q_tokens, q_tokens[1:])}
        n = len(chunks)
        doc_freq: Counter[str] = Counter()
        token_lists = []
        for chunk in chunks:
            tokens = _WORD_RE.findall(chunk.text.lower())
            token_lists.append(tokens)
            for t in set(tokens):
                doc_freq[t] += 1

        scored = []
        for chunk, tokens in zip(chunks, token_lists):
            token_set = set(tokens)
            bigrams = {f"{a}_{b}" for a, b in zip(tokens, tokens[1:])}
            score = 0.0
            for qt in q_tokens:
                if qt in token_set:
                    idf = math.log((n + 1) / (doc_freq[qt] + 1)) + 1
                    score += idf
            score += len(q_bigrams & bigrams) * 0.5
            scored.append(ScoredChunk(chunk, score))

        scored.sort(key=lambda s: s.score, reverse=True)
        return scored


class CrossEncoderReranker:
    """sentence-transformers cross-encoder. Requires the local-models extra."""

    def __init__(self, model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2") -> None:
        try:
            from sentence_transformers import CrossEncoder
        except ImportError as exc:  # pragma: no cover
            raise RuntimeError(
                "CrossEncoderReranker needs: pip install 'ask-my-docs[local-models]'"
            ) from exc
        self._model = CrossEncoder(model)
        self.model_id = model

    def rerank(self, query: str, chunks: list[Chunk]) -> list[ScoredChunk]:
        pairs = [(query, chunk.text) for chunk in chunks]
        scores = self._model.predict(pairs)
        ranked = sorted(zip(scores, chunks), key=lambda x: x[0], reverse=True)
        return [ScoredChunk(chunk, float(score)) for score, chunk in ranked]
