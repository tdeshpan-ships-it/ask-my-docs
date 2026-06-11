from __future__ import annotations

from rag.interfaces.types import ScoredChunk


def reciprocal_rank_fusion(
    rankings: list[list[ScoredChunk]], *, k: int = 60
) -> list[ScoredChunk]:
    """Combine multiple ranked lists using Reciprocal Rank Fusion.

    RRF(d) = sum(1 / (k + rank(d))) over each list.
    k=60 is the standard default from the original paper.
    """
    scores: dict[str, float] = {}
    chunks: dict[str, ScoredChunk] = {}

    for ranking in rankings:
        for rank, scored in enumerate(ranking, start=1):
            cid = scored.chunk.chunk_id
            scores[cid] = scores.get(cid, 0.0) + 1.0 / (k + rank)
            chunks[cid] = scored

    return sorted(
        [ScoredChunk(chunks[cid].chunk, scores[cid]) for cid in scores],
        key=lambda s: s.score,
        reverse=True,
    )
