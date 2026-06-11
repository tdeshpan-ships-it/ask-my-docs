from __future__ import annotations

import logging
from typing import Any

from opensearchpy import OpenSearch
from opensearchpy.helpers import bulk

from rag.interfaces.types import Chunk, ScoredChunk, Vector
from rag.retrieve.fusion import reciprocal_rank_fusion

log = logging.getLogger(__name__)


class OpenSearchStore:
    def __init__(
        self,
        url: str = "http://localhost:9200",
        index_name: str = "ask-my-docs",
        *,
        username: str = "",
        password: str = "",
    ) -> None:
        kwargs: dict[str, Any] = {"hosts": [url]}
        if username:
            kwargs["http_auth"] = (username, password)
        self._client = OpenSearch(**kwargs)
        self._index = index_name

    def _knn_mapping(self, dimension: int) -> dict:
        return {
            "settings": {
                "index": {
                    "knn": True,
                    "knn.algo_param.ef_search": 100,
                }
            },
            "mappings": {
                "properties": {
                    "chunk_id": {"type": "keyword"},
                    "text": {"type": "text", "analyzer": "english"},
                    "source": {"type": "keyword"},
                    "title": {"type": "keyword"},
                    "section": {"type": "keyword"},
                    "page": {"type": "integer"},
                    "embedding_model": {"type": "keyword"},
                    "embedding": {
                        "type": "knn_vector",
                        "dimension": dimension,
                        "method": {
                            "name": "hnsw",
                            "space_type": "cosinesimil",
                            "engine": "nmslib",
                        },
                    },
                }
            },
        }

    def ensure_index(self, dimension: int) -> None:
        if not self._client.indices.exists(index=self._index):
            self._client.indices.create(index=self._index, body=self._knn_mapping(dimension))
            log.info("created index", extra={"index": self._index, "dimension": dimension})

    def delete_index(self) -> None:
        if self._client.indices.exists(index=self._index):
            self._client.indices.delete(index=self._index)
            log.info("deleted index", extra={"index": self._index})

    def index(self, chunks: list[Chunk], embeddings: list[Vector]) -> int:
        actions = []
        for chunk, embedding in zip(chunks, embeddings):
            actions.append(
                {
                    "_index": self._index,
                    "_id": chunk.chunk_id,
                    "_source": {
                        "chunk_id": chunk.chunk_id,
                        "text": chunk.text,
                        "source": chunk.source,
                        "title": chunk.title,
                        "section": chunk.section,
                        "page": chunk.page,
                        "embedding_model": chunk.embedding_model,
                        "embedding": embedding,
                    },
                }
            )
        success, _ = bulk(self._client, actions, refresh=True)
        return success

    def hybrid_search(self, query: str, query_vector: Vector, k: int = 20) -> list[ScoredChunk]:
        bm25_query = {
            "query": {"match": {"text": {"query": query, "analyzer": "english"}}},
            "size": k,
        }
        knn_query = {
            "query": {
                "knn": {
                    "embedding": {
                        "vector": query_vector,
                        "k": k,
                    }
                }
            },
            "size": k,
        }
        resp = self._client.msearch(
            body=[
                {"index": self._index},
                bm25_query,
                {"index": self._index},
                knn_query,
            ]
        )

        def parse(hits: list) -> list[ScoredChunk]:
            result = []
            for hit in hits:
                src = hit["_source"]
                chunk = Chunk(
                    chunk_id=src["chunk_id"],
                    text=src["text"],
                    source=src["source"],
                    title=src["title"],
                    section=src.get("section"),
                    page=src.get("page"),
                    embedding_model=src.get("embedding_model"),
                )
                result.append(ScoredChunk(chunk, hit["_score"] or 0.0))
            return result

        bm25_results = parse(resp["responses"][0]["hits"]["hits"])
        knn_results = parse(resp["responses"][1]["hits"]["hits"])
        return reciprocal_rank_fusion([bm25_results, knn_results])

    def count(self) -> int:
        try:
            return self._client.count(index=self._index)["count"]
        except Exception:
            return 0

    def ping(self) -> bool:
        try:
            return self._client.ping()
        except Exception:
            return False
