from __future__ import annotations

import hashlib
import math

from rag.interfaces.types import Vector


class HashingEmbedder:
    """Feature-hashing embedder. Zero dependencies, fully deterministic.
    Suitable for offline testing, CI, and interview demos.
    """

    model_id = "hashing-v1-384d"

    def __init__(self, dimension: int = 384) -> None:
        self.dimension = dimension

    def _hash_token(self, token: str) -> int:
        return int(hashlib.sha1(token.encode()).hexdigest(), 16) % self.dimension

    def embed(self, texts: list[str]) -> list[Vector]:
        results = []
        for text in texts:
            vec = [0.0] * self.dimension
            tokens = text.lower().split()
            # Unigrams
            for token in tokens:
                vec[self._hash_token(token)] += 1.0
            # Bigrams
            for a, b in zip(tokens, tokens[1:]):
                vec[self._hash_token(f"{a}_{b}")] += 0.5
            norm = math.sqrt(sum(x * x for x in vec)) or 1.0
            results.append([x / norm for x in vec])
        return results


class OpenAICompatibleEmbedder:
    """Calls any /v1/embeddings endpoint (in-environment vLLM, gateway, etc.)."""

    def __init__(
        self,
        base_url: str,
        model: str,
        dimension: int = 384,
        api_key: str = "",
    ) -> None:
        import httpx

        self.model_id = model
        self.dimension = dimension
        self._client = httpx.Client(
            base_url=base_url,
            headers={"Authorization": f"Bearer {api_key}"} if api_key else {},
            timeout=30,
        )

    def embed(self, texts: list[str]) -> list[Vector]:
        resp = self._client.post("/embeddings", json={"model": self.model_id, "input": texts})
        resp.raise_for_status()
        data = resp.json()["data"]
        return [item["embedding"] for item in sorted(data, key=lambda x: x["index"])]


class SentenceTransformerEmbedder:
    """Local sentence-transformers model. Requires the local-models extra."""

    def __init__(self, model: str = "sentence-transformers/all-MiniLM-L6-v2") -> None:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:  # pragma: no cover
            raise RuntimeError(
                "SentenceTransformerEmbedder needs: pip install 'ask-my-docs[local-models]'"
            ) from exc
        self._model = SentenceTransformer(model)
        self.model_id = model
        self.dimension = self._model.get_sentence_embedding_dimension()

    def embed(self, texts: list[str]) -> list[Vector]:
        return self._model.encode(texts, normalize_embeddings=True).tolist()
