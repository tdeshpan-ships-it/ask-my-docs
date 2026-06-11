from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from pydantic_settings import BaseSettings, SettingsConfigDict

if TYPE_CHECKING:
    from rag.interfaces import Embedder, LLMClient, Reranker, VectorStore


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="RAG_", env_file=".env", extra="ignore")

    # Providers
    vectorstore_provider: str = "opensearch"
    embedder_provider: str = "hashing"
    reranker_provider: str = "lexical"
    llm_provider: str = "stub"

    # OpenSearch
    opensearch_url: str = "http://localhost:9200"
    opensearch_username: str = ""
    opensearch_password: str = ""
    index_name: str = "ask-my-docs"

    # Embedder
    embedder_base_url: str = ""
    embedder_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    embedder_dimension: int = 384
    embedder_api_key: str = ""

    # Reranker
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"

    # LLM
    llm_model: str = "claude-haiku-4-5-20251001"
    llm_base_url: str = ""
    llm_api_key: str = ""
    llm_max_tokens: int = 1024

    # Chunking
    chunk_size_tokens: int = 750
    chunk_overlap_tokens: int = 150

    # Retrieval
    retrieval_k: int = 20
    rerank_top_n: int = 30
    context_chunks: int = 6
    context_token_budget: int = 3000
    relevance_floor: float = 0.5

    # API
    ingest_api_key: str = ""


@dataclass
class Components:
    embedder: "Embedder"
    reranker: "Reranker"
    llm: "LLMClient"
    store: "VectorStore"


def build_components(settings: Settings) -> Components:
    # Embedder
    if settings.embedder_provider == "hashing":
        from rag.ingest.embedding import HashingEmbedder
        embedder = HashingEmbedder(dimension=settings.embedder_dimension)
    elif settings.embedder_provider == "openai_compatible":
        from rag.ingest.embedding import OpenAICompatibleEmbedder
        embedder = OpenAICompatibleEmbedder(
            base_url=settings.embedder_base_url,
            model=settings.embedder_model,
            dimension=settings.embedder_dimension,
            api_key=settings.embedder_api_key,
        )
    elif settings.embedder_provider == "sentence_transformers":
        from rag.ingest.embedding import SentenceTransformerEmbedder
        embedder = SentenceTransformerEmbedder(model=settings.embedder_model)
    else:
        raise ValueError(f"Unknown embedder_provider: {settings.embedder_provider}")

    # Reranker
    if settings.reranker_provider == "lexical":
        from rag.retrieve.rerank import LexicalOverlapReranker
        reranker = LexicalOverlapReranker()
    elif settings.reranker_provider == "cross_encoder":
        from rag.retrieve.rerank import CrossEncoderReranker
        reranker = CrossEncoderReranker(model=settings.reranker_model)
    else:
        raise ValueError(f"Unknown reranker_provider: {settings.reranker_provider}")

    # LLM
    if settings.llm_provider == "stub":
        from rag.generate.llm import ExtractiveStubLLMClient
        llm = ExtractiveStubLLMClient()
    elif settings.llm_provider == "anthropic":
        from rag.generate.llm import AnthropicLLMClient
        llm = AnthropicLLMClient(
            model=settings.llm_model,
            api_key=settings.llm_api_key,
            base_url=settings.llm_base_url,
        )
    elif settings.llm_provider == "openai_compatible":
        from rag.generate.llm import OpenAICompatibleLLMClient
        llm = OpenAICompatibleLLMClient(
            base_url=settings.llm_base_url,
            model=settings.llm_model,
            api_key=settings.llm_api_key,
        )
    else:
        raise ValueError(f"Unknown llm_provider: {settings.llm_provider}")

    # VectorStore
    if settings.vectorstore_provider == "memory":
        from rag.retrieve.memory_store import InMemoryStore
        store = InMemoryStore()
    elif settings.vectorstore_provider == "opensearch":
        from rag.retrieve.opensearch_store import OpenSearchStore
        store = OpenSearchStore(
            url=settings.opensearch_url,
            index_name=settings.index_name,
            username=settings.opensearch_username,
            password=settings.opensearch_password,
        )
    else:
        raise ValueError(f"Unknown vectorstore_provider: {settings.vectorstore_provider}")

    return Components(embedder=embedder, reranker=reranker, llm=llm, store=store)
