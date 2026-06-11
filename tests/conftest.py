import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

import pytest

from rag.config import Settings, build_components
from rag.graph import RAGPipeline
from rag.ingest.pipeline import ingest_directory

SAMPLE_CORPUS = ROOT / "eval" / "datasets" / "sample" / "corpus"


@pytest.fixture
def settings() -> Settings:
    return Settings(
        vectorstore_provider="memory",
        embedder_provider="hashing",
        reranker_provider="lexical",
        llm_provider="stub",
    )


@pytest.fixture
def pipeline(settings) -> RAGPipeline:
    components = build_components(settings)
    ingest_directory(SAMPLE_CORPUS, components, settings, rebuild=True)
    return RAGPipeline(components, settings)
