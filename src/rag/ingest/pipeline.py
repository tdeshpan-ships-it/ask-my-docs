from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

from rag.config import Components, Settings
from rag.ingest.chunker import chunk_document
from rag.ingest.loaders import load_directory
from rag.ingest.scrub import PIIScrubber
from rag.observability import configure_logging

log = logging.getLogger(__name__)
_scrubber = PIIScrubber()


@dataclass(slots=True)
class IngestStats:
    documents: int
    chunks: int
    total_redactions: int


def ingest_directory(
    corpus_dir: Path,
    components: Components,
    settings: Settings,
    *,
    rebuild: bool = False,
) -> IngestStats:
    store = components.store
    embedder = components.embedder

    if rebuild:
        if hasattr(store, "delete_index"):
            store.delete_index()
        store.ensure_index(embedder.dimension)
    else:
        store.ensure_index(embedder.dimension)

    docs = load_directory(corpus_dir)
    total_chunks = 0
    total_redactions = 0

    for doc in docs:
        scrubbed = _scrubber.scrub(doc.text)
        chunks = chunk_document(
            scrubbed.text,
            source=doc.source,
            title=doc.title,
            page_offsets=doc.page_offsets,
            chunk_size=settings.chunk_size_tokens,
            overlap=settings.chunk_overlap_tokens,
        )
        for chunk in chunks:
            chunk.embedding_model = embedder.model_id

        batch_size = 32
        for i in range(0, len(chunks), batch_size):
            batch = chunks[i : i + batch_size]
            embeddings = embedder.embed([c.text for c in batch])
            store.index(batch, embeddings)

        total_chunks += len(chunks)
        total_redactions += scrubbed.total_redactions
        log.info(
            "ingested document",
            extra={
                "source": doc.source,
                "chunks": len(chunks),
                "redactions": scrubbed.total_redactions,
            },
        )

    return IngestStats(
        documents=len(docs),
        chunks=total_chunks,
        total_redactions=total_redactions,
    )


def main() -> None:
    import argparse

    configure_logging()
    parser = argparse.ArgumentParser(description="Ingest a directory of documents")
    parser.add_argument("corpus_dir", type=Path)
    parser.add_argument("--rebuild", action="store_true")
    args = parser.parse_args()

    from rag.config import Settings, build_components

    settings = Settings()
    components = build_components(settings)
    stats = ingest_directory(args.corpus_dir, components, settings, rebuild=args.rebuild)
    log.info(
        "ingest complete",
        extra={
            "documents": stats.documents,
            "chunks": stats.chunks,
            "total_redactions": stats.total_redactions,
        },
    )
