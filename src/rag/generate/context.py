from __future__ import annotations

from dataclasses import dataclass, field

from rag.interfaces.types import Chunk, ScoredChunk
from rag.tokenization import count_tokens


def clean_section(chunk: Chunk) -> str | None:
    """Strip the document title prefix from the section trail so citation
    metadata reads as just the subsection, not 'Title > Title > Subsection'."""
    section = chunk.section or ""
    if not section or section == chunk.title:
        return None
    if section.startswith(f"{chunk.title} > "):
        section = section[len(chunk.title) + 3 :]
    return section or None


def _render_block(marker: str, chunk: Chunk) -> str:
    section = clean_section(chunk)
    location = chunk.title + (f" > {section}" if section else "")
    if chunk.page:
        location += f" (p. {chunk.page})"
    return f"[{marker}] {location}\n{chunk.text}"


@dataclass(slots=True)
class AssembledContext:
    text: str
    chunks_by_marker: dict[str, Chunk]
    tokens: int
    dropped_chunks: int = 0


def assemble_context(
    reranked: list[ScoredChunk],
    *,
    token_budget: int = 3000,
) -> AssembledContext:
    blocks: list[tuple[str, Chunk]] = []
    tokens_used = 0
    dropped = 0

    for i, scored in enumerate(reranked):
        marker = f"C{i + 1}"
        block = _render_block(marker, scored.chunk)
        block_tokens = count_tokens(block)
        if tokens_used + block_tokens > token_budget:
            dropped += 1
            continue
        blocks.append((marker, scored.chunk))
        tokens_used += block_tokens

    chunks_by_marker = {marker: chunk for marker, chunk in blocks}
    text = "\n\n".join(_render_block(m, c) for m, c in blocks)
    return AssembledContext(
        text=text,
        chunks_by_marker=chunks_by_marker,
        tokens=tokens_used,
        dropped_chunks=dropped,
    )
