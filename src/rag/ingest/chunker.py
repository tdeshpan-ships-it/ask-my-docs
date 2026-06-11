from __future__ import annotations

import hashlib
import re
from dataclasses import replace

from rag.interfaces.types import Chunk
from rag.tokenization import count_tokens, token_spans

_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+)$", re.MULTILINE)


def _split_sections(text: str) -> list[tuple[str, str]]:
    """Return (heading_trail, section_text) pairs preserving the heading hierarchy."""
    boundaries = [(m.start(), m.group(1), m.group(2)) for m in _HEADING_RE.finditer(text)]
    if not boundaries:
        return [("", text)]

    sections = []
    trail: list[tuple[int, str]] = []  # (level, title)

    for i, (start, hashes, heading) in enumerate(boundaries):
        end = boundaries[i + 1][0] if i + 1 < len(boundaries) else len(text)
        level = len(hashes)
        trail = [(lvl, t) for lvl, t in trail if lvl < level]
        trail.append((level, heading))
        section_text = text[start:end].strip()
        trail_str = " > ".join(t for _, t in trail)
        sections.append((trail_str, section_text))

    return sections


def chunk_document(
    text: str,
    *,
    source: str,
    title: str,
    page_offsets: list[int] | None = None,
    chunk_size: int = 750,
    overlap: int = 150,
) -> list[Chunk]:
    if overlap >= chunk_size:
        raise ValueError(f"overlap ({overlap}) must be < chunk_size ({chunk_size})")

    chunks: list[Chunk] = []
    for section_trail, section_text in _split_sections(text):
        spans = token_spans(section_text)
        if not spans:
            continue

        start_idx = 0
        while start_idx < len(spans):
            end_idx = min(start_idx + chunk_size, len(spans))
            char_start = spans[start_idx][0]
            char_end = spans[end_idx - 1][1]
            window_text = section_text[char_start:char_end]

            page = None
            if page_offsets:
                abs_start = char_start
                for p, off in enumerate(page_offsets):
                    if abs_start >= off:
                        page = p + 1

            content_hash = hashlib.sha256(window_text.encode()).hexdigest()[:16]
            chunk_id = f"{hashlib.sha256(source.encode()).hexdigest()[:8]}-{content_hash}"

            chunks.append(
                Chunk(
                    chunk_id=chunk_id,
                    text=window_text,
                    source=source,
                    title=title,
                    section=section_trail or None,
                    page=page,
                    content_hash=content_hash,
                )
            )

            if end_idx == len(spans):
                break
            start_idx += chunk_size - overlap

    return chunks
