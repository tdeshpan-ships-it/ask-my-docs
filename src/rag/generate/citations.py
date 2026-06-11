from __future__ import annotations

import re
from dataclasses import dataclass, field

_MARKER_RE = re.compile(r"\[C(\d+)\]")
_SENTENCE_RE = re.compile(r"[^.!?\n]+[.!?]")


@dataclass(slots=True)
class CitationReport:
    cited_markers: list[str]
    invalid_markers: list[str]
    uncited_sentences: list[str]


def extract_markers(text: str) -> list[str]:
    """Return ordered unique [C#] markers as they appear in text."""
    seen: set[str] = set()
    result = []
    for m in _MARKER_RE.finditer(text):
        key = f"C{m.group(1)}"
        if key not in seen:
            seen.add(key)
            result.append(key)
    return result


def check_citations(text: str, valid_markers: set[str]) -> CitationReport:
    """Check that every cited marker is valid and every sentence has a citation."""
    cited = extract_markers(text)
    invalid = [m for m in cited if m not in valid_markers]

    uncited: list[str] = []
    for sentence in _SENTENCE_RE.findall(text):
        sentence = sentence.strip()
        # A sentence is considered a substantive claim if it's long enough
        # and contains no citation marker.
        if len(sentence.split()) >= 6 and not _MARKER_RE.search(sentence):
            uncited.append(sentence)

    return CitationReport(
        cited_markers=cited,
        invalid_markers=invalid,
        uncited_sentences=uncited,
    )
