from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

from rag.generate.citations import check_citations
from rag.generate.prompt import REFUSAL_TEXT
from rag.interfaces.types import Chunk, Completion


class Disposition(StrEnum):
    OK = "ok"
    REFUSAL = "refusal"
    REJECTED = "rejected"


@dataclass(slots=True)
class ValidationResult:
    disposition: Disposition
    reasons: list[str]


def validate_answer(
    completion: Completion,
    chunks_by_marker: dict[str, Chunk],
    *,
    allow_uncited_sentences: int = 0,
) -> ValidationResult:
    if completion.refusal or completion.text.strip() == REFUSAL_TEXT.strip():
        return ValidationResult(Disposition.REFUSAL, ["model declined or no supporting context"])

    valid_markers = set(chunks_by_marker.keys())
    report = check_citations(completion.text, valid_markers)

    reasons = []
    if report.invalid_markers:
        reasons.append(f"invalid citations: {report.invalid_markers}")
    if len(report.uncited_sentences) > allow_uncited_sentences:
        reasons.append(f"uncited sentences: {report.uncited_sentences}")

    if reasons:
        return ValidationResult(Disposition.REJECTED, reasons)
    return ValidationResult(Disposition.OK, [])
