from __future__ import annotations

import re
from dataclasses import dataclass, field


@dataclass(slots=True)
class ScrubResult:
    text: str
    redactions: dict[str, int] = field(default_factory=dict)

    @property
    def total_redactions(self) -> int:
        return sum(self.redactions.values())


_PATTERNS: list[tuple[str, re.Pattern[str], str]] = [
    ("ssn", re.compile(r"\b\d{3}-\d{2}-\d{4}\b"), "[REDACTED:SSN]"),
    ("mrn", re.compile(r"\bMRN[:\s#]*\d{4,10}\b", re.IGNORECASE), "[REDACTED:MRN]"),
    ("phone", re.compile(r"\b(?:\+1[\s.-]?)?\(?\d{3}\)?[\s.-]\d{3}[\s.-]\d{4}\b"), "[REDACTED:PHONE]"),
    ("email", re.compile(r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b"), "[REDACTED:EMAIL]"),
    (
        "dob",
        re.compile(
            r"\b(?:DOB|Date of Birth)[:\s]+\d{1,2}[/\-]\d{1,2}[/\-]\d{2,4}\b",
            re.IGNORECASE,
        ),
        "[REDACTED:DOB]",
    ),
]


class PIIScrubber:
    def scrub(self, text: str) -> ScrubResult:
        counts: dict[str, int] = {}
        for label, pattern, replacement in _PATTERNS:
            matches = pattern.findall(text)
            if matches:
                counts[label] = len(matches)
                text = pattern.sub(replacement, text)
        return ScrubResult(text=text, redactions=counts)
