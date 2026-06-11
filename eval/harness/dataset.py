from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

EVAL_ROOT = Path(__file__).resolve().parents[1] / "datasets"


@dataclass(slots=True)
class EvalRecord:
    id: str
    question: str
    ideal_answer: str
    source_terms: list[str]
    expect_refusal: bool


@dataclass(slots=True)
class EvalDataset:
    name: str
    corpus_dir: Path
    records: list[EvalRecord]


def load_dataset(name: str) -> EvalDataset:
    base = EVAL_ROOT / name
    qa_path = base / "qa.jsonl"
    corpus_dir = base / "corpus"
    if not qa_path.exists():
        raise FileNotFoundError(
            f"No qa.jsonl for dataset {name!r} at {qa_path}. "
            "For 'real', drop de-identified data into eval/datasets/real/."
        )
    records = []
    for line in qa_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        raw = json.loads(line)
        records.append(
            EvalRecord(
                id=raw["id"],
                question=raw["question"],
                ideal_answer=raw.get("ideal_answer", ""),
                source_terms=raw.get("source_terms", []),
                expect_refusal=bool(raw.get("expect_refusal", False)),
            )
        )
    return EvalDataset(name=name, corpus_dir=corpus_dir, records=records)
