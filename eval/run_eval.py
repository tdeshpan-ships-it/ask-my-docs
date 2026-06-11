from __future__ import annotations

import argparse
import statistics
import sys
from dataclasses import asdict
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eval.harness.dataset import load_dataset  # noqa: E402
from eval.metrics import RecordScores, score_record  # noqa: E402
from rag.config import Settings, build_components  # noqa: E402
from rag.graph import RAGPipeline  # noqa: E402
from rag.ingest.pipeline import ingest_directory  # noqa: E402
from rag.observability import configure_logging  # noqa: E402

METRIC_NAMES = list(RecordScores.__annotations__)
THRESHOLDS_PATH = Path(__file__).resolve().parent / "thresholds.yaml"


def _build_pipeline(settings: Settings):
    components = build_components(settings)
    return RAGPipeline(components, settings), components


def run(dataset_name: str, *, use_judge: bool) -> int:
    configure_logging()
    dataset = load_dataset(dataset_name)

    settings = Settings(vectorstore_provider="memory")
    pipeline, components = _build_pipeline(settings)
    ingest_directory(dataset.corpus_dir, components, settings, rebuild=True)

    judge = components.llm if use_judge else None

    per_metric: dict[str, list[float]] = {name: [] for name in METRIC_NAMES}
    rows = []
    for record in dataset.records:
        result = pipeline.answer(record.question)
        scores = score_record(record, result, judge)
        for name, value in asdict(scores).items():
            per_metric[name].append(value)
        rows.append((record, result, scores))

    thresholds = yaml.safe_load(THRESHOLDS_PATH.read_text())
    means = {name: statistics.mean(values) for name, values in per_metric.items()}

    report = render_report(dataset_name, means, thresholds, rows)
    print(report)
    Path("eval_report.md").write_text(report, encoding="utf-8")

    failures = [n for n in METRIC_NAMES if means[n] + 1e-9 < thresholds[n]]
    if failures:
        print(f"\nFAILED: below threshold -> {', '.join(failures)}", file=sys.stderr)
        return 1
    print("\nPASSED: all metrics meet thresholds")
    return 0


def render_report(dataset_name, means, thresholds, rows) -> str:
    lines = [
        f"# Eval report — dataset `{dataset_name}` ({len(rows)} records)",
        "",
        "| Metric | Mean | Threshold | Status |",
        "| --- | --- | --- | --- |",
    ]
    for name in METRIC_NAMES:
        ok = means[name] + 1e-9 >= thresholds[name]
        lines.append(
            f"| {name} | {means[name]:.3f} | {thresholds[name]:.3f} | "
            f"{'✅' if ok else '❌'} |"
        )
    lines += [
        "",
        "## Per-question",
        "",
        "| id | refused | faith | ctx | ans | cite | refuse |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for record, result, scores in rows:
        lines.append(
            f"| {record.id} | {result.refused} | {scores.faithfulness:.2f} | "
            f"{scores.context_relevance:.2f} | {scores.answer_relevance:.2f} | "
            f"{scores.citation_correctness:.2f} | {scores.refusal_accuracy:.2f} |"
        )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the RAG evaluation gate")
    parser.add_argument("--dataset", default="sample", help="dataset name under eval/datasets/")
    parser.add_argument(
        "--judge",
        action="store_true",
        help="use the configured LLMClient as an LLM judge for faithfulness/answer-relevance",
    )
    args = parser.parse_args(argv)
    return run(args.dataset, use_judge=args.judge)


if __name__ == "__main__":
    raise SystemExit(main())
