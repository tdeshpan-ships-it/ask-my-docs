from __future__ import annotations

import json
import sys


def main() -> None:
    import argparse

    from rag.config import Settings, build_components
    from rag.graph import RAGPipeline
    from rag.observability import configure_logging

    configure_logging()
    parser = argparse.ArgumentParser(description="Query the RAG pipeline from the CLI")
    parser.add_argument("question", nargs="?", help="Question to ask")
    args = parser.parse_args()

    question = args.question
    if not question:
        print("Usage: rag-query 'your question here'", file=sys.stderr)
        sys.exit(1)

    settings = Settings()
    components = build_components(settings)
    pipeline = RAGPipeline(components, settings)
    result = pipeline.answer(question)

    print(result.answer)
    if result.citations:
        print()
        for c in result.citations:
            loc = c.title + (f" > {c.section}" if c.section else "")
            if c.page:
                loc += f" (p. {c.page})"
            print(f"  [{c.marker}] {loc}")
    if "--json" in sys.argv:
        print(json.dumps({"answer": result.answer, "refused": result.refused}))
