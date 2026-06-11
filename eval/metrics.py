from __future__ import annotations

import re
from dataclasses import dataclass

from eval.harness.dataset import EvalRecord
from rag.generate.citations import extract_markers
from rag.graph import QueryResult
from rag.interfaces import LLMClient
from rag.interfaces.types import ChatMessage

_WORD_RE = re.compile(r"[a-z0-9]+")
_STOPWORDS = frozenset(
    "what when where which who why how the for and are was does did into a an of to in is be "
    "on at by with from that this it as or must can will should".split()
)


def _terms(text: str) -> set[str]:
    return set(_WORD_RE.findall(text.lower()))


def _content_terms(text: str) -> set[str]:
    return {w for w in _WORD_RE.findall(text.lower()) if len(w) > 2 and w not in _STOPWORDS}


def _retrieved_text(result: QueryResult) -> str:
    return " ".join(c.text for c in result.retrieved_chunks)


@dataclass(slots=True)
class RecordScores:
    faithfulness: float
    context_relevance: float
    answer_relevance: float
    citation_correctness: float
    refusal_accuracy: float


def _judge_yes_fraction(judge: LLMClient, prompt: str) -> float:
    completion = judge.generate(
        [ChatMessage(role="user", content=prompt)],
        system="You are a strict evaluator. Answer with only 'yes' or 'no'.",
        max_tokens=8,
    )
    return 1.0 if completion.text.strip().lower().startswith("yes") else 0.0


def faithfulness(record: EvalRecord, result: QueryResult, judge: LLMClient | None) -> float:
    if result.refused:
        return 1.0 if record.expect_refusal else 0.0
    if judge is not None:
        prompt = (
            f"Context:\n{_retrieved_text(result)}\n\nAnswer: {result.answer}\n\n"
            "Is every claim in the answer supported by the context? yes or no."
        )
        return _judge_yes_fraction(judge, prompt)
    answer_terms = _content_terms(result.answer)
    if not answer_terms:
        return 0.0
    grounded = answer_terms & _content_terms(_retrieved_text(result))
    return len(grounded) / len(answer_terms)


def context_relevance(record: EvalRecord, result: QueryResult) -> float:
    if record.expect_refusal:
        return 1.0 if result.refused else 0.0
    if not record.source_terms:
        return 1.0 if result.retrieved_chunks else 0.0
    haystack = _terms(_retrieved_text(result))
    hits = sum(1 for term in record.source_terms if _terms(term) & haystack)
    return hits / len(record.source_terms)


def answer_relevance(record: EvalRecord, result: QueryResult, judge: LLMClient | None) -> float:
    if record.expect_refusal:
        return 1.0 if result.refused else 0.0
    if result.refused:
        return 0.0
    if judge is not None:
        prompt = (
            f"Question: {record.question}\nAnswer: {result.answer}\n"
            "Does the answer directly address the question? yes or no."
        )
        return _judge_yes_fraction(judge, prompt)
    question_terms = _content_terms(record.question)
    ideal_terms = _content_terms(record.ideal_answer)
    answer_terms = _content_terms(result.answer)
    targets = question_terms | ideal_terms
    if not targets:
        return 1.0
    return len(answer_terms & targets) / len(targets)


def citation_correctness(result: QueryResult) -> float:
    if result.refused:
        return 1.0
    markers_in_answer = set(extract_markers(result.answer))
    if not markers_in_answer:
        return 0.0
    returned = {c.marker for c in result.citations}
    return len(markers_in_answer & returned) / len(markers_in_answer)


def refusal_accuracy(record: EvalRecord, result: QueryResult) -> float:
    return 1.0 if result.refused == record.expect_refusal else 0.0


def score_record(
    record: EvalRecord, result: QueryResult, judge: LLMClient | None = None
) -> RecordScores:
    return RecordScores(
        faithfulness=faithfulness(record, result, judge),
        context_relevance=context_relevance(record, result),
        answer_relevance=answer_relevance(record, result, judge),
        citation_correctness=citation_correctness(result),
        refusal_accuracy=refusal_accuracy(record, result),
    )
