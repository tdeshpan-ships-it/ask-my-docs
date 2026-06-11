from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, TypedDict

from langgraph.graph import END, StateGraph

from rag.config import Components, Settings
from rag.generate.citations import extract_markers
from rag.generate.context import assemble_context, clean_section
from rag.generate.prompt import REFUSAL_TEXT, SYSTEM_PROMPT, build_messages
from rag.interfaces.types import Chunk, Completion, ScoredChunk
from rag.observability import new_correlation_id, timed_stage
from rag.retrieve.preprocess import preprocess_query
from rag.validate.response import Disposition, validate_answer

log = logging.getLogger(__name__)


class QueryState(TypedDict, total=False):
    question: str
    query: str
    reranked: list[ScoredChunk]
    answer: str
    refused: bool
    disposition: str
    context_text: str
    chunks_by_marker: dict[str, Chunk]
    completion: Completion
    diagnostics: dict[str, Any]


@dataclass(slots=True)
class CitationOut:
    marker: str
    chunk_id: str
    source: str
    title: str
    section: str | None
    page: int | None


@dataclass(slots=True)
class QueryResult:
    answer: str
    refused: bool
    citations: list[CitationOut]
    diagnostics: dict[str, Any]
    retrieved_chunks: list[Chunk] = field(default_factory=list)


def build_graph(components: Components, settings: Settings):
    def preprocess(state: QueryState) -> QueryState:
        with timed_stage(state["diagnostics"], "preprocess"):
            return {"query": preprocess_query(state["question"])}

    def retrieve(state: QueryState) -> QueryState:
        with timed_stage(state["diagnostics"], "hybrid_search"):
            query = state["query"]
            [qv] = components.embedder.embed([query])
            results = components.store.hybrid_search(query, qv, k=settings.retrieval_k)
        return {"reranked": results}

    def rerank(state: QueryState) -> QueryState:
        with timed_stage(state["diagnostics"], "rerank"):
            fused = state["reranked"][: settings.rerank_top_n]
            reranked = components.reranker.rerank(state["query"], [s.chunk for s in fused])
        state["diagnostics"]["reranked"] = [
            {"chunk_id": s.chunk.chunk_id, "score": round(s.score, 4)} for s in reranked[:6]
        ]
        return {"reranked": reranked}

    def assemble(state: QueryState) -> QueryState:
        with timed_stage(state["diagnostics"], "assemble"):
            kept = [s for s in state["reranked"] if s.score >= settings.relevance_floor]
            ctx = assemble_context(kept[: settings.context_chunks], token_budget=settings.context_token_budget)
        state["diagnostics"]["context_chunks"] = len(ctx.chunks_by_marker)
        return {"context_text": ctx.text, "chunks_by_marker": ctx.chunks_by_marker}

    def generate(state: QueryState) -> QueryState:
        with timed_stage(state["diagnostics"], "generate"):
            msgs = build_messages(state["question"], state["context_text"])
            completion = components.llm.generate(
                msgs, system=SYSTEM_PROMPT, max_tokens=settings.llm_max_tokens
            )
        return {"completion": completion, "answer": completion.text}

    def validate(state: QueryState) -> QueryState:
        with timed_stage(state["diagnostics"], "validate"):
            result = validate_answer(state["completion"], state["chunks_by_marker"])
        state["diagnostics"]["validation"] = {
            "disposition": result.disposition,
            "reasons": result.reasons,
        }
        refused = result.disposition in (Disposition.REFUSAL, Disposition.REJECTED)
        answer = state["answer"] if not refused else REFUSAL_TEXT
        return {
            "refused": refused,
            "answer": answer,
            "disposition": result.disposition,
        }

    def refuse(state: QueryState) -> QueryState:
        return {"refused": True, "answer": REFUSAL_TEXT, "disposition": "refusal"}

    def should_refuse(state: QueryState) -> str:
        kept = [s for s in state["reranked"] if s.score >= settings.relevance_floor]
        return "refuse" if not kept else "assemble"

    graph = StateGraph(QueryState)
    graph.add_node("preprocess", preprocess)
    graph.add_node("retrieve", retrieve)
    graph.add_node("rerank", rerank)
    graph.add_node("assemble", assemble)
    graph.add_node("generate", generate)
    graph.add_node("validate", validate)
    graph.add_node("refuse", refuse)

    graph.set_entry_point("preprocess")
    graph.add_edge("preprocess", "retrieve")
    graph.add_edge("retrieve", "rerank")
    graph.add_conditional_edges("rerank", should_refuse, {"assemble": "assemble", "refuse": "refuse"})
    graph.add_edge("assemble", "generate")
    graph.add_edge("generate", "validate")
    graph.add_edge("validate", END)
    graph.add_edge("refuse", END)

    return graph.compile()


class RAGPipeline:
    def __init__(self, components: Components, settings: Settings) -> None:
        self._graph = build_graph(components, settings)

    def answer(self, question: str) -> QueryResult:
        correlation_id = new_correlation_id()
        initial: QueryState = {
            "question": question,
            "diagnostics": {"correlation_id": correlation_id},
            "chunks_by_marker": {},
            "reranked": [],
        }
        final = self._graph.invoke(initial)

        citations: list[CitationOut] = []
        chunks_by_marker = final.get("chunks_by_marker", {})
        for marker in extract_markers(final["answer"]):
            chunk = chunks_by_marker.get(marker)
            if chunk is None:
                continue
            citations.append(
                CitationOut(
                    marker=marker,
                    chunk_id=chunk.chunk_id,
                    source=chunk.source,
                    title=chunk.title,
                    section=clean_section(chunk),
                    page=chunk.page,
                )
            )

        log.info(
            "query answered",
            extra={
                "correlation_id": correlation_id,
                "refused": final["refused"],
                "disposition": final.get("disposition"),
                "latency_ms": final["diagnostics"].get("latency_ms"),
            },
        )
        return QueryResult(
            answer=final["answer"],
            refused=final["refused"],
            citations=citations,
            diagnostics=final["diagnostics"],
            retrieved_chunks=list(chunks_by_marker.values()),
        )
