from __future__ import annotations

from rag.interfaces.types import ChatMessage

SYSTEM_PROMPT = """\
You are a precise document assistant for clinical and operational documents.

Rules:
1. Answer ONLY from the provided document excerpts.
2. Cite every factual claim with the marker shown in the excerpt header, e.g. [C1].
3. If the excerpts do not contain enough information to answer the question, respond with exactly:
   I can't answer that from the provided documents.
4. Never fabricate information. Never speculate beyond the excerpts.
"""

REFUSAL_TEXT = "I can't answer that from the provided documents."


def build_messages(question: str, context: str) -> list[ChatMessage]:
    content = f"Document excerpts:\n\n{context}\n\nQuestion: {question}\n\nAnswer:"
    return [ChatMessage(role="user", content=content)]
