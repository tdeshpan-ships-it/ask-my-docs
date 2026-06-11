from __future__ import annotations

import re

from rag.generate.prompt import REFUSAL_TEXT
from rag.interfaces.types import ChatMessage, Completion
from rag.tokenization import count_tokens


class AnthropicLLMClient:
    """Anthropic messages API. base_url is configurable for a corporate gateway."""

    def __init__(
        self,
        model: str = "claude-haiku-4-5-20251001",
        *,
        api_key: str = "",
        base_url: str = "",
    ) -> None:
        import anthropic

        kwargs: dict = {"api_key": api_key or None}
        if base_url:
            kwargs["base_url"] = base_url
        self._client = anthropic.Anthropic(**kwargs)
        self.model_id = model

    def generate(
        self,
        messages: list[ChatMessage],
        *,
        system: str,
        max_tokens: int = 1024,
    ) -> Completion:
        api_messages = [{"role": m.role, "content": m.content} for m in messages]
        resp = self._client.messages.create(
            model=self.model_id,
            max_tokens=max_tokens,
            system=system,
            messages=api_messages,
        )
        text = resp.content[0].text if resp.content else ""
        refusal = resp.stop_reason == "refusal"
        if refusal:
            text = REFUSAL_TEXT
        return Completion(
            text=text,
            model=self.model_id,
            input_tokens=resp.usage.input_tokens,
            output_tokens=resp.usage.output_tokens,
            refusal=refusal,
        )


class OpenAICompatibleLLMClient:
    """Any /v1/chat/completions endpoint: vLLM, TGI, Ollama, Azure, gateway."""

    def __init__(self, base_url: str, model: str, *, api_key: str = "") -> None:
        import httpx

        self.model_id = model
        self._client = httpx.Client(
            base_url=base_url,
            headers={"Authorization": f"Bearer {api_key}"} if api_key else {},
            timeout=60,
        )

    def generate(
        self,
        messages: list[ChatMessage],
        *,
        system: str,
        max_tokens: int = 1024,
    ) -> Completion:
        api_messages = [{"role": "system", "content": system}] + [
            {"role": m.role, "content": m.content} for m in messages
        ]
        resp = self._client.post(
            "/chat/completions",
            json={"model": self.model_id, "messages": api_messages, "max_tokens": max_tokens},
        )
        resp.raise_for_status()
        data = resp.json()
        text = data["choices"][0]["message"]["content"]
        usage = data.get("usage", {})
        return Completion(
            text=text,
            model=self.model_id,
            input_tokens=usage.get("prompt_tokens", 0),
            output_tokens=usage.get("completion_tokens", 0),
        )


class ExtractiveStubLLMClient:
    """Deterministic offline LLM for CI and demos.

    Parses the [C#] context blocks from the prompt, selects sentences with the
    most question-content overlap, and cites them. Refuses when the question's
    content terms are not well-covered by the retrieved context — simulating the
    sufficiency judgment a real LLM makes via the prompt contract.
    """

    model_id = "extractive-stub-v1"

    _BLOCK_RE = re.compile(r"^\[(C\d+)\][^\n]*\n", re.MULTILINE)
    _SENTENCE_RE = re.compile(r"[^.!?\n]+[.!?]")
    _WORD_RE = re.compile(r"[a-z0-9]+")
    _STOPWORDS = frozenset(
        "what when where which who why how the for and are was does did into a an of to in "
        "is be on at by with from that this it as or".split()
    )
    _MIN_TERM_COVERAGE = 0.34

    def _content_terms(self, text: str) -> set[str]:
        return {
            w for w in self._WORD_RE.findall(text.lower())
            if len(w) > 2 and w not in self._STOPWORDS
        }

    def _parse(self, prompt: str) -> tuple[dict[str, str], str]:
        """Return ({marker: block_text}, question_text)."""
        question = ""
        q_match = re.search(r"Question:\s*(.+?)(?:\n|$)", prompt)
        if q_match:
            question = q_match.group(1).strip()

        blocks: dict[str, str] = {}
        parts = self._BLOCK_RE.split(prompt)
        i = 1
        while i + 1 < len(parts):
            marker = parts[i]
            text = parts[i + 1]
            next_header = re.search(r"\n\[C\d+\]", text)
            if next_header:
                text = text[: next_header.start()]
            blocks[marker] = text.strip()
            i += 2

        return blocks, question

    def generate(
        self,
        messages: list[ChatMessage],
        *,
        system: str,
        max_tokens: int = 1024,
    ) -> Completion:
        prompt = messages[-1].content
        blocks, question = self._parse(prompt)
        input_tokens = count_tokens(prompt)

        question_content = self._content_terms(question)
        context_terms = self._content_terms(" ".join(blocks.values()))
        coverage = (
            len(question_content & context_terms) / len(question_content)
            if question_content
            else 0.0
        )

        scored_sentences: list[tuple[int, int, str, str]] = []
        for marker, text in blocks.items():
            # Collapse hard-wrap newlines so sentences spanning wrapped lines
            # aren't fragmented at the line break before splitting.
            flat = re.sub(r"\s+", " ", text)
            for sentence in self._SENTENCE_RE.findall(flat):
                sentence_terms = set(self._WORD_RE.findall(sentence.lower()))
                covered = len(question_content & sentence_terms)
                if covered:
                    scored_sentences.append(
                        (covered, len(sentence_terms), sentence.strip(), marker)
                    )

        if not blocks or not scored_sentences or coverage < self._MIN_TERM_COVERAGE:
            answer = REFUSAL_TEXT
        else:
            scored_sentences.sort(key=lambda item: (item[0], -item[1]), reverse=True)
            parts, seen_sentences = [], set()
            for _covered, _len, sentence, marker in scored_sentences[:2]:
                if sentence not in seen_sentences:
                    seen_sentences.add(sentence)
                    if sentence and sentence[-1] in ".!?":
                        parts.append(f"{sentence[:-1].rstrip()} [{marker}]{sentence[-1]}")
                    else:
                        parts.append(f"{sentence} [{marker}]")
            answer = " ".join(parts)

        words = answer.split()
        if len(words) > max_tokens:
            answer = " ".join(words[:max_tokens])
        return Completion(
            text=answer,
            model=self.model_id,
            input_tokens=input_tokens,
            output_tokens=count_tokens(answer),
        )
