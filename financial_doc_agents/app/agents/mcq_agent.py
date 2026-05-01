"""Multiple-choice question generation agent."""

from __future__ import annotations

import re

from app.agents.base import format_context, safe_llm_call
from app.config import Settings, get_settings
from app.llm.openrouter_client import OpenRouterClient
from app.llm.prompts import MCQ_PROMPT, render_prompt
from app.vectorstore.store import VectorStore, get_vector_store


class MCQAgent:
    """Generate MCQs from indexed financial document content."""

    def __init__(
        self,
        store: VectorStore | None = None,
        client: OpenRouterClient | None = None,
        settings: Settings | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.store = store or get_vector_store(self.settings)
        self.client = client or OpenRouterClient()

    def generate(
        self,
        *,
        topic: str | None = None,
        document_name: str | None = None,
        num_questions: int = 5,
    ) -> tuple[str, list]:
        """Generate multiple-choice questions from relevant chunks."""

        if document_name:
            chunks = self.store.chunks_for_filename(
                document_name,
                limit=self.settings.global_context_chunk_limit,
            )
        elif topic:
            chunks = self.store.search(topic, top_k=self.settings.retrieval_top_k)
        else:
            chunks = self.store.all_chunks(limit=self.settings.global_context_chunk_limit)

        if not chunks:
            return "No indexed documents are available for MCQ generation. Run ingestion first.", []

        context = format_context(chunks, max_chars=self.settings.max_prompt_context_chars)
        messages = render_prompt(MCQ_PROMPT, num_questions=num_questions, context=context)
        content, error = safe_llm_call(self.client, messages)
        if content:
            return content, chunks

        return (
            "Mock fallback: OpenRouter is not available. Sample MCQs based on visible document text:\n\n"
            f"{self._fallback_mcqs(context, num_questions)}\n\n"
            f"LLM status: {error}",
            chunks,
        )

    def _fallback_mcqs(self, context: str, num_questions: int) -> str:
        """Create simple placeholder MCQs without an LLM."""

        sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", context) if len(s.strip()) > 40]
        output: list[str] = []
        for index in range(max(1, num_questions)):
            sentence = sentences[index % len(sentences)] if sentences else "The indexed documents contain financial content."
            output.append(
                f"{index + 1}. Which statement is supported by the indexed content?\n"
                f"A. {sentence[:180]}\n"
                "B. The documents contain no financial data.\n"
                "C. The document source is unavailable.\n"
                "D. The data was not ingested.\n"
                "Correct answer: A\n"
                "Explanation: Option A is derived from the retrieved document context."
            )
        return "\n\n".join(output)
