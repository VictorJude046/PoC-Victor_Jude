"""Question-answering agent."""

from __future__ import annotations

from app.agents.base import format_context, safe_llm_call
from app.config import Settings, get_settings
from app.llm.openrouter_client import OpenRouterClient
from app.llm.prompts import QA_PROMPT, render_prompt
from app.vectorstore.store import VectorStore, get_vector_store


class QAAgent:
    """Answer user questions from retrieved document context."""

    def __init__(
        self,
        store: VectorStore | None = None,
        client: OpenRouterClient | None = None,
        settings: Settings | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.store = store or get_vector_store(self.settings)
        self.client = client or OpenRouterClient()

    def answer(self, question: str, *, top_k: int | None = None) -> tuple[str, list]:
        """Answer a question and return the supporting chunks."""

        chunks = self.store.search(question, top_k=top_k or self.settings.retrieval_top_k)
        if not chunks:
            return "The information is not available in the indexed documents.", []

        context = format_context(chunks, max_chars=self.settings.max_prompt_context_chars)
        messages = render_prompt(QA_PROMPT, question=question, context=context)
        content, error = safe_llm_call(self.client, messages)
        if content:
            return content, chunks

        return (
            "Mock fallback: OpenRouter is not available, so no generative answer was produced.\n\n"
            "Most relevant document context:\n"
            f"{context[:2500]}\n\n"
            f"LLM status: {error}",
            chunks,
        )
