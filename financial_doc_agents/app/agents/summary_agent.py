"""Document summarization agent."""

from __future__ import annotations

from app.agents.base import format_context, safe_llm_call
from app.config import Settings, get_settings
from app.llm.openrouter_client import OpenRouterClient
from app.llm.prompts import SUMMARY_PROMPT, render_prompt
from app.vectorstore.store import VectorStore, get_vector_store


class SummaryAgent:
    """Generate concise or detailed summaries for indexed documents."""

    def __init__(
        self,
        store: VectorStore | None = None,
        client: OpenRouterClient | None = None,
        settings: Settings | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.store = store or get_vector_store(self.settings)
        self.client = client or OpenRouterClient()

    def summarize(
        self,
        *,
        query: str | None = None,
        document_name: str | None = None,
        style: str = "concise",
    ) -> tuple[str, list]:
        """Summarize matching chunks or all indexed chunks."""

        if document_name:
            chunks = self.store.chunks_for_filename(
                document_name,
                limit=self.settings.global_context_chunk_limit,
            )
        elif query:
            chunks = self.store.search(query, top_k=self.settings.retrieval_top_k)
        else:
            chunks = self.store.all_chunks(limit=self.settings.global_context_chunk_limit)

        if not chunks:
            if document_name:
                return (
                    f"No indexed chunks were found for '{document_name}'. "
                    "Run ingestion or check the exact filename.",
                    [],
                )
            return "No indexed documents are available to summarize. Run ingestion first.", []

        context = format_context(chunks, max_chars=self.settings.max_prompt_context_chars)
        messages = render_prompt(SUMMARY_PROMPT, style=style, context=context)
        content, error = safe_llm_call(self.client, messages)
        if content:
            return content, chunks

        return (
            "Mock fallback: OpenRouter is not available. Here is an extractive summary preview.\n\n"
            f"{context[:3000]}\n\n"
            f"LLM status: {error}",
            chunks,
        )
