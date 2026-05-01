"""Financial analytics and insight generation agent."""

from __future__ import annotations

from app.agents.base import format_context, safe_llm_call
from app.config import Settings, get_settings
from app.llm.openrouter_client import OpenRouterClient
from app.llm.prompts import ANALYTICS_PROMPT, render_prompt
from app.vectorstore.store import VectorStore, get_vector_store


class AnalyticsAgent:
    """Generate financial observations and LLM-assisted interpretations."""

    def __init__(
        self,
        store: VectorStore | None = None,
        client: OpenRouterClient | None = None,
        settings: Settings | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.store = store or get_vector_store(self.settings)
        self.client = client or OpenRouterClient()

    def analyze(
        self,
        *,
        focus: str | None = None,
        document_name: str | None = None,
    ) -> tuple[str, list]:
        """Analyze relevant indexed chunks."""

        if document_name:
            chunks = self.store.chunks_for_filename(
                document_name,
                limit=self.settings.global_context_chunk_limit,
            )
        elif focus:
            chunks = self.store.search(focus, top_k=self.settings.retrieval_top_k)
        else:
            chunks = self.store.all_chunks(limit=self.settings.global_context_chunk_limit)

        if not chunks:
            return "No indexed documents are available for analytics. Run ingestion first.", []

        context = format_context(chunks, max_chars=self.settings.max_prompt_context_chars)
        messages = render_prompt(ANALYTICS_PROMPT, context=context)
        content, error = safe_llm_call(self.client, messages)
        if content:
            return content, chunks

        factual_sources = sorted({str(chunk.metadata.get("filename", "unknown")) for chunk in chunks})
        return (
            "Mock fallback: OpenRouter is not available.\n\n"
            "Factual observations:\n"
            f"- Indexed sources reviewed: {', '.join(factual_sources)}\n"
            f"- Retrieved chunks reviewed: {len(chunks)}\n\n"
            "Interpretations:\n"
            "- Add OPENROUTER_API_KEY to enable trend, risk, opportunity, and anomaly analysis.\n\n"
            f"Evidence preview:\n{context[:2500]}\n\n"
            f"LLM status: {error}",
            chunks,
        )
