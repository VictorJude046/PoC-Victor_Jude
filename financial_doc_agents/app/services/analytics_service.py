"""Analytics service wrapper."""

from __future__ import annotations

from app.agents.analytics_agent import AnalyticsAgent
from app.agents.base import source_snippets
from app.config import Settings, get_settings
from app.vectorstore.store import VectorStore, get_vector_store


class AnalyticsService:
    """Expose financial analytics as a service."""

    def __init__(self, store: VectorStore | None = None, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self.store = store or get_vector_store(self.settings)
        self.agent = AnalyticsAgent(self.store, settings=self.settings)

    def run(self, *, focus: str | None = None, document_name: str | None = None) -> dict:
        """Generate analytics and return response plus sources."""

        response, chunks = self.agent.analyze(focus=focus, document_name=document_name)
        return {
            "intent": "analytics",
            "response": response,
            "sources": source_snippets(chunks),
        }
