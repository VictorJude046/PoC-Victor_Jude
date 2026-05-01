"""High-level chatbot orchestration service."""

from __future__ import annotations

import re
from dataclasses import dataclass

from app.agents.analytics_agent import AnalyticsAgent
from app.agents.base import source_snippets
from app.agents.chart_agent import ChartAgent
from app.agents.mcq_agent import MCQAgent
from app.agents.qa_agent import QAAgent
from app.agents.router_agent import RouterAgent
from app.agents.summary_agent import SummaryAgent
from app.config import Settings, get_settings
from app.ingestion.document_processor import prepare_document_chunks
from app.vectorstore.store import VectorStore, get_vector_store


@dataclass
class ChatbotResult:
    """Structured result returned by the chatbot service."""

    intent: str
    response: str
    sources: list[dict[str, str]]
    route_reason: str
    chart: dict | None = None


class ChatbotService:
    """Coordinate ingestion, routing, and specialized agents."""

    def __init__(self, settings: Settings | None = None, store: VectorStore | None = None) -> None:
        self.settings = settings or get_settings()
        self.store = store or get_vector_store(self.settings)
        self.router = RouterAgent()
        self.qa_agent = QAAgent(self.store, settings=self.settings)
        self.summary_agent = SummaryAgent(self.store, settings=self.settings)
        self.mcq_agent = MCQAgent(self.store, settings=self.settings)
        self.analytics_agent = AnalyticsAgent(self.store, settings=self.settings)
        self.chart_agent = ChartAgent()

    def ingest(self, *, reset: bool = True) -> dict[str, int | str]:
        """Process local PDFs/CSVs and index chunks."""

        chunks = prepare_document_chunks(self.settings)
        if reset:
            self.store.reset()
        added = self.store.add_chunks(chunks)
        return {
            "documents_processed": len({chunk.metadata.get("filename") for chunk in chunks}),
            "chunks_indexed": added,
            "total_chunks": self.store.count(),
            "vector_backend": self.store.backend,
        }

    def chat(
        self,
        message: str,
        *,
        mode: str | None = None,
        uploaded_files: list[object] | None = None,
    ) -> ChatbotResult:
        """Route and answer a user message."""

        decision = self.router.route(message, explicit_mode=mode)
        if decision.intent == "summary":
            response, chunks = self.summary_agent.summarize()
        elif decision.intent == "mcq":
            response, chunks = self.mcq_agent.generate(
                topic=None,
                num_questions=self._extract_num_questions(message),
            )
        elif decision.intent == "analytics":
            response, chunks = self.analytics_agent.analyze(focus=message)
        elif decision.intent == "chart":
            result = self.chart_agent.generate(uploaded_files or [], message)
            return ChatbotResult(
                intent="chart",
                response=result.response,
                sources=[],
                route_reason=decision.reason,
                chart=result.chart,
            )
        else:
            response, chunks = self.qa_agent.answer(message)

        return ChatbotResult(
            intent=decision.intent,
            response=response,
            sources=source_snippets(chunks),
            route_reason=decision.reason,
        )

    def generate_chart(self, *, message: str, uploaded_files: list[object]) -> ChatbotResult:
        """Generate a chart directly from uploaded files."""

        result = self.chart_agent.generate(uploaded_files, message)
        return ChatbotResult(
            intent="chart",
            response=result.response,
            sources=[],
            route_reason="Direct chart endpoint.",
            chart=result.chart,
        )

    def summarize(
        self,
        *,
        query: str | None = None,
        document_name: str | None = None,
        style: str = "concise",
    ) -> ChatbotResult:
        """Return a summary response."""

        response, chunks = self.summary_agent.summarize(
            query=query,
            document_name=document_name,
            style=style,
        )
        return ChatbotResult("summary", response, source_snippets(chunks), "Direct summary endpoint.")

    def generate_mcq(
        self,
        *,
        topic: str | None = None,
        document_name: str | None = None,
        num_questions: int = 5,
    ) -> ChatbotResult:
        """Return MCQs from indexed content."""

        response, chunks = self.mcq_agent.generate(
            topic=topic,
            document_name=document_name,
            num_questions=num_questions,
        )
        return ChatbotResult("mcq", response, source_snippets(chunks), "Direct MCQ endpoint.")

    def list_sources(self) -> list[str]:
        """Return indexed source filenames."""

        return self.store.list_sources()

    @staticmethod
    def _extract_num_questions(message: str) -> int:
        """Extract a requested MCQ count from a user message."""

        match = re.search(r"\b([1-9]|10)\b", message)
        if not match:
            return 5
        return int(match.group(1))
