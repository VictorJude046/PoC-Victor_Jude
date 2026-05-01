"""Intent router for the multi-agent chatbot."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class RouteDecision:
    """Routing decision for a user message."""

    intent: str
    reason: str


class RouterAgent:
    """Route requests to specialized agents using transparent rules."""

    SUMMARY_TERMS = ("summary", "summarize", "overview", "brief", "recap")
    MCQ_TERMS = ("mcq", "quiz", "multiple choice", "questionnaire", "test me")
    ANALYTICS_TERMS = (
        "analytics",
        "insight",
        "trend",
        "anomaly",
        "risk",
        "opportunity",
        "metric",
        "financial analysis",
    )
    CHART_TERMS = (
        "chart",
        "graph",
        "plot",
        "visualize",
        "visualise",
        "dashboard",
        "trend line",
        "bar chart",
        "pie chart",
        "revenue chart",
        "expenses chart",
        "expense chart",
        "profit chart",
    )

    def route(self, message: str, explicit_mode: str | None = None) -> RouteDecision:
        """Return the best specialized agent intent for a message."""

        if explicit_mode:
            normalized = explicit_mode.strip().lower()
            if normalized in {"qa", "question", "ask question"}:
                return RouteDecision("qa", "Explicit user mode.")
            if normalized in {"summary", "summarize"}:
                return RouteDecision("summary", "Explicit user mode.")
            if normalized in {"mcq", "generate mcq"}:
                return RouteDecision("mcq", "Explicit user mode.")
            if normalized in {"analytics", "insights"}:
                return RouteDecision("analytics", "Explicit user mode.")
            if normalized in {"chart", "graph", "plot", "dashboard"}:
                return RouteDecision("chart", "Explicit user mode.")

        text = message.lower()
        if any(term in text for term in self.CHART_TERMS):
            return RouteDecision("chart", "Message asks for chart or dashboard generation.")
        if any(term in text for term in self.MCQ_TERMS):
            return RouteDecision("mcq", "Message asks for MCQ or quiz generation.")
        if any(term in text for term in self.ANALYTICS_TERMS):
            return RouteDecision("analytics", "Message asks for financial insights.")
        if any(term in text for term in self.SUMMARY_TERMS):
            return RouteDecision("summary", "Message asks for summarization.")
        return RouteDecision("qa", "Default route for document question answering.")
