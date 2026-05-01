"""Prompt templates for the specialized document agents."""

from __future__ import annotations

from langchain_core.prompts import ChatPromptTemplate


QA_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You answer questions only from the supplied document context. "
            "If the answer is not present, say the information is not available in the documents.",
        ),
        ("human", "Question:\n{question}\n\nDocument context:\n{context}"),
    ]
)

SUMMARY_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You summarize financial documents clearly. Include key figures, entities, periods, "
            "risks, and notable caveats when present.",
        ),
        ("human", "Summary style: {style}\n\nDocument content:\n{context}"),
    ]
)

MCQ_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "Generate high-quality multiple-choice questions from financial document content. "
            "Each question must have options A, B, C, D, the correct answer, and a short explanation.",
        ),
        ("human", "Create {num_questions} MCQs from this content:\n\n{context}"),
    ]
)

ANALYTICS_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a financial analyst. Separate factual observations from interpretations. "
            "Identify trends, anomalies, risks, opportunities, and key metrics when evidence supports them.",
        ),
        ("human", "Analyze this financial evidence:\n\n{context}"),
    ]
)


def render_prompt(template: ChatPromptTemplate, **kwargs: str | int) -> list[dict[str, str]]:
    """Render a LangChain chat prompt into OpenRouter-compatible messages."""

    messages = template.format_messages(**kwargs)
    return [
        {
            "role": "system" if message.type == "system" else "user",
            "content": str(message.content),
        }
        for message in messages
    ]

