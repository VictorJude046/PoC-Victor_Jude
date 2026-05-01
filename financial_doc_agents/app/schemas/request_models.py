"""Pydantic request and response models for the API."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    """Health endpoint response."""

    status: str
    project: str
    vector_backend: str
    indexed_chunks: int
    document_chunk_size: int
    retrieval_top_k: int
    max_prompt_context_chars: int


class IngestRequest(BaseModel):
    """Ingestion request."""

    reset: bool = True


class IngestResponse(BaseModel):
    """Ingestion response."""

    status: str
    details: dict[str, Any]


class SourcesResponse(BaseModel):
    """Indexed source filenames."""

    sources: list[str]


class NewChatResponse(BaseModel):
    """Response returned when creating a chat."""

    chat_id: str
    title: str


class ChatMessageModel(BaseModel):
    """Serialized chat message."""

    role: str
    content: str
    agent: str | None = None
    created_at: str


class UploadedFileModel(BaseModel):
    """Serialized uploaded file metadata."""

    filename: str
    chunks_indexed: int
    uploaded_at: str


class ChartPayload(BaseModel):
    """Chart data returned by the Chart Agent."""

    chart_type: str
    title: str
    x_axis: str | None = None
    y_axis: str | None = None
    data: list[dict[str, Any]] = Field(default_factory=list)
    insight: str
    source_files: list[str] = Field(default_factory=list)
    extraction_method: str | None = None


class ChatSessionModel(BaseModel):
    """Serialized chat session summary."""

    chat_id: str
    title: str
    created_at: str
    updated_at: str
    uploaded_files: list[UploadedFileModel]
    history: list[ChatMessageModel]
    latest_chart: ChartPayload | None = None


class ChatsResponse(BaseModel):
    """List of chat sessions."""

    chats: list[ChatSessionModel]


class DeleteChatResponse(BaseModel):
    """Delete chat response."""

    status: str
    chat_id: str


class UploadResponse(BaseModel):
    """Upload processing response."""

    chat_id: str
    filename: str
    chunks_indexed: int
    uploaded_files: list[UploadedFileModel]


class ChatRequest(BaseModel):
    """Chat endpoint request."""

    chat_id: str = Field(..., min_length=1)
    message: str = Field(..., min_length=1)
    mode: str | None = Field(
        default=None,
        description="Optional explicit mode: qa, summary, mcq, analytics.",
    )


class AgentResponse(BaseModel):
    """Generic agent response."""

    chat_id: str | None = None
    intent: str
    response: str
    sources: list[dict[str, str]] = Field(default_factory=list)
    route_reason: str | None = None
    history: list[ChatMessageModel] = Field(default_factory=list)
    chart: ChartPayload | None = None


class SummaryRequest(BaseModel):
    """Summary endpoint request."""

    query: str | None = None
    document_name: str | None = Field(
        default=None,
        description="Exact indexed filename to summarize, for example financial_report.pdf.",
    )
    style: str = "concise"


class MCQRequest(BaseModel):
    """MCQ generation request."""

    topic: str | None = None
    document_name: str | None = Field(
        default=None,
        description="Exact indexed filename to generate MCQs from.",
    )
    num_questions: int = Field(default=5, ge=1, le=10)


class AnalyticsRequest(BaseModel):
    """Analytics endpoint request."""

    focus: str | None = None
    document_name: str | None = Field(
        default=None,
        description="Exact indexed filename to analyze.",
    )


class ChartRequest(BaseModel):
    """Chart endpoint request."""

    chat_id: str = Field(..., min_length=1)
    message: str = Field(default="Generate a chart from this chat's uploaded files.")
