"""FastAPI backend for the financial document agents PoC."""

from __future__ import annotations

from fastapi import FastAPI, File, Form, HTTPException, UploadFile

from app.chat_manager import ChatSession, chat_manager
from app.config import get_settings
from app.schemas.request_models import (
    AgentResponse,
    AnalyticsRequest,
    ChartRequest,
    ChatRequest,
    ChatSessionModel,
    ChatsResponse,
    DeleteChatResponse,
    HealthResponse,
    IngestRequest,
    IngestResponse,
    MCQRequest,
    NewChatResponse,
    SourcesResponse,
    SummaryRequest,
    UploadResponse,
    UploadedFileModel,
)
from app.services.analytics_service import AnalyticsService
from app.services.chatbot_service import ChatbotService
from app.vectorstore.store import get_vector_store


app = FastAPI(
    title="Financial Document Agents PoC",
    description="Analyze financial PDFs and CSV files with OpenRouter-powered agents.",
    version="0.1.0",
)


def _uploaded_file_model(file: object) -> UploadedFileModel:
    """Serialize uploaded document metadata."""

    return UploadedFileModel(
        filename=getattr(file, "filename"),
        chunks_indexed=getattr(file, "chunks_indexed"),
        uploaded_at=getattr(file, "uploaded_at"),
    )


def _chat_model(session: ChatSession) -> ChatSessionModel:
    """Serialize one chat session for the API."""

    return ChatSessionModel(
        chat_id=session.chat_id,
        title=session.title,
        created_at=session.created_at,
        updated_at=session.updated_at,
        uploaded_files=[_uploaded_file_model(file) for file in session.uploaded_files],
        history=[
            {
                "role": message.role,
                "content": message.content,
                "agent": message.agent,
                "created_at": message.created_at,
            }
            for message in session.history
        ],
        latest_chart=session.latest_chart,
    )


def _get_session_or_404(chat_id: str) -> ChatSession:
    """Return a chat session or raise a 404 error."""

    try:
        return chat_manager.get_chat(chat_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=f"Chat '{chat_id}' was not found.") from exc


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    """Return service health and indexing status."""

    settings = get_settings()
    store = get_vector_store()
    return HealthResponse(
        status="ok",
        project="financial_doc_agents",
        vector_backend=store.backend,
        indexed_chunks=store.count(),
        document_chunk_size=settings.chunk_size,
        retrieval_top_k=settings.retrieval_top_k,
        max_prompt_context_chars=settings.max_prompt_context_chars,
    )


@app.post("/new-chat", response_model=NewChatResponse)
def new_chat() -> NewChatResponse:
    """Create a new isolated chat session."""

    session = chat_manager.create_chat()
    return NewChatResponse(chat_id=session.chat_id, title=session.title)


@app.get("/chats", response_model=ChatsResponse)
def chats() -> ChatsResponse:
    """List all in-memory chat sessions."""

    return ChatsResponse(chats=[_chat_model(session) for session in chat_manager.list_chats()])


@app.delete("/chat/{chat_id}", response_model=DeleteChatResponse)
def delete_chat(chat_id: str) -> DeleteChatResponse:
    """Delete one chat session and its vector namespace."""

    _get_session_or_404(chat_id)
    chat_manager.delete_chat(chat_id)
    return DeleteChatResponse(status="deleted", chat_id=chat_id)


@app.post("/upload", response_model=UploadResponse)
async def upload_file(
    chat_id: str = Form(...),
    file: UploadFile = File(...),
) -> UploadResponse:
    """Upload, process, chunk, and index a PDF or CSV for one chat."""

    session = _get_session_or_404(chat_id)
    if not file.filename:
        raise HTTPException(status_code=400, detail="Uploaded file must have a filename.")

    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    try:
        uploaded = chat_manager.save_and_index_upload(chat_id, file.filename, content)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return UploadResponse(
        chat_id=session.chat_id,
        filename=uploaded.filename,
        chunks_indexed=uploaded.chunks_indexed,
        uploaded_files=[_uploaded_file_model(item) for item in session.uploaded_files],
    )


@app.post("/ingest", response_model=IngestResponse)
def ingest(request: IngestRequest | None = None) -> IngestResponse:
    """Process PDFs and CSVs from data folders and build the vector index."""

    request = request or IngestRequest()
    details = ChatbotService().ingest(reset=request.reset)
    return IngestResponse(status="completed", details=details)


@app.get("/sources", response_model=SourcesResponse)
def sources(chat_id: str | None = None) -> SourcesResponse:
    """Return indexed source filenames."""

    if chat_id:
        session = _get_session_or_404(chat_id)
        return SourcesResponse(sources=session.vector_store.list_sources())
    return SourcesResponse(sources=ChatbotService().list_sources())


@app.post("/chat", response_model=AgentResponse)
def chat(request: ChatRequest) -> AgentResponse:
    """Route a user message to the appropriate specialized agent."""

    session = _get_session_or_404(request.chat_id)
    chat_manager.add_message(request.chat_id, "user", request.message)
    result = ChatbotService(store=session.vector_store).chat(
        request.message,
        mode=request.mode,
        uploaded_files=session.uploaded_files,
    )
    if result.chart:
        chat_manager.set_latest_chart(request.chat_id, result.chart)
    chat_manager.add_message(request.chat_id, "assistant", result.response, agent=result.intent)
    return AgentResponse(
        chat_id=request.chat_id,
        intent=result.intent,
        response=result.response,
        sources=result.sources,
        route_reason=result.route_reason,
        history=_chat_model(session).history,
        chart=result.chart,
    )


@app.post("/chart", response_model=AgentResponse)
def chart(request: ChartRequest) -> AgentResponse:
    """Generate a chart from files uploaded to one chat."""

    session = _get_session_or_404(request.chat_id)
    result = ChatbotService(store=session.vector_store).generate_chart(
        message=request.message,
        uploaded_files=session.uploaded_files,
    )
    if result.chart:
        chat_manager.set_latest_chart(request.chat_id, result.chart)
    return AgentResponse(
        chat_id=request.chat_id,
        intent=result.intent,
        response=result.response,
        sources=result.sources,
        route_reason=result.route_reason,
        history=_chat_model(session).history,
        chart=result.chart,
    )


@app.post("/summary", response_model=AgentResponse)
def summary(request: SummaryRequest | None = None) -> AgentResponse:
    """Generate a summary for indexed documents."""

    request = request or SummaryRequest()
    result = ChatbotService().summarize(
        query=request.query,
        document_name=request.document_name,
        style=request.style,
    )
    return AgentResponse(**result.__dict__)


@app.post("/generate-mcq", response_model=AgentResponse)
def generate_mcq(request: MCQRequest | None = None) -> AgentResponse:
    """Generate multiple-choice questions from indexed documents."""

    request = request or MCQRequest()
    result = ChatbotService().generate_mcq(
        topic=request.topic,
        document_name=request.document_name,
        num_questions=request.num_questions,
    )
    return AgentResponse(**result.__dict__)


@app.post("/analytics", response_model=AgentResponse)
def analytics(request: AnalyticsRequest | None = None) -> AgentResponse:
    """Generate financial analytics and insights."""

    request = request or AnalyticsRequest()
    result = AnalyticsService().run(focus=request.focus, document_name=request.document_name)
    return AgentResponse(**result)
