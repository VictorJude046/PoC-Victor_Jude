"""In-memory multi-chat session manager for the PoC."""

from __future__ import annotations

import re
import shutil
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from app.config import Settings, get_settings
from app.ingestion.csv_loader import load_csv_file
from app.ingestion.document_processor import raw_documents_to_chunks
from app.ingestion.pdf_loader import load_pdf_file
from app.vectorstore.store import VectorStore


SUPPORTED_UPLOADS = {".pdf", ".csv"}


@dataclass
class ChatMessage:
    """One message in a chat session."""

    role: str
    content: str
    agent: str | None = None
    created_at: str = field(default_factory=lambda: _now_iso())


@dataclass
class UploadedDocument:
    """A file uploaded into one chat session."""

    filename: str
    path: str
    chunks_indexed: int
    uploaded_at: str = field(default_factory=lambda: _now_iso())


@dataclass
class ChatSession:
    """State for one isolated chat session."""

    chat_id: str
    title: str
    collection_name: str
    vector_store: VectorStore
    created_at: str = field(default_factory=lambda: _now_iso())
    updated_at: str = field(default_factory=lambda: _now_iso())
    history: list[ChatMessage] = field(default_factory=list)
    uploaded_files: list[UploadedDocument] = field(default_factory=list)
    latest_chart: dict | None = None


def _now_iso() -> str:
    """Return a compact UTC timestamp."""

    return datetime.now(timezone.utc).isoformat()


def _safe_filename(filename: str) -> str:
    """Return a safe uploaded filename."""

    basename = Path(filename).name.strip() or "uploaded_file"
    return re.sub(r"[^A-Za-z0-9._-]+", "_", basename)


def _collection_name(chat_id: str) -> str:
    """Create a Chroma-compatible collection name for a chat."""

    return f"chat_{chat_id.replace('-', '')}"


class ChatManager:
    """Manage PoC chat sessions in memory."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self.settings.upload_dir.mkdir(parents=True, exist_ok=True)
        self._sessions: dict[str, ChatSession] = {}

    def create_chat(self) -> ChatSession:
        """Create and return a new chat session."""

        chat_id = str(uuid.uuid4())
        title = f"Chat {len(self._sessions) + 1}"
        session = ChatSession(
            chat_id=chat_id,
            title=title,
            collection_name=_collection_name(chat_id),
            vector_store=VectorStore(
                persist_dir=self.settings.vector_db_dir,
                collection_name=_collection_name(chat_id),
            ),
        )
        self._sessions[chat_id] = session
        return session

    def list_chats(self) -> list[ChatSession]:
        """Return chat sessions ordered by latest update."""

        return sorted(self._sessions.values(), key=lambda chat: chat.updated_at, reverse=True)

    def get_chat(self, chat_id: str) -> ChatSession:
        """Return a chat or raise KeyError when it does not exist."""

        return self._sessions[chat_id]

    def delete_chat(self, chat_id: str) -> None:
        """Delete chat state, vector namespace, and uploaded files."""

        session = self.get_chat(chat_id)
        session.vector_store.delete_collection()
        shutil.rmtree(self.settings.upload_dir / chat_id, ignore_errors=True)
        del self._sessions[chat_id]

    def add_message(self, chat_id: str, role: str, content: str, agent: str | None = None) -> None:
        """Append one message to a chat history."""

        session = self.get_chat(chat_id)
        session.history.append(ChatMessage(role=role, content=content, agent=agent))
        if role == "user" and session.title.startswith("Chat "):
            session.title = content[:40] or session.title
        session.updated_at = _now_iso()

    def set_latest_chart(self, chat_id: str, chart: dict | None) -> None:
        """Store the latest successful chart payload for a chat."""

        session = self.get_chat(chat_id)
        session.latest_chart = chart
        session.updated_at = _now_iso()

    def save_and_index_upload(self, chat_id: str, filename: str, content: bytes) -> UploadedDocument:
        """Save, process, chunk, and index one uploaded PDF or CSV for a chat."""

        session = self.get_chat(chat_id)
        safe_name = _safe_filename(filename)
        suffix = Path(safe_name).suffix.lower()
        if suffix not in SUPPORTED_UPLOADS:
            raise ValueError("Only PDF and CSV uploads are supported.")

        chat_upload_dir = self.settings.upload_dir / chat_id
        chat_upload_dir.mkdir(parents=True, exist_ok=True)
        target_path = self._unique_upload_path(chat_upload_dir, safe_name)
        target_path.write_bytes(content)

        metadata = {"chat_id": chat_id}
        if suffix == ".pdf":
            raw_documents = load_pdf_file(target_path, extra_metadata=metadata)
        else:
            raw_documents = load_csv_file(target_path, extra_metadata=metadata)

        chunks = raw_documents_to_chunks(raw_documents, settings=self.settings)
        indexed_count = session.vector_store.add_chunks(chunks)
        uploaded = UploadedDocument(
            filename=target_path.name,
            path=str(target_path),
            chunks_indexed=indexed_count,
        )
        session.uploaded_files.append(uploaded)
        session.updated_at = _now_iso()
        return uploaded

    @staticmethod
    def _unique_upload_path(directory: Path, filename: str) -> Path:
        """Avoid overwriting files with the same name inside a chat."""

        candidate = directory / filename
        if not candidate.exists():
            return candidate

        stem = candidate.stem
        suffix = candidate.suffix
        counter = 2
        while True:
            candidate = directory / f"{stem}_{counter}{suffix}"
            if not candidate.exists():
                return candidate
            counter += 1


chat_manager = ChatManager()
