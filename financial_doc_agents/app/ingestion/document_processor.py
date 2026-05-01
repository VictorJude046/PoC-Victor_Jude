"""Document chunking and ingestion orchestration."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from app.config import Settings, get_settings


@dataclass
class RawDocument:
    """Extracted document text with metadata."""

    text: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class DocumentChunk:
    """A retrieval-ready text chunk with metadata."""

    id: str
    text: str
    metadata: dict[str, Any] = field(default_factory=dict)


def chunk_text(
    text: str,
    *,
    chunk_size: int = 800,
    chunk_overlap: int = 120,
) -> list[str]:
    """Split text into overlapping chunks suitable for retrieval."""

    cleaned = " ".join(text.split())
    if not cleaned:
        return []
    if len(cleaned) <= chunk_size:
        return [cleaned]

    chunks: list[str] = []
    start = 0
    while start < len(cleaned):
        end = min(start + chunk_size, len(cleaned))
        boundary = cleaned.rfind(". ", start, end)
        if boundary > start + int(chunk_size * 0.6):
            end = boundary + 1
        chunks.append(cleaned[start:end].strip())
        if end >= len(cleaned):
            break
        start = max(0, end - chunk_overlap)
    return [chunk for chunk in chunks if chunk]


def raw_documents_to_chunks(
    documents: list[RawDocument],
    *,
    settings: Settings | None = None,
) -> list[DocumentChunk]:
    """Convert raw extracted documents into stable chunks."""

    settings = settings or get_settings()
    chunks: list[DocumentChunk] = []
    for document in documents:
        for index, text in enumerate(
            chunk_text(
                document.text,
                chunk_size=settings.chunk_size,
                chunk_overlap=settings.chunk_overlap,
            )
        ):
            digest_input = f"{document.metadata}|{index}|{text[:120]}".encode("utf-8")
            chunk_id = hashlib.sha1(digest_input).hexdigest()
            chunks.append(
                DocumentChunk(
                    id=chunk_id,
                    text=text,
                    metadata={**document.metadata, "chunk_index": index},
                )
            )
    return chunks


def load_all_documents(settings: Settings | None = None) -> list[RawDocument]:
    """Load all supported PDFs and CSVs from the configured data folders."""

    from app.ingestion.csv_loader import load_csv_documents
    from app.ingestion.pdf_loader import load_pdf_documents

    settings = settings or get_settings()
    settings.pdf_dir.mkdir(parents=True, exist_ok=True)
    settings.csv_dir.mkdir(parents=True, exist_ok=True)
    return [
        *load_pdf_documents(settings.pdf_dir),
        *load_csv_documents(settings.csv_dir),
    ]


def prepare_document_chunks(settings: Settings | None = None) -> list[DocumentChunk]:
    """Load, process, and chunk all local documents."""

    settings = settings or get_settings()
    return raw_documents_to_chunks(load_all_documents(settings), settings=settings)


def safe_relative_path(path: Path) -> str:
    """Return a stable display path for metadata."""

    try:
        return str(path.relative_to(get_settings().data_dir))
    except ValueError:
        return path.name
