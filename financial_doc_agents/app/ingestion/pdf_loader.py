"""PDF extraction utilities."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from app.ingestion.document_processor import RawDocument, safe_relative_path


def load_pdf_file(pdf_path: Path, extra_metadata: dict[str, Any] | None = None) -> list[RawDocument]:
    """Extract text per page from a single PDF file."""

    extra_metadata = extra_metadata or {}
    documents: list[RawDocument] = []

    try:
        import fitz
    except ImportError as exc:
        raise RuntimeError("PyMuPDF is required for PDF ingestion. Install pymupdf.") from exc

    try:
        with fitz.open(pdf_path) as pdf:
            if pdf.page_count == 0:
                return [
                    RawDocument(
                        text="",
                        metadata={
                            **extra_metadata,
                            "source_type": "pdf",
                            "filename": pdf_path.name,
                            "path": safe_relative_path(pdf_path),
                            "page_number": None,
                            "warning": "PDF contains no pages.",
                        },
                    )
                ]

            for page_index in range(pdf.page_count):
                page = pdf.load_page(page_index)
                text = page.get_text("text").strip()
                if not text:
                    text = "[No extractable text found on this page.]"
                documents.append(
                    RawDocument(
                        text=text,
                        metadata={
                            **extra_metadata,
                            "source_type": "pdf",
                            "filename": pdf_path.name,
                            "path": safe_relative_path(pdf_path),
                            "page_number": page_index + 1,
                        },
                    )
                )
    except Exception as exc:
        documents.append(
            RawDocument(
                text="",
                metadata={
                    **extra_metadata,
                    "source_type": "pdf",
                    "filename": pdf_path.name,
                    "path": safe_relative_path(pdf_path),
                    "error": f"Failed to extract PDF: {exc}",
                },
            )
        )
    return documents


def load_pdf_documents(pdf_dir: Path) -> list[RawDocument]:
    """Extract text per page from PDFs in the provided directory."""

    documents: list[RawDocument] = []
    if not pdf_dir.exists():
        return documents

    for pdf_path in sorted(pdf_dir.glob("*.pdf")):
        documents.extend(load_pdf_file(pdf_path))
    return documents
