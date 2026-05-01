"""Shared helpers for specialized agents."""

from __future__ import annotations

from app.ingestion.document_processor import DocumentChunk
from app.llm.openrouter_client import OpenRouterClient, OpenRouterError


def format_context(chunks: list[DocumentChunk], *, max_chars: int = 7000) -> str:
    """Format chunks into compact context with source labels."""

    parts: list[str] = []
    used = 0
    for index, chunk in enumerate(chunks, start=1):
        source = chunk.metadata.get("filename", "unknown")
        page = chunk.metadata.get("page_number")
        label = f"[{index}] {source}"
        if page:
            label += f", page {page}"
        text = f"{label}\n{chunk.text}"
        remaining = max_chars - used
        if remaining <= 0:
            break
        if len(text) > remaining:
            if remaining > 100:
                parts.append(f"{text[:remaining].rstrip()}...")
            break
        if used + len(text) > max_chars:
            break
        parts.append(text)
        used += len(text)
    return "\n\n".join(parts)


def source_snippets(chunks: list[DocumentChunk], *, max_chars: int = 280) -> list[dict[str, str]]:
    """Create source snippets for API responses."""

    snippets: list[dict[str, str]] = []
    for chunk in chunks:
        source = str(chunk.metadata.get("filename", "unknown"))
        page = chunk.metadata.get("page_number")
        if page:
            source = f"{source} page {page}"
        snippets.append(
            {
                "source": source,
                "text": chunk.text[:max_chars].strip(),
            }
        )
    return snippets


def safe_llm_call(client: OpenRouterClient, messages: list[dict[str, str]]) -> tuple[str | None, str | None]:
    """Call the LLM and return either content or a readable error."""

    try:
        return client.chat(messages), None
    except OpenRouterError as exc:
        return None, str(exc)
