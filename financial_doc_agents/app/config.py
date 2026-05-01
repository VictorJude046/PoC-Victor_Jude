"""Application configuration loaded from environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv


PROJECT_ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class Settings:
    """Runtime settings for the PoC application."""

    openrouter_api_key: str | None
    openrouter_model: str
    openrouter_api_url: str
    openrouter_temperature: float
    openrouter_max_tokens: int
    data_dir: Path
    pdf_dir: Path
    csv_dir: Path
    upload_dir: Path
    vector_db_dir: Path
    chunk_size: int
    chunk_overlap: int
    retrieval_top_k: int
    max_prompt_context_chars: int
    global_context_chunk_limit: int


def _get_int_env(name: str, default: int) -> int:
    """Read a positive integer environment variable with a safe fallback."""

    value = os.getenv(name)
    if not value:
        return default
    try:
        parsed = int(value)
    except ValueError:
        return default
    return parsed if parsed > 0 else default


def _get_float_env(name: str, default: float) -> float:
    """Read a float environment variable with a safe fallback."""

    value = os.getenv(name)
    if not value:
        return default
    try:
        return float(value)
    except ValueError:
        return default


def get_settings() -> Settings:
    """Load settings from .env and process environment variables."""

    load_dotenv(PROJECT_ROOT / ".env")
    data_dir = PROJECT_ROOT / "data"
    return Settings(
        openrouter_api_key=os.getenv("OPENROUTER_API_KEY") or None,
        openrouter_model=os.getenv("OPENROUTER_MODEL", "openai/gpt-4o-mini"),
        openrouter_api_url=os.getenv(
            "OPENROUTER_API_URL",
            "https://openrouter.ai/api/v1/chat/completions",
        ),
        openrouter_temperature=_get_float_env("OPENROUTER_TEMPERATURE", 0.2),
        openrouter_max_tokens=_get_int_env("OPENROUTER_MAX_TOKENS", 900),
        data_dir=data_dir,
        pdf_dir=data_dir / "pdf",
        csv_dir=data_dir / "csv",
        upload_dir=data_dir / "uploads",
        vector_db_dir=PROJECT_ROOT / "vector_db",
        chunk_size=_get_int_env("DOCUMENT_CHUNK_SIZE", 800),
        chunk_overlap=_get_int_env("DOCUMENT_CHUNK_OVERLAP", 120),
        retrieval_top_k=_get_int_env("RETRIEVAL_TOP_K", 4),
        max_prompt_context_chars=_get_int_env("MAX_PROMPT_CONTEXT_CHARS", 4000),
        global_context_chunk_limit=_get_int_env("GLOBAL_CONTEXT_CHUNK_LIMIT", 12),
    )
