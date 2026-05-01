"""CSV loading and statistics utilities."""

from __future__ import annotations

import re
import warnings
from pathlib import Path
from typing import Any

from app.ingestion.document_processor import RawDocument, safe_relative_path


def _detect_date_columns(df: "pd.DataFrame") -> list[str]:
    """Best-effort date column detection."""

    import pandas as pd

    date_columns: list[str] = []
    for column in df.columns:
        sample = df[column].dropna().astype(str).head(25)
        if sample.empty:
            continue
        if not _looks_date_like(str(column), sample):
            continue
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            parsed = pd.to_datetime(sample, errors="coerce", utc=False)
        if parsed.notna().mean() >= 0.7:
            date_columns.append(str(column))
    return date_columns


def _looks_date_like(column: str, sample: "pd.Series") -> bool:
    """Return whether a column name or sample values look date-like."""

    if any(term in column.lower() for term in ("date", "month", "year", "period", "quarter")):
        return True
    values = " ".join(sample.astype(str).head(5).tolist())
    return bool(any(separator in values for separator in ("-", "/", ":")) or re.search(r"\b20\d{2}\b", values))


def _csv_statistics(df: "pd.DataFrame") -> dict[str, Any]:
    """Generate basic CSV statistics for financial analysis."""

    numeric_summary = df.describe(include="number").fillna("").to_dict()
    return {
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "column_names": [str(column) for column in df.columns],
        "missing_values": {str(k): int(v) for k, v in df.isna().sum().to_dict().items()},
        "numeric_summary": numeric_summary,
        "date_columns": _detect_date_columns(df),
    }


def _csv_to_analysis_text(filename: str, stats: dict[str, Any], sample_rows: str) -> str:
    """Create a compact text representation of CSV facts and sample rows."""

    return (
        f"CSV file: {filename}\n"
        f"Rows: {stats['rows']}\n"
        f"Columns: {stats['columns']}\n"
        f"Column names: {', '.join(stats['column_names'])}\n"
        f"Missing values by column: {stats['missing_values']}\n"
        f"Detected date columns: {stats['date_columns']}\n"
        f"Numeric summary: {stats['numeric_summary']}\n\n"
        f"Sample rows:\n{sample_rows}"
    )


def load_csv_file(csv_path: Path, extra_metadata: dict[str, Any] | None = None) -> list[RawDocument]:
    """Load one CSV file and convert statistics plus samples into text documents."""

    extra_metadata = extra_metadata or {}
    try:
        import pandas as pd
    except ImportError as exc:
        raise RuntimeError("Pandas is required for CSV ingestion. Install pandas.") from exc

    try:
        df = pd.read_csv(csv_path)
        stats = _csv_statistics(df)
        sample_rows = df.head(20).to_csv(index=False)
        return [
            RawDocument(
                text=_csv_to_analysis_text(csv_path.name, stats, sample_rows),
                metadata={
                    **extra_metadata,
                    "source_type": "csv",
                    "filename": csv_path.name,
                    "path": safe_relative_path(csv_path),
                    "rows": stats["rows"],
                    "columns": stats["columns"],
                    "date_columns": ", ".join(stats["date_columns"]),
                },
            )
        ]
    except Exception as exc:
        return [
            RawDocument(
                text="",
                metadata={
                    **extra_metadata,
                    "source_type": "csv",
                    "filename": csv_path.name,
                    "path": safe_relative_path(csv_path),
                    "error": f"Failed to load CSV: {exc}",
                },
            )
        ]


def load_csv_documents(csv_dir: Path) -> list[RawDocument]:
    """Load CSV files and convert statistics plus samples into text documents."""

    documents: list[RawDocument] = []
    if not csv_dir.exists():
        return documents

    for csv_path in sorted(csv_dir.glob("*.csv")):
        documents.extend(load_csv_file(csv_path))
    return documents
