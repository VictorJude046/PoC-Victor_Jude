"""Chart extraction and generation service for uploaded financial documents."""

from __future__ import annotations

import re
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd


@dataclass
class ChartBuildResult:
    """Result produced by the chart builder."""

    response: str
    chart: dict[str, Any] | None


def build_chart_from_files(files: list[object], prompt: str) -> ChartBuildResult:
    """Build a chart payload from uploaded chat files without hallucinating data."""

    frames = _load_frames(files)
    if not frames:
        return ChartBuildResult(
            response=(
                "I could not find reliable structured data for a chart. "
                "Upload a CSV or a PDF containing extractable tables."
            ),
            chart=None,
        )

    for frame, source_file, extraction_method in frames:
        prepared = _prepare_dataframe(frame)
        if prepared.empty:
            continue
        payload = _select_chart(prepared, source_file, extraction_method, prompt)
        if payload:
            return ChartBuildResult(
                response="Here is a chart generated from structured data in your uploaded documents.",
                chart=payload,
            )

    preview_frame, source_file, extraction_method = frames[0]
    preview = _prepare_dataframe(preview_frame).head(20)
    if not preview.empty:
        return ChartBuildResult(
            response=(
                "I found structured data, but not enough reliable axes for a chart. "
                "Here is a table preview instead."
            ),
            chart={
                "chart_type": "table",
                "title": f"Structured Data Preview - {source_file}",
                "x_axis": None,
                "y_axis": None,
                "data": _records(preview),
                "insight": "The uploaded data was parsed successfully, but chart axes were ambiguous.",
                "source_files": [source_file],
                "extraction_method": extraction_method,
            },
        )

    return ChartBuildResult(
        response=(
            "I could not find reliable structured data for a chart. "
            "Try uploading a CSV or a PDF that contains tables."
        ),
        chart=None,
    )


def _load_frames(files: list[object]) -> list[tuple[pd.DataFrame, str, str]]:
    """Load chartable dataframes from uploaded files."""

    frames: list[tuple[pd.DataFrame, str, str]] = []
    for uploaded in files:
        filename = str(getattr(uploaded, "filename", ""))
        path = Path(str(getattr(uploaded, "path", "")))
        if not path.exists():
            continue
        suffix = path.suffix.lower()
        if suffix == ".csv":
            try:
                frames.append((pd.read_csv(path), filename, "csv"))
            except Exception:
                continue
        elif suffix == ".pdf":
            frames.extend(_load_pdf_frames(path, filename))
    return frames


def _load_pdf_frames(path: Path, filename: str) -> list[tuple[pd.DataFrame, str, str]]:
    """Extract tables or conservative numeric label-value pairs from a PDF."""

    frames: list[tuple[pd.DataFrame, str, str]] = []
    try:
        import pdfplumber
    except ImportError:
        return frames

    text_parts: list[str] = []
    try:
        with pdfplumber.open(path) as pdf:
            for page in pdf.pages:
                for table in page.extract_tables() or []:
                    frame = _table_to_dataframe(table)
                    if frame is not None and not frame.empty:
                        frames.append((frame, filename, "pdf_table"))
                text = page.extract_text() or ""
                if text:
                    text_parts.append(text)
    except Exception:
        return frames

    if frames:
        return frames

    numeric_frame = _numeric_pairs_to_dataframe("\n".join(text_parts))
    if numeric_frame is not None and not numeric_frame.empty:
        frames.append((numeric_frame, filename, "pdf_numeric_text"))
    return frames


def _table_to_dataframe(table: list[list[Any]]) -> pd.DataFrame | None:
    """Convert a pdfplumber table into a dataframe."""

    rows = [[_clean_cell(cell) for cell in row] for row in table if row and any(row)]
    if len(rows) < 2:
        return None
    header = rows[0]
    if len(set(header)) != len(header) or any(not value for value in header):
        header = [f"Column {index + 1}" for index in range(len(rows[0]))]
        data_rows = rows
    else:
        data_rows = rows[1:]
    return pd.DataFrame(data_rows, columns=header)


def _numeric_pairs_to_dataframe(text: str) -> pd.DataFrame | None:
    """Extract conservative label-value numeric pairs from PDF prose."""

    rows: list[dict[str, Any]] = []
    pattern = re.compile(
        r"(?P<label>[A-Za-z][A-Za-z0-9 &/_-]{2,45})\s*[:\-]\s*\$?(?P<value>-?\d[\d,]*(?:\.\d+)?)"
    )
    for match in pattern.finditer(text):
        label = " ".join(match.group("label").split())
        value = _to_number(match.group("value"))
        if value is not None:
            rows.append({"Metric": label, "Value": value})
    if len(rows) < 2:
        return None
    return pd.DataFrame(rows[:30])


def _prepare_dataframe(frame: pd.DataFrame) -> pd.DataFrame:
    """Clean object columns and convert numeric-like values."""

    cleaned = frame.copy()
    cleaned = cleaned.dropna(how="all").dropna(axis=1, how="all")
    cleaned.columns = [str(column).strip() or f"Column {index + 1}" for index, column in enumerate(cleaned.columns)]
    for column in cleaned.columns:
        if cleaned[column].dtype == object:
            cleaned[column] = cleaned[column].map(lambda value: _clean_cell(value))
            numeric = cleaned[column].map(_to_number)
            if numeric.notna().mean() >= 0.65:
                cleaned[column] = numeric
    return cleaned


def _select_chart(
    frame: pd.DataFrame,
    source_file: str,
    extraction_method: str,
    prompt: str,
) -> dict[str, Any] | None:
    """Choose a chart type and axes from a dataframe and user prompt."""

    numeric_columns = [column for column in frame.columns if pd.api.types.is_numeric_dtype(frame[column])]
    if not numeric_columns:
        return _table_payload(frame, source_file, extraction_method, "No numeric columns were detected.")

    date_columns = _detect_date_columns(frame)
    category_columns = [
        column
        for column in frame.columns
        if column not in numeric_columns and column not in date_columns
    ]
    prompt_lower = prompt.lower()
    y_axis = _choose_numeric_column(numeric_columns, prompt_lower)

    if "pie" in prompt_lower and category_columns:
        grouped = _group_for_category(frame, category_columns[0], y_axis)
        return _chart_payload(
            "pie",
            f"{y_axis} Share by {category_columns[0]}",
            category_columns[0],
            y_axis,
            grouped,
            source_file,
            extraction_method,
        )

    if date_columns and any(term in prompt_lower for term in ("trend", "line", "over time", "revenue", "profit", "expense", "chart", "plot")):
        chart_frame = frame[[date_columns[0], y_axis]].dropna().sort_values(date_columns[0])
        return _chart_payload(
            "line",
            f"{y_axis} Trend",
            date_columns[0],
            y_axis,
            chart_frame,
            source_file,
            extraction_method,
        )

    if category_columns:
        grouped = _group_for_category(frame, category_columns[0], y_axis)
        chart_type = "bar"
        return _chart_payload(
            chart_type,
            f"{y_axis} by {category_columns[0]}",
            category_columns[0],
            y_axis,
            grouped,
            source_file,
            extraction_method,
        )

    chart_frame = frame[[y_axis]].dropna().reset_index().rename(columns={"index": "Row"})
    if len(chart_frame) >= 2:
        return _chart_payload(
            "line",
            f"{y_axis} by Row",
            "Row",
            y_axis,
            chart_frame,
            source_file,
            extraction_method,
        )
    return _table_payload(frame, source_file, extraction_method, "Only one numeric data point was available.")


def _choose_numeric_column(numeric_columns: list[str], prompt: str) -> str:
    """Choose a numeric column based on prompt hints."""

    for hint in ("revenue", "profit", "expense", "cost", "sales", "income", "margin"):
        if hint in prompt:
            for column in numeric_columns:
                if hint in str(column).lower():
                    return column
    return numeric_columns[0]


def _detect_date_columns(frame: pd.DataFrame) -> list[str]:
    """Detect date-like columns."""

    date_columns: list[str] = []
    for column in frame.columns:
        if pd.api.types.is_numeric_dtype(frame[column]):
            continue
        sample = frame[column].dropna().astype(str).head(25)
        if sample.empty or not _looks_date_like(str(column), sample):
            continue
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            parsed = pd.to_datetime(frame[column], errors="coerce")
        if parsed.notna().mean() >= 0.7:
            frame[column] = parsed.dt.strftime("%Y-%m-%d")
            date_columns.append(column)
    return date_columns


def _looks_date_like(column: str, sample: pd.Series) -> bool:
    """Return whether a column name or sample values look date-like."""

    if any(term in column.lower() for term in ("date", "month", "year", "period", "quarter")):
        return True
    values = " ".join(sample.astype(str).head(5).tolist())
    return bool(any(separator in values for separator in ("-", "/", ":")) or re.search(r"\b20\d{2}\b", values))


def _group_for_category(frame: pd.DataFrame, category: str, value: str) -> pd.DataFrame:
    """Aggregate a numeric column by a category column."""

    grouped = (
        frame[[category, value]]
        .dropna()
        .groupby(category, as_index=False)[value]
        .sum()
        .sort_values(value, ascending=False)
        .head(20)
    )
    return grouped


def _chart_payload(
    chart_type: str,
    title: str,
    x_axis: str,
    y_axis: str,
    frame: pd.DataFrame,
    source_file: str,
    extraction_method: str,
) -> dict[str, Any]:
    """Create a serializable chart payload."""

    return {
        "chart_type": chart_type,
        "title": title,
        "x_axis": x_axis,
        "y_axis": y_axis,
        "data": _records(frame),
        "insight": _basic_insight(frame, x_axis, y_axis, chart_type),
        "source_files": [source_file],
        "extraction_method": extraction_method,
    }


def _table_payload(
    frame: pd.DataFrame,
    source_file: str,
    extraction_method: str,
    insight: str,
) -> dict[str, Any]:
    """Create a table preview payload."""

    return {
        "chart_type": "table",
        "title": f"Data Preview - {source_file}",
        "x_axis": None,
        "y_axis": None,
        "data": _records(frame.head(20)),
        "insight": insight,
        "source_files": [source_file],
        "extraction_method": extraction_method,
    }


def _basic_insight(frame: pd.DataFrame, x_axis: str, y_axis: str, chart_type: str) -> str:
    """Generate a factual, non-LLM insight from chart data."""

    if frame.empty or y_axis not in frame:
        return "The chart is based on extracted structured values."
    values = pd.to_numeric(frame[y_axis], errors="coerce").dropna()
    if values.empty:
        return "The chart is based on extracted structured values."
    if chart_type == "line" and len(values) >= 2:
        direction = "increased" if values.iloc[-1] > values.iloc[0] else "decreased"
        return f"{y_axis} {direction} from {values.iloc[0]:,.2f} to {values.iloc[-1]:,.2f} across the plotted records."
    top_index = values.idxmax()
    top_label = frame.loc[top_index, x_axis] if x_axis in frame else "the top category"
    return f"The highest {y_axis} value is {values.max():,.2f}, associated with {top_label}."


def _records(frame: pd.DataFrame) -> list[dict[str, Any]]:
    """Return JSON-safe dataframe records."""

    safe = frame.copy()
    safe = safe.where(pd.notnull(safe), None)
    return safe.to_dict(orient="records")


def _clean_cell(value: Any) -> str:
    """Normalize table cell text."""

    if value is None:
        return ""
    return " ".join(str(value).replace("\n", " ").split()).strip()


def _to_number(value: Any) -> float | None:
    """Convert a numeric-looking value to float."""

    if value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    text = str(value).strip()
    if not text:
        return None
    text = text.replace("$", "").replace(",", "").replace("%", "")
    text = text.replace("(", "-").replace(")", "")
    try:
        return float(text)
    except ValueError:
        return None
