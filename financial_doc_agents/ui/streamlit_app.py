"""Production-style Streamlit frontend for the financial document chatbot."""

from __future__ import annotations

import html
import os
import re
from string import Template
from textwrap import dedent
from typing import Any, Literal

import pandas as pd
import plotly.express as px
import requests
import streamlit as st


API_URL = os.getenv("FINANCIAL_DOC_AGENTS_API_URL", "http://localhost:8000")
RequestMethod = Literal["GET", "POST", "DELETE"]

PROMPT_GROUPS = {
    "Analysis": ["Summarize document", "Key insights"],
    "Visualization": ["Generate revenue chart", "Plot trends", "Show a bar chart by department"],
    "Risks": ["What risks exist?", "What anomalies are present?"],
}
PDF_PROMPT_GROUPS = {
    "Analysis": ["Summarize document", "Key insights"],
    "Visualization": ["Create a chart from this PDF", "Visualize the key metrics"],
    "Risks": ["Which risks are mentioned?", "What anomalies are present?"],
}
CSV_PROMPT_GROUPS = {
    "Analysis": ["Key insights", "Which department is underperforming?"],
    "Visualization": ["Generate revenue chart", "Plot trends", "Show expenses by department"],
    "Risks": ["What anomalies are present?", "Which metrics need attention?"],
}
MIXED_PROMPT_GROUPS = {
    "Analysis": ["Summarize all uploaded documents", "Compare narrative and data"],
    "Visualization": ["Create a dashboard from my files", "Visualize the key financial metrics"],
    "Risks": ["What risks and trends appear across all files?", "What anomalies are present?"],
}


def render_html(markup: str) -> None:
    """Render a small HTML fragment without Markdown escaping it."""

    cleaned = dedent(markup).strip()
    if hasattr(st, "html"):
        st.html(cleaned)
    else:
        st.markdown(cleaned, unsafe_allow_html=True)


def api_request(
    method: RequestMethod,
    path: str,
    *,
    payload: dict[str, Any] | None = None,
    timeout: int = 120,
) -> dict[str, Any]:
    """Call the FastAPI backend and return JSON."""

    url = f"{API_URL}{path}"
    try:
        if method == "GET":
            response = requests.get(url, timeout=timeout)
        elif method == "POST":
            response = requests.post(url, json=payload or {}, timeout=timeout)
        else:
            response = requests.delete(url, timeout=timeout)
        response.raise_for_status()
        return response.json()
    except requests.ConnectionError as exc:
        raise RuntimeError("Backend is not running. Start FastAPI with: uvicorn app.main:app --reload") from exc
    except requests.HTTPError as exc:
        raise RuntimeError(_extract_error_detail(exc.response)) from exc
    except requests.RequestException as exc:
        raise RuntimeError(f"Backend request failed: {exc}") from exc


def _extract_error_detail(response: requests.Response | None) -> str:
    """Extract a readable FastAPI error message."""

    if response is None:
        return "Request failed."
    try:
        payload = response.json()
    except ValueError:
        return response.text or "Request failed."
    return str(payload.get("detail", payload))


def create_new_chat() -> str | None:
    """Create a new chat and make it active."""

    try:
        created = api_request("POST", "/new-chat", timeout=30)
    except RuntimeError as exc:
        st.error(str(exc))
        return None
    chat_id = str(created["chat_id"])
    st.session_state.active_chat_id = chat_id
    st.session_state.show_prompts = True
    return chat_id


def load_chats() -> list[dict[str, Any]]:
    """Load chat sessions from the backend."""

    try:
        chats = api_request("GET", "/chats", timeout=30).get("chats", [])
    except RuntimeError as exc:
        st.session_state.backend_error = str(exc)
        st.session_state.chats = []
        return []
    st.session_state.backend_error = None
    st.session_state.chats = chats
    return chats


def ensure_active_chat() -> tuple[str | None, list[dict[str, Any]]]:
    """Ensure the UI has an active chat session."""

    chats = load_chats()
    if st.session_state.get("backend_error"):
        return None, chats

    active_chat_id = st.session_state.get("active_chat_id")
    chat_ids = {chat["chat_id"] for chat in chats}
    if not chats:
        active_chat_id = create_new_chat()
        chats = load_chats() if active_chat_id else []
    elif active_chat_id not in chat_ids:
        active_chat_id = chats[0]["chat_id"]
        st.session_state.active_chat_id = active_chat_id
    return active_chat_id, chats


def get_active_chat(chats: list[dict[str, Any]], chat_id: str | None) -> dict[str, Any] | None:
    """Return the active chat from a chat list."""

    return next((chat for chat in chats if chat["chat_id"] == chat_id), None)


def delete_active_chat(chat_id: str) -> None:
    """Delete a chat and select another chat afterwards."""

    try:
        api_request("DELETE", f"/chat/{chat_id}", timeout=30)
    except RuntimeError as exc:
        st.error(str(exc))
        return

    st.session_state.pop("active_chat_id", None)
    chats = load_chats()
    if chats:
        st.session_state.active_chat_id = chats[0]["chat_id"]
    else:
        create_new_chat()


def upload_files(chat_id: str, uploaded_files: list[Any]) -> None:
    """Upload all selected files to the active chat."""

    for uploaded_file in uploaded_files:
        files = {
            "file": (
                uploaded_file.name,
                uploaded_file.getvalue(),
                uploaded_file.type or "application/octet-stream",
            )
        }
        try:
            response = requests.post(
                f"{API_URL}/upload",
                data={"chat_id": chat_id},
                files=files,
                timeout=180,
            )
            response.raise_for_status()
        except requests.ConnectionError as exc:
            raise RuntimeError("Backend is not running. Start FastAPI before uploading files.") from exc
        except requests.HTTPError as exc:
            raise RuntimeError(f"{uploaded_file.name}: {_extract_error_detail(exc.response)}") from exc
        except requests.RequestException as exc:
            raise RuntimeError(f"{uploaded_file.name}: upload failed: {exc}") from exc


def route_mode(message: str) -> str | None:
    """Infer a preferred route while keeping backend routing compatible."""

    text = message.lower()
    if any(term in text for term in ("chart", "graph", "plot", "visualize", "dashboard", "trend")):
        return "chart"
    if any(term in text for term in ("summarize", "summary", "overview")):
        return "summary"
    if any(term in text for term in ("mcq", "multiple choice", "quiz")):
        return "mcq"
    if any(term in text for term in ("insight", "risk", "anomaly", "analytics")):
        return "analytics"
    return None


def send_message(chat_id: str, message: str) -> dict[str, Any]:
    """Send one user message to the backend."""

    return api_request(
        "POST",
        "/chat",
        payload={"chat_id": chat_id, "message": message, "mode": route_mode(message)},
        timeout=180,
    )


def format_chat_title(chat: dict[str, Any]) -> str:
    """Return a short readable chat title."""

    title = str(chat.get("title") or "New Chat").strip()
    if title.startswith("Chat "):
        title = "New Chat"
    title = " ".join(title.split())
    return title if len(title) <= 30 else f"{title[:27]}..."


def format_timestamp(value: str | None) -> str:
    """Return HH:MM from an ISO timestamp."""

    if not value:
        return ""
    match = re.search(r"T(\d{2}:\d{2})", value)
    return match.group(1) if match else value[:16]


def agent_label(agent: str | None) -> str:
    """Return a readable agent label."""

    labels = {
        "qa": "QA Agent",
        "summary": "Summary Agent",
        "mcq": "MCQ Agent",
        "analytics": "Analytics Agent",
        "chart": "Chart Agent",
    }
    return labels.get((agent or "").lower(), "Assistant")


def get_prompt_groups(chat: dict[str, Any] | None) -> dict[str, list[str]]:
    """Return grouped prompts based on uploaded file types."""

    if not chat:
        return PROMPT_GROUPS
    filenames = [str(file.get("filename", "")).lower() for file in chat.get("uploaded_files", [])]
    has_pdf = any(name.endswith(".pdf") for name in filenames)
    has_csv = any(name.endswith(".csv") for name in filenames)
    if has_pdf and has_csv:
        return MIXED_PROMPT_GROUPS
    if has_pdf:
        return PDF_PROMPT_GROUPS
    if has_csv:
        return CSV_PROMPT_GROUPS
    return PROMPT_GROUPS


def response_to_html(content: str) -> str:
    """Convert plain response text into safe readable HTML."""

    escaped = html.escape(content)
    lines = escaped.splitlines()
    output: list[str] = []
    in_list = False
    for line in lines:
        stripped = line.strip()
        if not stripped:
            if in_list:
                output.append("</ul>")
                in_list = False
            continue
        if re.match(r"^(Summary|Key Insights|Trends|Risks|Recommendations|Sources|MCQs):?$", stripped, re.I):
            if in_list:
                output.append("</ul>")
                in_list = False
            output.append(f"<h4>{stripped.rstrip(':')}</h4>")
        elif stripped.startswith(("- ", "* ")):
            if not in_list:
                output.append("<ul>")
                in_list = True
            output.append(f"<li>{stripped[2:]}</li>")
        else:
            if in_list:
                output.append("</ul>")
                in_list = False
            output.append(f"<p>{stripped}</p>")
    if in_list:
        output.append("</ul>")
    return "\n".join(output)


def render_css(theme: str) -> None:
    """Inject the production UI stylesheet."""

    if theme == "dark":
        tokens = {
            "app_bg": "linear-gradient(135deg, #020617 0%, #06111F 46%, #0B1F33 100%)",
            "sidebar_bg": "#06111F",
            "card_bg": "#0B1628",
            "soft_bg": "#102A43",
            "primary": "#2563EB",
            "primary_hover": "#06B6D4",
            "text": "#F9FAFB",
            "muted": "#CBD5E1",
            "border": "rgba(255,255,255,0.14)",
            "assistant": "#102A43",
            "success_bg": "rgba(16, 185, 129, 0.16)",
            "success_text": "#6EE7B7",
            "shadow": "0 22px 55px rgba(0,0,0,0.36)",
            "button_bg": "#102A43",
            "uploader_bg": "#06111F",
            "chart_bg": "#0B1628",
            "chart_text": "#F9FAFB",
        }
    else:
        tokens = {
            "app_bg": "#F8FAFC",
            "sidebar_bg": "#FFFFFF",
            "card_bg": "#FFFFFF",
            "soft_bg": "#F8FAFC",
            "primary": "#2563EB",
            "primary_hover": "#1D4ED8",
            "text": "#1F2937",
            "muted": "#4B5563",
            "border": "#E5E7EB",
            "assistant": "#F3F4F6",
            "success_bg": "#ECFDF5",
            "success_text": "#047857",
            "shadow": "0 18px 45px rgba(15,23,42,0.10)",
            "button_bg": "#FFFFFF",
            "uploader_bg": "#F8FAFC",
            "chart_bg": "#FFFFFF",
            "chart_text": "#1F2937",
        }

    css = Template(
        """
        <style>
        :root {
            --app-bg: $app_bg;
            --sidebar-bg: $sidebar_bg;
            --card-bg: $card_bg;
            --soft-bg: $soft_bg;
            --primary: $primary;
            --primary-hover: $primary_hover;
            --text: $text;
            --muted: $muted;
            --border: $border;
            --assistant: $assistant;
            --success-bg: $success_bg;
            --success-text: $success_text;
            --button-bg: $button_bg;
            --uploader-bg: $uploader_bg;
            --chart-bg: $chart_bg;
            --chart-text: $chart_text;
            --shadow: $shadow;
        }
        .stApp { background: var(--app-bg); color: var(--text); }
        .stApp, .stApp p, .stApp label, .stApp span, .stMarkdown, .stText { color: var(--text); }
        header[data-testid="stHeader"], [data-testid="stBottomBlockContainer"] {
            background: transparent !important;
        }
        #MainMenu, footer { visibility: hidden; }
        .block-container {
            max-width: 1440px;
            padding: 1.4rem 2rem 5.7rem;
        }
        [data-testid="stSidebar"] {
            background: var(--sidebar-bg);
            border-right: 1px solid var(--border);
        }
        .stButton > button {
            border-radius: 16px;
            border: 1px solid var(--border);
            background: var(--button-bg);
            color: var(--text);
            min-height: 2.45rem;
            transition: all 160ms ease;
        }
        .stButton > button:hover {
            border-color: var(--primary);
            color: var(--primary-hover);
            transform: translateY(-1px);
            box-shadow: 0 10px 20px rgba(37, 99, 235, 0.14);
        }
        [data-testid="stFileUploader"] {
            border: 1px dashed rgba(37, 99, 235, 0.38);
            border-radius: 20px;
            padding: 1rem;
            background: var(--uploader-bg);
        }
        [data-testid="stFileUploader"] section {
            border-radius: 18px;
            background: var(--card-bg);
            border-color: var(--border);
        }
        [data-testid="stFileUploader"] section *,
        [data-testid="stFileUploader"] small {
            color: var(--text) !important;
        }
        [data-testid="stFileUploader"] button,
        [data-testid="baseButton-secondary"] {
            background: var(--button-bg) !important;
            color: var(--text) !important;
            border: 1px solid var(--border) !important;
            border-radius: 14px !important;
        }
        [data-testid="stChatInput"],
        [data-testid="stChatInput"] form,
        [data-testid="stChatInput"] > div,
        [data-testid="stChatInput"] section {
            background: transparent !important;
            border: 0 !important;
            box-shadow: none !important;
        }
        [data-testid="stChatInput"] textarea,
        [data-testid="stChatInput"] [data-baseweb="textarea"],
        [data-testid="stChatInput"] [data-baseweb="textarea"] > div {
            background: var(--card-bg) !important;
            color: var(--text) !important;
            border: 1px solid var(--border) !important;
            border-radius: 22px !important;
            min-height: 3.3rem !important;
        }
        [data-testid="stChatInput"] textarea::placeholder {
            color: var(--muted) !important;
        }
        [data-testid="stChatInput"] button {
            background: var(--primary) !important;
            color: #F9FAFB !important;
            border-radius: 16px !important;
        }
        .hero-card, .flow-card, .prompt-card, .chat-card, .empty-card, .chart-card {
            background: var(--card-bg);
            border: 1px solid var(--border);
            border-radius: 24px;
            box-shadow: var(--shadow);
        }
        .hero-card {
            padding: 2rem;
            margin-bottom: 1rem;
        }
        .hero-kicker {
            color: var(--primary-hover);
            font-weight: 800;
            font-size: 0.78rem;
            letter-spacing: 0.08em;
            text-transform: uppercase;
            margin-bottom: 0.55rem;
        }
        .hero-title {
            color: var(--text);
            font-size: 2.35rem;
            line-height: 1.05;
            font-weight: 850;
            letter-spacing: 0;
            margin: 0;
        }
        .hero-subtitle {
            color: var(--muted);
            font-size: 1.02rem;
            margin-top: 0.75rem;
            max-width: 760px;
        }
        .flow-row {
            display: flex;
            gap: 0.6rem;
            flex-wrap: wrap;
            margin-top: 1.2rem;
        }
        .flow-pill {
            border: 1px solid var(--border);
            background: var(--soft-bg);
            color: var(--muted);
            border-radius: 999px;
            padding: 0.38rem 0.7rem;
            font-size: 0.84rem;
            font-weight: 700;
        }
        .flow-card {
            padding: 1rem;
            margin: 1rem 0;
        }
        .section-title {
            color: var(--text);
            font-size: 1.05rem;
            font-weight: 820;
            margin-bottom: 0.25rem;
        }
        .section-copy {
            color: var(--muted);
            font-size: 0.92rem;
            margin-bottom: 0.8rem;
        }
        .prompt-card {
            padding: 1rem;
            margin: 1rem 0;
        }
        .prompt-group-title {
            color: var(--text);
            font-size: 0.9rem;
            font-weight: 820;
            margin-bottom: 0.45rem;
        }
        .chat-card {
            padding: 1rem;
            margin: 1rem 0;
        }
        .message-row {
            display: flex;
            margin: 0.9rem 0;
        }
        .message-row.user { justify-content: flex-end; }
        .message-row.assistant { justify-content: flex-start; }
        .chat-bubble {
            max-width: 78%;
            border-radius: 22px;
            padding: 0.85rem 0.95rem;
            line-height: 1.5;
            box-shadow: 0 8px 26px rgba(15,23,42,0.08);
            overflow-wrap: anywhere;
        }
        .user-bubble {
            background: linear-gradient(135deg, #2563EB, #06B6D4);
            color: #F9FAFB;
            border-bottom-right-radius: 12px;
        }
        .assistant-bubble {
            background: var(--assistant);
            color: var(--text);
            border: 1px solid var(--border);
            border-bottom-left-radius: 12px;
        }
        .user-bubble *, .user-bubble .message-body { color: #F9FAFB !important; }
        .assistant-bubble *, .assistant-bubble p, .assistant-bubble li { color: var(--text) !important; }
        .agent-badge {
            color: var(--primary-hover) !important;
            background: rgba(37, 99, 235, 0.10);
            border: 1px solid rgba(37, 99, 235, 0.20);
            border-radius: 999px;
            padding: 0.15rem 0.45rem;
            font-size: 0.72rem;
            font-weight: 800;
        }
        .message-meta {
            display: flex;
            align-items: center;
            gap: 0.45rem;
            margin-bottom: 0.35rem;
            font-size: 0.75rem;
            font-weight: 760;
            opacity: 0.88;
        }
        .empty-card {
            padding: 1.5rem;
            text-align: center;
            margin: 1rem 0;
        }
        .empty-icon {
            width: 2.6rem;
            height: 2.6rem;
            border-radius: 18px;
            background: linear-gradient(135deg, #2563EB, #06B6D4);
            color: #F9FAFB;
            display: inline-flex;
            align-items: center;
            justify-content: center;
            font-weight: 900;
            margin-bottom: 0.75rem;
        }
        .empty-title {
            color: var(--text);
            font-weight: 850;
            font-size: 1.25rem;
            margin-bottom: 0.35rem;
        }
        .empty-copy {
            color: var(--muted);
            max-width: 560px;
            margin: 0 auto 0.8rem;
        }
        .example-chip, .file-chip, .sidebar-file-chip, .source-chip {
            display: inline-flex;
            border-radius: 999px;
            padding: 0.3rem 0.65rem;
            border: 1px solid var(--border);
            background: var(--soft-bg);
            color: var(--text);
            font-size: 0.8rem;
            font-weight: 700;
            margin: 0.18rem;
        }
        .file-chip {
            background: var(--success-bg);
            color: var(--success-text);
            border-color: rgba(16, 185, 129, 0.24);
        }
        .sidebar-brand {
            border: 1px solid var(--border);
            border-radius: 22px;
            padding: 1rem;
            background: linear-gradient(180deg, var(--card-bg), var(--soft-bg));
            margin-bottom: 1rem;
        }
        .brand-mark {
            width: 2rem;
            height: 2rem;
            border-radius: 14px;
            display: inline-flex;
            align-items: center;
            justify-content: center;
            background: linear-gradient(135deg, #2563EB, #06B6D4);
            color: #F9FAFB;
            font-weight: 900;
            margin-right: 0.55rem;
        }
        .brand-title {
            display: inline-flex;
            align-items: center;
            font-weight: 860;
            color: var(--text);
        }
        .brand-caption {
            color: var(--muted);
            font-size: 0.82rem;
            margin-top: 0.45rem;
        }
        .side-label {
            color: var(--muted);
            font-size: 0.75rem;
            font-weight: 820;
            letter-spacing: 0.05em;
            text-transform: uppercase;
            margin: 1rem 0 0.35rem;
        }
        .active-chat-card {
            border-left: 4px solid var(--primary);
            border-radius: 16px;
            background: rgba(37, 99, 235, 0.10);
            padding: 0.65rem 0.75rem;
            margin: 0.6rem 0;
            color: var(--text);
            font-weight: 820;
        }
        .sidebar-file-chip {
            display: flex;
            width: 100%;
            justify-content: space-between;
            margin: 0.25rem 0;
        }
        .chart-card {
            background: var(--chart-bg);
            color: var(--chart-text);
            padding: 1.1rem;
            min-height: 500px;
            position: sticky;
            top: 1rem;
        }
        .chart-heading {
            color: var(--chart-text);
            font-size: 1.08rem;
            font-weight: 860;
            margin-bottom: 0.25rem;
        }
        .chart-copy {
            color: var(--muted);
            font-size: 0.9rem;
            margin-bottom: 0.85rem;
        }
        .chart-empty-inner {
            border: 1px dashed rgba(37, 99, 235, 0.35);
            border-radius: 22px;
            background: linear-gradient(180deg, var(--uploader-bg), var(--soft-bg));
            min-height: 275px;
            padding: 1.2rem;
            display: flex;
            align-items: center;
            justify-content: center;
            text-align: center;
        }
        .chart-icon {
            width: 3rem;
            height: 3rem;
            border-radius: 20px;
            display: inline-flex;
            align-items: center;
            justify-content: center;
            background: linear-gradient(135deg, #2563EB, #06B6D4);
            color: #F9FAFB;
            font-weight: 900;
            margin-bottom: 0.8rem;
        }
        .chart-insight {
            border-radius: 18px;
            background: rgba(37, 99, 235, 0.10);
            border: 1px solid rgba(37, 99, 235, 0.20);
            padding: 0.75rem;
            margin-top: 0.8rem;
            color: var(--text);
        }
        @media (max-width: 900px) {
            .block-container { padding-left: 1rem; padding-right: 1rem; }
            .hero-title { font-size: 1.9rem; }
            .chat-bubble { max-width: 94%; }
            .chart-card { position: relative; top: 0; }
        }
        </style>
        """
    )
    st.markdown(dedent(css.substitute(tokens)).strip(), unsafe_allow_html=True)


def render_sidebar(chats: list[dict[str, Any]], active_chat: dict[str, Any] | None) -> None:
    """Render the left sidebar."""

    with st.sidebar:
        render_html(
            """
            <div class="sidebar-brand">
                <div class="brand-title"><span class="brand-mark">AI</span>Document Agent</div>
                <div class="brand-caption">Multi-chat financial document analysis.</div>
            </div>
            """
        )
        dark_mode = st.toggle(
            "Dark mode",
            value=st.session_state.get("theme", "light") == "dark",
            key="dark_mode_toggle",
        )
        next_theme = "dark" if dark_mode else "light"
        if next_theme != st.session_state.get("theme", "light"):
            st.session_state.theme = next_theme
            st.rerun()

        if st.button("New Chat", key="new_chat", use_container_width=True):
            if create_new_chat():
                st.rerun()

        render_html('<div class="side-label">Conversations</div>')
        if chats:
            chat_ids = [chat["chat_id"] for chat in chats]
            index = chat_ids.index(st.session_state.active_chat_id) if st.session_state.active_chat_id in chat_ids else 0
            selected_chat = st.radio(
                "Conversations",
                chat_ids,
                index=index,
                format_func=lambda chat_id: format_chat_title(next(chat for chat in chats if chat["chat_id"] == chat_id)),
                label_visibility="collapsed",
            )
            if selected_chat != st.session_state.get("active_chat_id"):
                st.session_state.active_chat_id = selected_chat
                st.session_state.show_prompts = True
                st.rerun()
        else:
            st.caption("No conversations yet.")

        if active_chat:
            render_html(f"<div class='active-chat-card'>{html.escape(format_chat_title(active_chat))}</div>")
            if st.button("Delete Active Chat", key="delete_chat", use_container_width=True):
                delete_active_chat(active_chat["chat_id"])
                st.rerun()

            render_html('<div class="side-label">Uploaded Files</div>')
            render_file_chips(active_chat.get("uploaded_files", []), sidebar=True)


def render_hero(active_chat: dict[str, Any]) -> None:
    """Render the top hero section for the guided flow."""

    file_count = len(active_chat.get("uploaded_files", []))
    message_count = len(active_chat.get("history", []))
    render_html(
        f"""
        <div class="hero-card">
            <div class="hero-kicker">Step 1 - Upload document</div>
            <h1 class="hero-title">Analyze your documents with AI</h1>
            <div class="hero-subtitle">Upload a PDF or CSV and get insights, charts, and answers instantly</div>
            <div class="flow-row">
                <span class="flow-pill">1. Upload document</span>
                <span class="flow-pill">2. Choose action</span>
                <span class="flow-pill">3. View chat and charts</span>
                <span class="flow-pill">{file_count} files</span>
                <span class="flow-pill">{message_count} messages</span>
            </div>
        </div>
        """
    )


def render_upload_area(chat_id: str, active_chat: dict[str, Any]) -> None:
    """Render upload CTA and file uploader."""

    render_html(
        """
        <div class="flow-card">
            <div class="section-title">Upload File</div>
            <div class="section-copy">Choose PDF or CSV files. Uploading unlocks tailored prompts and chart workflows.</div>
        </div>
        """
    )
    if st.session_state.get("upload_hint"):
        st.info("Select a CSV below, then click Upload File.")
        st.session_state.upload_hint = False

    uploaded_files = st.file_uploader(
        "Upload PDF or CSV files",
        type=["pdf", "csv"],
        accept_multiple_files=True,
        key=f"uploader_{chat_id}",
        label_visibility="collapsed",
    )
    upload_clicked = st.button(
        "Upload File",
        key=f"upload_file_{chat_id}",
        disabled=not uploaded_files,
        use_container_width=True,
    )

    if upload_clicked and uploaded_files:
        with st.spinner("Uploading, extracting, chunking, and indexing..."):
            try:
                upload_files(chat_id, uploaded_files)
                st.success("Upload complete. Suggested prompts are now unlocked.")
                st.session_state.show_prompts = True
                load_chats()
                st.rerun()
            except RuntimeError as exc:
                st.error(str(exc))

    render_file_chips(active_chat.get("uploaded_files", []))


def render_file_chips(files: list[dict[str, Any]], *, sidebar: bool = False) -> None:
    """Render uploaded file chips."""

    if not files:
        st.caption("No files uploaded yet.")
        return
    chip_class = "sidebar-file-chip" if sidebar else "file-chip"
    chips = []
    for file in files:
        filename = html.escape(str(file.get("filename", "uploaded file")))
        chunks = html.escape(str(file.get("chunks_indexed", 0)))
        chips.append(f"<span class='{chip_class}'>{filename}<span>{chunks} chunks</span></span>")
    render_html(" ".join(chips))


def render_prompts(active_chat: dict[str, Any]) -> None:
    """Render grouped suggested prompt buttons."""

    render_html(
        """
        <div class="prompt-card">
            <div class="section-title">Step 2 - Choose an action</div>
            <div class="section-copy">Pick a grouped prompt or ask your own question below.</div>
        </div>
        """
    )
    groups = get_prompt_groups(active_chat)
    columns = st.columns(3)
    for column, (group_name, prompts) in zip(columns, groups.items()):
        with column:
            render_html(f"<div class='prompt-group-title'>{html.escape(group_name)}</div>")
            for prompt in prompts:
                if st.button(prompt, key=f"prompt_{active_chat['chat_id']}_{group_name}_{prompt}", use_container_width=True):
                    st.session_state.pending_suggested_prompt = prompt
                    st.session_state.show_prompts = False
                    st.rerun()


def render_empty_state(active_chat: dict[str, Any]) -> None:
    """Render a rich empty chat state."""

    render_html(
        """
        <div class="empty-card">
            <div class="empty-icon">AI</div>
            <div class="empty-title">Start analyzing your documents</div>
            <div class="empty-copy">Upload a file or try one of the suggested actions below.</div>
            <span class="example-chip">Generate a revenue chart</span>
            <span class="example-chip">Summarize the document</span>
        </div>
        """
    )
    if st.button("Generate a revenue chart", key=f"empty_chart_{active_chat['chat_id']}", use_container_width=True):
        st.session_state.pending_suggested_prompt = "Generate a revenue chart"
        st.rerun()


def render_message(message: dict[str, Any]) -> None:
    """Render a chat message bubble."""

    role = str(message.get("role", "assistant"))
    content = str(message.get("content", ""))
    agent = message.get("agent")
    timestamp = format_timestamp(message.get("created_at"))
    bubble_class = "user-bubble" if role == "user" else "assistant-bubble"
    role_label = "You" if role == "user" else "Assistant"
    body = html.escape(content).replace("\n", "<br>") if role == "user" else response_to_html(content)
    badge = f"<span class='agent-badge'>{html.escape(agent_label(agent))}</span>" if role != "user" else ""
    time_html = f"<span>{html.escape(timestamp)}</span>" if timestamp else ""

    render_html(
        f"""
        <div class="message-row {html.escape(role)}">
            <div class="chat-bubble {bubble_class}">
                <div class="message-meta">
                    <span>{html.escape(role_label)}</span>
                    {badge}
                    {time_html}
                </div>
                <div class="message-body">{body}</div>
            </div>
        </div>
        """
    )


def render_chat_messages(active_chat: dict[str, Any]) -> None:
    """Render the chat result area."""

    render_html(
        """
        <div class="chat-card">
            <div class="section-title">Step 3 - View results</div>
            <div class="section-copy">Responses and source-backed answers appear here.</div>
        </div>
        """
    )
    history = active_chat.get("history", [])
    if not history:
        render_empty_state(active_chat)
        return
    for message in history:
        render_message(message)


def render_sources(sources: list[dict[str, str]]) -> None:
    """Render retrieved source snippets."""

    if not sources:
        return
    with st.expander("Sources"):
        for source in sources:
            source_name = html.escape(source.get("source", "source"))
            source_text = html.escape(source.get("text", ""))
            render_html(f"<div class='chat-card'><strong>{source_name}</strong><p>{source_text}</p></div>")


def render_chart_panel(active_chat: dict[str, Any]) -> None:
    """Render the chart and insights panel."""

    chart = active_chat.get("latest_chart")

    if not chart:
        render_html(
            """
            <div class="chart-card">
                <div class="chart-empty-inner">
                    <div>
                        <div class="chart-icon">CH</div>
                        <div class="empty-title">No chart generated yet</div>
                        <div class="empty-copy">Ask for a chart or upload structured data to visualize insights.</div>
                    </div>
                </div>
            </div>
            """
        )
        if st.button("Generate Chart", key=f"chart_generate_{active_chat['chat_id']}", use_container_width=True):
            st.session_state.pending_suggested_prompt = "Generate a revenue chart"
            st.rerun()
        if st.button("Upload CSV", key=f"chart_upload_{active_chat['chat_id']}", use_container_width=True):
            st.session_state.upload_hint = True
            st.rerun()
        if st.button("Create Sample Chart", key=f"chart_sample_{active_chat['chat_id']}", use_container_width=True):
            if active_chat.get("uploaded_files"):
                st.session_state.pending_suggested_prompt = "Create a dashboard from my files"
                st.rerun()
            else:
                st.info("Upload a CSV first so charts are based on real data.")
        return

    title = str(chart.get("title") or "Generated Chart")
    chart_type = str(chart.get("chart_type") or "table")
    frame = pd.DataFrame(chart.get("data") or [])
    if frame.empty:
        st.info("No reliable chart data found. Upload a CSV or PDF containing tables.")
        return

    fig = build_plotly_figure(chart_type, title, chart, frame)
    if fig is None:
        st.dataframe(frame, use_container_width=True, hide_index=True)
    else:
        st.plotly_chart(fig, use_container_width=True)

    insight = html.escape(str(chart.get("insight") or "Chart generated from extracted structured data."))
    render_html(f"<div class='chart-insight'>{insight}</div>")
    sources = chart.get("source_files") or []
    if sources:
        source_chips = "".join(f"<span class='source-chip'>{html.escape(str(source))}</span>" for source in sources)
        render_html(source_chips)
    if len(frame) <= 20:
        with st.expander("Data preview"):
            st.dataframe(frame, use_container_width=True, hide_index=True)


def build_plotly_figure(
    chart_type: str,
    title: str,
    chart: dict[str, Any],
    frame: pd.DataFrame,
) -> Any | None:
    """Build a Plotly figure from a chart payload."""

    x_axis = chart.get("x_axis")
    y_axis = chart.get("y_axis")
    if chart_type == "table" or not x_axis or not y_axis:
        inferred = infer_chart_axes(frame)
        if inferred is None:
            return None
        chart_type, x_axis, y_axis = inferred
    if x_axis not in frame.columns or y_axis not in frame.columns:
        return None

    color_sequence = ["#2563EB", "#06B6D4", "#10B981", "#F59E0B", "#7C3AED"]
    if chart_type == "line":
        fig = px.line(frame, x=x_axis, y=y_axis, title=title, markers=True)
    elif chart_type == "pie":
        fig = px.pie(frame, names=x_axis, values=y_axis, title=title, color_discrete_sequence=color_sequence)
    else:
        fig = px.bar(frame, x=x_axis, y=y_axis, title=title, color_discrete_sequence=color_sequence)

    is_dark = st.session_state.get("theme", "light") == "dark"
    text_color = "#F9FAFB" if is_dark else "#1F2937"
    grid_color = "rgba(203,213,225,0.24)" if is_dark else "rgba(31,41,55,0.12)"
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        title_font_color=text_color,
        font_color=text_color,
        margin=dict(l=10, r=10, t=52, b=10),
        height=360,
    )
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(gridcolor=grid_color)
    return fig


def infer_chart_axes(frame: pd.DataFrame) -> tuple[str, str, str] | None:
    """Infer chart axes when the backend returned a table-like payload."""

    if frame.empty:
        return None
    numeric_columns = [
        str(column)
        for column in frame.columns
        if pd.to_numeric(frame[column], errors="coerce").notna().mean() >= 0.7
    ]
    if not numeric_columns:
        return None
    y_axis = numeric_columns[0]

    for column in frame.columns:
        if str(column) == y_axis:
            continue
        parsed = pd.to_datetime(frame[column], errors="coerce")
        if parsed.notna().mean() >= 0.7:
            return ("line", str(column), y_axis)

    category_columns = [
        str(column)
        for column in frame.columns
        if str(column) != y_axis and pd.to_numeric(frame[column], errors="coerce").notna().mean() < 0.7
    ]
    if category_columns:
        return ("bar", category_columns[0], y_axis)
    if len(frame) >= 2:
        frame["Row"] = range(1, len(frame) + 1)
        return ("line", "Row", y_axis)
    return None


def render_chat_input() -> str | None:
    """Render the primary chat input."""

    return st.chat_input("Ask a question or analyze your documents...")


def initialize_session_state() -> None:
    """Initialize Streamlit session keys."""

    st.session_state.setdefault("active_chat_id", None)
    st.session_state.setdefault("chats", [])
    st.session_state.setdefault("show_prompts", True)
    st.session_state.setdefault("pending_suggested_prompt", None)
    st.session_state.setdefault("backend_error", None)
    st.session_state.setdefault("theme", "light")
    st.session_state.setdefault("upload_hint", False)


def main() -> None:
    """Run the Streamlit app."""

    st.set_page_config(page_title="Financial Document Assistant", layout="wide")
    initialize_session_state()
    render_css(st.session_state.get("theme", "light"))

    active_chat_id, chats = ensure_active_chat()
    active_chat = get_active_chat(chats, active_chat_id)
    render_sidebar(chats, active_chat)

    if st.session_state.get("backend_error"):
        st.error(st.session_state.backend_error)
        st.info("Start the backend, then refresh this page.")
        return
    if not active_chat_id or not active_chat:
        st.warning("No active chat is available.")
        return

    render_hero(active_chat)
    main_col, chart_col = st.columns([0.65, 0.35], gap="large")

    with main_col:
        render_upload_area(active_chat_id, active_chat)
        if st.session_state.get("show_prompts", True) or not active_chat.get("history"):
            render_prompts(active_chat)
        render_chat_messages(active_chat)

    with chart_col:
        render_chart_panel(active_chat)

    pending_message = st.session_state.pop("pending_suggested_prompt", None)
    typed_message = render_chat_input()
    message_to_send = pending_message or typed_message

    if message_to_send:
        if not active_chat.get("uploaded_files"):
            st.info("No files are uploaded in this chat yet. You can still ask, but document answers need uploaded files.")
        with st.spinner("Routing to the right agent and generating a response..."):
            try:
                result = send_message(active_chat_id, message_to_send)
                render_sources(result.get("sources", []))
                st.session_state.show_prompts = False
                if result.get("chart"):
                    st.session_state.show_prompts = True
                load_chats()
                st.rerun()
            except RuntimeError as exc:
                st.error(str(exc))


if __name__ == "__main__":
    main()
