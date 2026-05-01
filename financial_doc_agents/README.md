# Financial Document Agents PoC

Modern multi-chat document chatbot for financial PDFs and CSVs. The backend uses FastAPI, ChromaDB, Pandas, PyMuPDF, LangChain prompt templates, and OpenRouter Chat Completions. The frontend uses a polished Streamlit product-style UI with chat sessions, direct file uploads, dynamic suggested prompts, rounded chat bubbles, file chips, agent badges, and a modern light theme.

## What It Does

- Creates multiple independent chat sessions.
- Uploads PDF and CSV files directly inside the active chat.
- Processes uploads immediately: extraction, CSV profiling, chunking, embeddings, and vector indexing.
- Keeps each chat isolated with its own history, uploaded files, and vector collection.
- Routes messages to specialized agents: QA, Summary, MCQ, Analytics, and Chart.
- Generates Plotly charts from real CSV values or extractable PDF tables.
- Uses small chunks and retrieval limits to reduce OpenRouter prompt tokens.

## Setup

```powershell
cd D:\POC\financial_doc_agents
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Create your environment file:

```powershell
copy .env.example .env
```

Edit `.env`:

```env
OPENROUTER_API_KEY=your_openrouter_api_key_here
OPENROUTER_MODEL=openai/gpt-4o-mini
OPENROUTER_MAX_TOKENS=900
DOCUMENT_CHUNK_SIZE=800
DOCUMENT_CHUNK_OVERLAP=120
RETRIEVAL_TOP_K=4
MAX_PROMPT_CONTEXT_CHARS=4000
GLOBAL_CONTEXT_CHUNK_LIMIT=12
```

## Run Backend

```powershell
cd D:\POC\financial_doc_agents
.\.venv\Scripts\Activate.ps1
uvicorn app.main:app --reload
```

API docs:

```text
http://localhost:8000/docs
```

## Run Frontend

Open a second terminal:

```powershell
cd D:\POC\financial_doc_agents
.\.venv\Scripts\Activate.ps1
streamlit run ui/streamlit_app.py
```

Chat UI:

```text
http://localhost:8501
```

The Streamlit app uses a ChatGPT-like layout:

- Sidebar: app title, new chat button, chat switcher, active chat state, delete chat action, and files for the current chat.
- Main area: product header, in-chat upload panel, uploaded file chips, dynamic suggestions, rounded chat bubbles, sources, chart dashboard panel, and bottom chat input.
- Empty chats show a guided card with suggested prompts.
- Use the **Dark mode** toggle in the sidebar to switch between light and dark themes.

## Main Endpoints

- `POST /new-chat` creates a chat and returns `chat_id`.
- `GET /chats` lists all in-memory chats.
- `DELETE /chat/{chat_id}` deletes one chat and its vector namespace.
- `POST /upload` uploads a PDF/CSV for one chat using form fields `chat_id` and `file`.
- `POST /chat` sends `{ "chat_id": "...", "message": "..." }` to the router agent.
- `POST /chart` sends `{ "chat_id": "...", "message": "Generate a revenue chart" }` to the Chart Agent.

## How Multi-Chat Works

`app/chat_manager.py` keeps an in-memory dictionary of chat sessions. Each session has:

- a unique `chat_id`
- its own conversation history
- its own uploaded file list
- its own ChromaDB collection named from the chat ID

Because every chat uses a separate vector collection, retrieval only sees documents uploaded to that chat.

Each chat also keeps its own latest chart payload. When you switch chats, the chart dashboard restores that chat's most recent chart or returns to the empty chart state.

## How Uploads Work

Files are uploaded from the Streamlit main area into the active chat. The backend saves them under `data/uploads/{chat_id}/`, extracts content, chunks it, embeds it, and stores it in that chat's vector collection.

Supported formats:

- `.pdf`
- `.csv`

## How Agents Are Routed

The router agent uses simple intent rules:

- chart, graph, plot, visualize, dashboard, bar chart, pie chart, and similar words route to `ChartAgent`
- summary words route to `SummaryAgent`
- MCQ/quiz words route to `MCQAgent`
- analytics, trend, risk, anomaly, or insight words route to `AnalyticsAgent`
- everything else routes to `QAAgent`

The QA agent answers only from retrieved context. If context is missing, it says the answer is not available in the documents.

## Chart Agent

The Chart Agent never invents values. It builds chart payloads only from uploaded files in the active chat:

- CSV: loaded with Pandas, with date and numeric columns detected automatically.
- PDF: tables are extracted with `pdfplumber`; if no table is found, the app tries conservative label-value numeric extraction from text.
- If reliable chart axes are unavailable, the response falls back to a table preview or explains that no structured data was found.

Supported chart outputs:

- line charts for time trends
- bar charts for category or department comparisons
- pie charts for proportions
- table preview when chart generation is not reliable

## Suggested Questions

The Streamlit UI shows clickable suggested prompts when a chat is new, after uploads, or before the user has typed. Suggestions adapt to uploaded file types:

- Summarize the document
- What are the key financial insights?
- Generate 3 MCQs from this document
- What trends can you identify?
- Which risks are mentioned?
- Which department is underperforming?
- Generate a revenue chart
- Show expenses by department
- Create a dashboard from my files

Clicking a suggestion sends it as the next chat message.

## UI Structure

- Sidebar: chat list, active chat highlight, new chat button, delete active chat button, and uploaded file chips.
- Main area: header, file upload panel, indexed file chips, suggested prompt buttons, empty state, rounded chat bubbles, source snippets, and chat input.
- Responses show the active agent label as a rounded badge, plus timestamps when present.

## Development

Run tests:

```powershell
.\.venv\Scripts\python.exe -m pytest tests
```

The project is intentionally a local PoC. Chats are in memory, so restarting the backend clears chat sessions, while Chroma files remain on disk under `vector_db/`.
