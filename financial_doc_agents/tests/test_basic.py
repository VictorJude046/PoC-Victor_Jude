"""Basic smoke tests for the PoC project."""

from __future__ import annotations

from fastapi.testclient import TestClient

from app.config import get_settings
from app.main import app


def test_configuration_loads() -> None:
    """Settings should load without requiring an API key."""

    settings = get_settings()
    assert settings.openrouter_model
    assert settings.pdf_dir.name == "pdf"
    assert settings.csv_dir.name == "csv"


def test_health_endpoint() -> None:
    """The health endpoint should return project status."""

    client = TestClient(app)
    response = client.get("/health")
    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "ok"
    assert payload["project"] == "financial_doc_agents"
    assert "indexed_chunks" in payload


def test_sources_endpoint() -> None:
    """The sources endpoint should return a source list."""

    client = TestClient(app)
    response = client.get("/sources")
    assert response.status_code == 200
    assert "sources" in response.json()


def test_create_chat_and_chat_without_documents() -> None:
    """A new chat should keep its own history and avoid hallucinating without docs."""

    client = TestClient(app)
    created = client.post("/new-chat")
    assert created.status_code == 200
    chat_id = created.json()["chat_id"]

    response = client.post("/chat", json={"chat_id": chat_id, "message": "What is revenue?"})
    assert response.status_code == 200
    payload = response.json()
    assert payload["chat_id"] == chat_id
    assert payload["intent"] == "qa"
    assert "not available" in payload["response"].lower()
    assert len(payload["history"]) == 2


def test_csv_upload_is_scoped_to_chat() -> None:
    """CSV uploads should be processed and linked to the target chat."""

    client = TestClient(app)
    chat_id = client.post("/new-chat").json()["chat_id"]
    csv_bytes = b"department,revenue,cost\nSales,1000,700\nOps,600,650\n"

    response = client.post(
        "/upload",
        data={"chat_id": chat_id},
        files={"file": ("sample.csv", csv_bytes, "text/csv")},
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload["chat_id"] == chat_id
    assert payload["filename"] == "sample.csv"
    assert payload["chunks_indexed"] >= 1


def test_delete_chat_removes_session() -> None:
    """Deleting a chat should remove it from the chat list."""

    client = TestClient(app)
    chat_id = client.post("/new-chat").json()["chat_id"]

    delete_response = client.delete(f"/chat/{chat_id}")
    assert delete_response.status_code == 200
    assert delete_response.json()["status"] == "deleted"

    chats = client.get("/chats").json()["chats"]
    assert chat_id not in {chat["chat_id"] for chat in chats}


def test_chart_endpoint_from_csv_upload() -> None:
    """Chart endpoint should generate a real chart payload from uploaded CSV values."""

    client = TestClient(app)
    chat_id = client.post("/new-chat").json()["chat_id"]
    csv_bytes = b"month,revenue,expenses\n2024-01-01,120000,70000\n2024-02-01,150000,76000\n"
    client.post(
        "/upload",
        data={"chat_id": chat_id},
        files={"file": ("chart_data.csv", csv_bytes, "text/csv")},
    )

    response = client.post("/chart", json={"chat_id": chat_id, "message": "Generate a revenue chart"})
    assert response.status_code == 200
    payload = response.json()
    assert payload["intent"] == "chart"
    assert payload["chart"]["chart_type"] in {"line", "bar", "table"}
    assert payload["chart"]["data"]


def test_chat_routes_chart_intent() -> None:
    """The chat endpoint should route chart prompts to the Chart Agent."""

    client = TestClient(app)
    chat_id = client.post("/new-chat").json()["chat_id"]
    csv_bytes = b"department,revenue\nSales,1000\nMarketing,800\n"
    client.post(
        "/upload",
        data={"chat_id": chat_id},
        files={"file": ("department_data.csv", csv_bytes, "text/csv")},
    )

    response = client.post(
        "/chat",
        json={"chat_id": chat_id, "message": "Show a bar chart by department"},
    )
    assert response.status_code == 200
    payload = response.json()
    assert payload["intent"] == "chart"
    assert payload["chart"]["chart_type"] == "bar"
