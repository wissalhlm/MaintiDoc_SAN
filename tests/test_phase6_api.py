"""Tests Phase 6 — API : monitoring, proposed_order, approbation par ticket_id."""
from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from config.settings import Settings
from src.security.authentication import save_user

PASSWORD = "Motdepasse-test-2026"
API_SECRET = "test-api-token-secret"
SERVICE_SECRET = "test-service-token-secret"


@pytest.fixture()
def api_settings(tmp_path: Path) -> Settings:
    s = Settings(
        data_dir=tmp_path / "data",
        storage_dir=tmp_path / "storage",
        documents_dir=tmp_path / "data" / "documents",
        processed_dir=tmp_path / "storage" / "processed",
        images_dir=tmp_path / "storage" / "images",
        qdrant_path=tmp_path / "storage" / "qdrant",
        tickets_dir=tmp_path / "storage" / "tickets",
        audit_log_path=tmp_path / "storage" / "audit.jsonl",
        auth_users_path=tmp_path / "storage" / "auth_users.json",
        mcp_data_dir=tmp_path / "storage" / "mcp",
        eval_dataset_path=tmp_path / "data" / "evaluation" / "questions.json",
        mlruns_dir=tmp_path / "mlruns",
        api_token_secret=API_SECRET,
        api_service_token=SERVICE_SECRET,
        approval_hmac_secret="test-hmac-secret-dev-only",
        mlflow_enabled=False,
        ollama_host="",
        qdrant_url="",
    )
    s.ensure_dirs()
    save_user("admin", "admin", PASSWORD, s)
    save_user("tech", "technician", PASSWORD, s)
    return s


@pytest.fixture()
def client(api_settings, monkeypatch):
    import src.api.app as app_module

    monkeypatch.setattr(app_module, "settings", api_settings)
    monkeypatch.setattr(app_module, "_runtime", object())
    monkeypatch.setattr(app_module, "_metrics_path",
                        Path(api_settings.storage_dir) / "metrics.jsonl")
    monkeypatch.delenv("MAINTIDOC_MCP_URL", raising=False)
    monkeypatch.delenv("TELEGRAM_BOT_TOKEN", raising=False)
    c = TestClient(app_module.app, raise_server_exceptions=False)
    yield c, app_module, api_settings


def _login(c: TestClient, username: str = "tech") -> str:
    r = c.post("/v1/auth/login", json={"username": username, "password": PASSWORD})
    assert r.status_code == 200, r.text
    return r.json()["access_token"]


def _bearer(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


# ------------------------------------------------------- monitoring endpoint
def test_monitoring_requires_auth(client):
    c, _, _ = client
    assert c.get("/v1/monitoring/summary").status_code == 401


def test_monitoring_forbidden_for_technician(client):
    c, _, _ = client
    token = _login(c, "tech")
    assert c.get("/v1/monitoring/summary", headers=_bearer(token)).status_code == 403


def test_monitoring_summary_real_data_for_admin(client, api_settings):
    c, _, settings = client
    token = _login(c, "admin")

    # Données réelles injectées : une métrique ask + un appel MCP audité.
    metrics = Path(settings.storage_dir) / "metrics.jsonl"
    metrics.parent.mkdir(parents=True, exist_ok=True)
    metrics.write_text(json.dumps({
        "ts": 1.0, "endpoint": "ask", "status": "answered", "latency_s": 0.5,
        "user_id": "admin", "agents": ["agent_documentaire"],
        "llm_calls": 1, "mcp_calls": 0,
    }) + "\n", encoding="utf-8")
    from src.security.audit_logger import AuditLogger
    audit = AuditLogger(settings.audit_log_path)
    audit.log("mcp_tool_call", actor="admin", tool="get_equipment_history",
              ok=True, duration_ms=12.5)
    audit.log("mcp_tool_call", actor="admin", tool="get_open_tickets",
              ok=False, error="timeout", duration_ms=30.0)

    r = c.get("/v1/monitoring/summary", headers=_bearer(token))
    assert r.status_code == 200, r.text
    data = r.json()
    assert {"services", "agents", "mcp", "tickets", "logs"} <= set(data)

    # Services : api OK, dépendances non configurées -> mention honnête.
    services = {s["name"]: s for s in data["services"]}
    assert services["api"]["ok"] is True
    assert services["mcp"]["ok"] is False
    assert "non configuré" in services["mcp"].get("detail", "")

    # Agents : la métrique réelle est agrégée.
    assert data["agents"]["total"] == 1
    assert data["agents"]["by_status"] == {"answered": 1}
    assert data["agents"]["by_agents"] == {"agent_documentaire": 1}

    # MCP : 2 appels réels, 1 ok / 1 échec, durées collectées.
    assert data["mcp"]["total"] == 2
    assert data["mcp"]["by_tool"]["get_equipment_history"]["ok"] == 1
    assert data["mcp"]["by_tool"]["get_open_tickets"]["failed"] == 1
    assert data["mcp"]["avg_duration_ms"] == 21.2

    # Logs : événements d'audit réels présents.
    events = [e["event"] for e in data["logs"]["events"]]
    assert "mcp_tool_call" in events


def test_monitoring_survives_broken_sources(client, api_settings, monkeypatch):
    """Une source illisible ne doit pas casser le endpoint."""
    c, _, settings = client
    token = _login(c, "admin")
    monkeypatch.setattr(settings, "audit_log_path",
                        Path(settings.storage_dir) / "nope" / "audit.jsonl")
    r = c.get("/v1/monitoring/summary", headers=_bearer(token))
    assert r.status_code == 200
    assert "agents" in r.json()


# ------------------------------------------------------------- proposed_order
def test_ask_returns_proposed_order_from_prepare_tool(client, monkeypatch):
    from src.agents import workflow
    from src.common.models import AnswerStatus, GeneratedAnswer

    c, _, _ = client
    token = _login(c, "tech")
    proposal = {
        "ticket_id": "TKT-ABC123", "vehicle_id": "VEH-2000",
        "title": "Contrôle sonde lambda",
        "description": "Contrôler la sonde lambda amont après défaut P0135.",
        "priority": "medium", "idempotency_key": "idem-1",
    }
    monkeypatch.setattr(workflow, "run_agent", lambda *a, **kw: {
        "status": "answered",
        "answer": GeneratedAnswer(status=AnswerStatus.ANSWERED,
                                  answer="Brouillon préparé.", proposed_action="create_repair_order"),
        "selected_agents": ["agent_maintenance"],
        "tool_results": [{"tool": "prepare_repair_order", "ok": True, "data": proposal}],
        "llm_calls": 1, "mcp_calls": 0,
    })

    r = c.post("/v1/ask", headers=_bearer(token),
               json={"question": "Prépare un ticket pour VEH-2000"})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["proposed_action"] == "create_repair_order"
    assert body["proposed_order"]["ticket_id"] == "TKT-ABC123"
    assert body["proposed_order"]["vehicle_id"] == "VEH-2000"


def test_ask_no_proposed_order_without_prepare_tool(client, monkeypatch):
    from src.agents import workflow
    from src.common.models import AnswerStatus, GeneratedAnswer

    c, _, _ = client
    token = _login(c, "tech")
    monkeypatch.setattr(workflow, "run_agent", lambda *a, **kw: {
        "status": "answered",
        "answer": GeneratedAnswer(status=AnswerStatus.ANSWERED, answer="Réponse."),
        "selected_agents": ["agent_documentaire"],
        "tool_results": [],
        "llm_calls": 1, "mcp_calls": 0,
    })
    r = c.post("/v1/ask", headers=_bearer(token), json={"question": "Question ?"})
    assert r.json()["proposed_order"] is None


# ------------------------------------------------------- approve par ticket_id
def test_approve_with_ticket_id_uses_approval_manager(client, monkeypatch):
    from src.human_review.approval_manager import ApprovalManager

    c, _, _ = client
    token = _login(c, "admin")
    seen = {}

    def fake_approve(self, ticket_id, actor, actor_role):
        seen.update(ticket_id=ticket_id, actor=actor, actor_role=actor_role)
        return {"ticket_id": ticket_id, "status": "created_simulated",
                "equipment_id": "VEH-2000", "title": "T", "mcp_order_id": "RO-9"}

    monkeypatch.setattr(ApprovalManager, "approve", fake_approve)
    r = c.post("/v1/approve", headers=_bearer(token),
               json={"ticket_id": "TKT-XYZ"})
    assert r.status_code == 200, r.text
    assert r.json()["ok"] is True
    assert r.json()["order"]["order_id"] == "RO-9"
    assert seen == {"ticket_id": "TKT-XYZ", "actor": "admin", "actor_role": "admin"}


def test_approve_ticket_id_refused_for_technician(client):
    c, _, _ = client
    token = _login(c, "tech")
    r = c.post("/v1/approve", headers=_bearer(token), json={"ticket_id": "TKT-XYZ"})
    assert r.status_code == 403


def test_approve_requires_fields_without_ticket_id(client):
    c, _, _ = client
    token = _login(c, "admin")
    r = c.post("/v1/approve", headers=_bearer(token), json={})
    assert r.status_code == 400
