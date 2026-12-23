"""Tests Phase 6 — Interface Gradio (sans démarrer de serveur).

Couvre : construction de l'app, appels API (login Bearer, ask, approve,
monitoring), formatage citations/réponses, monitoring sur données réelles
et absence de dépendance Streamlit.
"""
from __future__ import annotations

import inspect
import json
from pathlib import Path

import httpx
import pytest

import gradio_app
from config.settings import Settings


def _settings(tmp_path: Path) -> Settings:
    return Settings(project_root=tmp_path, auth_enabled=True, mlflow_enabled=False)


def test_app_builds_without_starting_server(tmp_path):
    app = gradio_app.build_app(settings=_settings(tmp_path))
    assert app.__class__.__name__ == "Blocks"


def test_no_streamlit_dependency():
    """L'UI Gradio ne doit contenir aucune référence à Streamlit."""
    source = inspect.getsource(gradio_app)
    assert "streamlit" not in source.lower()


# ------------------------------------------------------------ client API ---
class _FakeResp:
    def __init__(self, payload, status_code=200):
        self._payload = payload
        self.status_code = status_code
        self.text = json.dumps(payload)

    def raise_for_status(self):
        if self.status_code >= 400:
            req = httpx.Request("POST", "http://x")
            raise httpx.HTTPStatusError("err", request=req,
                                        response=httpx.Response(self.status_code, request=req))

    def json(self):
        return self._payload


def test_api_login_sends_credentials_and_returns_session(monkeypatch):
    seen = {}

    def fake_post(url, json=None, headers=None, timeout=None):
        seen.update(url=url, json=json, headers=headers)
        return _FakeResp({
            "access_token": "tok-123",
            "user": {"username": "alice", "role": "admin",
                     "display_name": "Alice"},
        })

    monkeypatch.setattr(gradio_app.httpx, "post", fake_post)
    session = gradio_app.api_login("alice", "secret")

    assert seen["url"].endswith("/v1/auth/login")
    assert seen["json"] == {"username": "alice", "password": "secret"}
    assert session["token"] == "tok-123"
    assert session["role"] == "admin"


def test_api_ask_sends_bearer_and_image_b64(monkeypatch, tmp_path):
    img = tmp_path / "photo.jpg"
    img.write_bytes(b"\xff\xd8jpeg")
    seen = {}

    def fake_post(url, json=None, headers=None, timeout=None):
        seen.update(url=url, json=json, headers=headers)
        return _FakeResp({"status": "answered", "answer": "ok", "citations": []})

    monkeypatch.setattr(gradio_app.httpx, "post", fake_post)
    session = {"token": "tok-123", "username": "alice", "role": "admin"}
    result = gradio_app.api_ask(session, "Question ?", str(img), "gradio-alice")

    assert seen["url"].endswith("/v1/ask")
    assert seen["headers"]["Authorization"] == "Bearer tok-123"
    assert seen["json"]["conversation_id"] == "gradio-alice"
    assert seen["json"]["image_b64"]
    assert result["status"] == "answered"


def test_api_ask_without_image_omits_image_fields(monkeypatch):
    seen = {}
    monkeypatch.setattr(gradio_app.httpx, "post",
                        lambda url, json=None, headers=None, timeout=None: (
                            seen.update(json=json),
                            _FakeResp({"status": "answered", "answer": "ok"}))[1])
    gradio_app.api_ask({"token": "t"}, "Question ?", None, "conv")
    assert "image_b64" not in seen["json"]


def test_api_approve_prefers_ticket_id(monkeypatch):
    seen = {}

    def fake_post(url, json=None, headers=None, timeout=None):
        seen.update(url=url, json=json, headers=headers)
        return _FakeResp({"ok": True, "order": {"order_id": "RO-1"}})

    monkeypatch.setattr(gradio_app.httpx, "post", fake_post)
    session = {"token": "tok", "role": "admin"}
    result = gradio_app.api_approve(session, {
        "ticket_id": "TKT-1", "vehicle_id": "VEH-2000",
        "title": "T", "description": "D"})

    assert seen["url"].endswith("/v1/approve")
    assert seen["json"] == {"ticket_id": "TKT-1"}  # brouillon prioritaire
    assert result["ok"] is True


def test_api_approve_flat_fields_without_ticket_id(monkeypatch):
    seen = {}
    monkeypatch.setattr(gradio_app.httpx, "post",
                        lambda url, json=None, headers=None, timeout=None: (
                            seen.update(json=json), _FakeResp({"ok": True}))[1])
    gradio_app.api_approve({"token": "t"}, {
        "vehicle_id": "VEH-2000", "title": "T", "description": "D",
        "idempotency_key": "k1"})
    assert seen["json"]["vehicle_id"] == "VEH-2000"
    assert seen["json"]["idempotency_key"] == "k1"


def test_api_approve_403_returns_structured_error(monkeypatch):
    monkeypatch.setattr(gradio_app.httpx, "post",
                        lambda *a, **kw: _FakeResp({"detail": "Permission refusée"}, 403))
    result = gradio_app.api_approve({"token": "t"}, {"ticket_id": "TKT-1"})
    assert result["ok"] is False
    assert "Permission" in result["error"]


def test_api_monitoring_uses_bearer(monkeypatch):
    seen = {}

    def fake_get(url, headers=None, timeout=None):
        seen.update(url=url, headers=headers)
        return _FakeResp({"services": [], "agents": {}, "mcp": {},
                          "tickets": {}, "logs": {}})

    monkeypatch.setattr(gradio_app.httpx, "get", fake_get)
    gradio_app.api_monitoring({"token": "tok-admin"})
    assert seen["url"].endswith("/v1/monitoring/summary")
    assert seen["headers"]["Authorization"] == "Bearer tok-admin"


# ------------------------------------------------------------- formatage ---
def test_citation_html_links_with_access_token():
    html_out = gradio_app._citation_html(
        [{"document_id": "doc-1", "ref": "Doc A", "page": 7}], "tok-abc")
    assert "doc-1" in html_out and "page=7" in html_out or "#page=7" in html_out
    assert "access_token=tok-abc" in html_out
    assert "/v1/documents/doc-1/source" in html_out


def test_citation_html_empty():
    assert "Aucune citation" in gradio_app._citation_html([], "t")


def test_answer_text_covers_statuses_and_fields():
    out = gradio_app._answer_text({
        "status": "needs_clarification", "answer": "Précisez le véhicule.",
        "uncertainties": ["U1"], "clarification_question": "Quel véhicule ?",
        "error": None})
    assert "needs_clarification" in out
    assert "Précisez" in out and "U1" in out and "Quel véhicule" in out


def test_answer_text_escapes_html():
    out = gradio_app._answer_text({"status": "answered", "answer": "<script>x</script>"})
    assert "<script>" not in out and "&lt;script&gt;" in out


# ------------------------------------------------------- monitoring rows ----
def test_monitoring_rows_reflect_real_data_shape():
    services = [{"name": "api", "ok": True, "status_code": 200, "latency_ms": 3},
                {"name": "mcp", "ok": False, "detail": "MAINTIDOC_MCP_URL non configuré"}]
    rows = gradio_app._services_rows(services)
    assert rows[0] == ["api", "✅ OK", "200", "3 ms"]
    assert rows[1][1] == "❌ KO"

    agents = {"total": 4, "by_status": {"answered": 3, "error": 1},
              "by_agents": {"agent_documentaire": 3, "agent_maintenance": 1},
              "errors": 1, "latency_median_s": 0.4, "latency_p95_s": 1.2,
              "llm_calls_total": 5, "mcp_calls_total": 2}
    arows = gradio_app._agents_rows(agents)
    assert any(r[0] == "agent agent_maintenance" and r[1] == "1" for r in arows)
    assert any(r[0] == "statut error" for r in arows)

    mcp = {"by_tool": {"get_equipment_history": {"total": 2, "ok": 2, "failed": 0}},
           "avg_duration_ms": 15.0}
    assert gradio_app._mcp_rows(mcp)[0][:4] == ["get_equipment_history", "2", "2", "0"]

    tickets = {"recent": [{"ticket_id": "TKT-1", "equipment_id": "VEH-2000",
                           "title": "Vidange", "status": "created_simulated",
                           "approved_by": "admin", "created_by": "agent"}]}
    assert gradio_app._ticket_rows(tickets)[0][0] == "TKT-1"

    logs = {"events": [{"timestamp": "t", "event": "api.approve", "actor": "admin",
                        "details": {"ok": True}}]}
    assert gradio_app._log_rows(logs, event_filter="approve")[0][1] == "api.approve"
    assert gradio_app._log_rows(logs, event_filter="login") == [["-", "Aucun événement", "-", "-"]]


def test_monitoring_empty_states_are_honest():
    assert "Aucune requête" in gradio_app._agents_rows({})[0][1]
    assert "Aucun ticket" in gradio_app._ticket_rows({})[0][2]
    assert gradio_app._mcp_rows({})[0] == ["-", "0", "0", "0", "-"]
