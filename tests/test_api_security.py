"""Tests Phase 1 — sécurité de l'API FastAPI.

Couvre : login bcrypt -> jeton HMAC, Bearer obligatoire, rôle relu depuis
auth_users.json à chaque requête (jamais depuis le client), permissions
RBAC (tickets:approve, settings:manage), service-to-service Telegram
(X-Service-Token + X-On-Behalf-Of), audit et absence de fuite d'erreurs.
"""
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
    )
    s.ensure_dirs()
    save_user("admin", "admin", PASSWORD, s)
    save_user("tech", "technician", PASSWORD, s)
    return s


@pytest.fixture()
def client(api_settings, monkeypatch):
    """TestClient SANS lifespan (pas de AgentRuntime lourd) ; settings patchés."""
    import src.api.app as app_module

    monkeypatch.setattr(app_module, "settings", api_settings)
    monkeypatch.setattr(app_module, "_runtime", object())  # runtime factice
    c = TestClient(app_module.app, raise_server_exceptions=False)
    yield c, app_module, api_settings


def _login(client: TestClient, username: str = "tech", password: str = PASSWORD) -> str:
    r = client.post("/v1/auth/login", json={"username": username, "password": password})
    assert r.status_code == 200, r.text
    return r.json()["access_token"]


def _bearer(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


# ---------------------------------------------------------------- login / tokens
def test_login_returns_signed_token(client):
    c, _, _ = client
    token = _login(c, "admin")
    assert token.count(".") == 1  # base64url(payload).hmac


def test_login_wrong_password_refused_and_audited(client):
    c, _, settings = client
    r = c.post("/v1/auth/login", json={"username": "admin", "password": "mauvais-mdp-123"})
    assert r.status_code == 403
    audit = settings.audit_log_path.read_text(encoding="utf-8")
    assert "api.login_failed" in audit


def test_forged_token_wrong_secret_rejected(client, api_settings):
    """Un jeton signé avec un autre secret est refusé."""
    from config.settings import Settings
    from src.security.api_tokens import issue_api_token

    c, _, _ = client
    other = Settings(api_token_secret="autre-secret")
    forged = issue_api_token("admin", other)
    r = c.get("/v1/metrics", headers=_bearer(forged))
    assert r.status_code == 401


def test_expired_or_tampered_token_rejected(client):
    c, _, _ = client
    token = _login(c)
    body, sig = token.rsplit(".", 1)
    tampered = body[:-2] + ("AA" if not body.endswith("AA") else "BB") + "." + sig
    assert c.get("/v1/metrics", headers=_bearer(tampered)).status_code == 401


# ---------------------------------------------------------------- endpoints protégés
def test_ask_requires_auth(client):
    c, _, _ = client
    assert c.post("/v1/ask", json={"question": "test"}).status_code == 401


def test_ask_with_valid_token_uses_server_side_identity(client, monkeypatch):
    """Le rôle/identité viennent du jeton+auth_users.json, pas du body."""
    c, app_module, _ = client
    import src.agents.workflow as wf

    captured = {}

    def fake_run_agent(runtime, question, **kwargs):
        captured.update(kwargs)
        return {"status": "answered", "answer": None, "selected": []}

    monkeypatch.setattr(wf, "run_agent", fake_run_agent)
    token = _login(c, "tech")
    # Le client tente d'usurper admin via le body : ignoré.
    r = c.post("/v1/ask", json={
        "question": "bonjour", "user_id": "admin", "roles": ["admin"],
    }, headers=_bearer(token))
    assert r.status_code == 200, r.text
    assert captured["actor"] == "tech"
    assert "admin" not in captured["user_roles"]


def test_approve_requires_permission(client):
    c, _, _ = client
    token = _login(c, "tech")
    r = c.post("/v1/approve", json={
        "vehicle_id": "VEH-2000", "title": "Panne", "description": "desc suffisante",
        "user_id": "admin", "roles": ["admin"],  # forgé -> ignoré
    }, headers=_bearer(token))
    assert r.status_code == 403


def test_approve_admin_allowed(client, monkeypatch):
    c, _, _ = client
    import src.mcp.client as mcp_client

    class _FakeMCP:
        def __init__(self, **kw):
            self.kw = kw

        def create_repair_order_approved(self, vehicle_id, title, description, idem):
            return {"ok": True, "order": {"order_id": "TKT-1"}, "deduplicated": False}

    monkeypatch.setattr(mcp_client, "MaintiDocMCPClient", _FakeMCP)
    token = _login(c, "admin")
    r = c.post("/v1/approve", json={
        "vehicle_id": "VEH-2000", "title": "Panne", "description": "desc suffisante",
    }, headers=_bearer(token))
    assert r.status_code == 200, r.text
    assert r.json()["ok"] is True


def test_metrics_requires_settings_manage(client):
    c, _, _ = client
    tech = _login(c, "tech")
    assert c.get("/v1/metrics", headers=_bearer(tech)).status_code == 403
    admin = _login(c, "admin")
    assert c.get("/v1/metrics", headers=_bearer(admin)).status_code == 200


def test_document_source_requires_auth_and_accepts_query_token(client):
    c, _, _ = client
    assert c.get("/v1/documents/xxx/source").status_code == 401
    token = _login(c)
    # Document inconnu -> 404 prouve que l'auth a été acceptée.
    r = c.get(f"/v1/documents/xxx/source?access_token={token}")
    assert r.status_code == 404


# ---------------------------------------------------------------- rôle relu à chaque requête
def test_role_is_reread_from_auth_users_each_request(client, api_settings):
    """Promotion tech->admin reflétée immédiatement, sans nouveau login."""
    c, _, settings = client
    token = _login(c, "tech")
    assert c.get("/v1/metrics", headers=_bearer(token)).status_code == 403

    data = json.loads(settings.auth_users_path.read_text(encoding="utf-8"))
    data["users"]["tech"]["role"] = "admin"
    settings.auth_users_path.write_text(json.dumps(data), encoding="utf-8")

    assert c.get("/v1/metrics", headers=_bearer(token)).status_code == 200


# ---------------------------------------------------------------- service-to-service
def test_service_token_headers(client, monkeypatch):
    c, _, _ = client
    import src.agents.workflow as wf
    monkeypatch.setattr(wf, "run_agent",
                        lambda *a, **kw: {"status": "answered", "answer": None, "selected": []})
    headers = {"X-Service-Token": SERVICE_SECRET, "X-On-Behalf-Of": "tech"}
    r = c.post("/v1/ask", json={"question": "test"}, headers=headers)
    assert r.status_code == 200, r.text
    # Le rôle vient de auth_users.json : tech = technician -> pas tickets:approve.
    r2 = c.post("/v1/approve", json={
        "vehicle_id": "VEH-2000", "title": "Panne", "description": "desc suffisante",
    }, headers=headers)
    assert r2.status_code == 403


def test_service_token_wrong_rejected(client):
    c, _, _ = client
    headers = {"X-Service-Token": "mauvais", "X-On-Behalf-Of": "admin"}
    assert c.get("/v1/metrics", headers=headers).status_code == 401


def test_service_token_without_on_behalf_rejected(client):
    c, _, _ = client
    headers = {"X-Service-Token": SERVICE_SECRET}
    assert c.get("/v1/metrics", headers=headers).status_code == 401


# ---------------------------------------------------------------- erreurs sans fuite
def test_generic_error_does_not_leak_internals(client, monkeypatch):
    c, _, _ = client
    import src.mcp.client as mcp_client

    class _BoomMCP:
        def __init__(self, **kw):
            pass

        def create_repair_order_approved(self, *a, **kw):
            raise RuntimeError("sqlite interne /chemin/secret.db verrouillé")

    monkeypatch.setattr(mcp_client, "MaintiDocMCPClient", _BoomMCP)
    token = _login(c, "admin")
    r = c.post("/v1/approve", json={
        "vehicle_id": "VEH-2000", "title": "Panne", "description": "desc suffisante",
    }, headers=_bearer(token))
    assert r.status_code == 500
    body = r.json()
    assert "secret" not in json.dumps(body).lower()
    assert "sqlite" not in json.dumps(body).lower()
    assert body["detail"] == "Erreur interne du serveur."


def test_security_error_returns_403_with_safe_message(client):
    c, _, _ = client
    r = c.post("/v1/auth/login", json={"username": "inconnu", "password": "x" * 20})
    assert r.status_code == 403
    assert "Identifiants invalides" in r.json()["detail"]


def test_permission_denied_is_audited(client, api_settings):
    c, _, settings = client
    token = _login(c, "tech")
    c.post("/v1/approve", json={
        "vehicle_id": "VEH-2000", "title": "Panne", "description": "desc suffisante",
    }, headers=_bearer(token))
    audit = settings.audit_log_path.read_text(encoding="utf-8")
    assert "api.permission_denied" in audit
    assert "tickets:approve" in audit
