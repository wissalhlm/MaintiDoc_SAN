"""Tests étape 7 : déploiement — compose, API, MCP HTTP, Telegram."""
from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_compose_has_all_required_services():
    compose = (ROOT / "docker-compose.yml").read_text(encoding="utf-8")
    for svc in ("ui", "api", "qdrant", "mcp", "mlflow"):
        assert re.search(rf"^  {svc}:", compose, re.M), f"service {svc} absent"
    assert "healthcheck" in compose
    assert "MAINTIDOC_MCP_URL" in compose
    assert "MAINTIDOC_QDRANT_URL" in compose


def test_api_endpoints_registered():
    from src.api.app import app
    routes = {r.path for r in app.routes}
    assert "/health" in routes
    assert "/v1/ask" in routes
    assert "/v1/approve" in routes
    assert "/v1/metrics" in routes


def test_mcp_server_supports_http_transport():
    src = (ROOT / "src" / "mcp" / "server.py").read_text(encoding="utf-8")
    assert "streamable-http" in src
    assert "streamable_http_app" in src
    assert "x-mcp-user-id" in src  # identité par en-têtes


def test_mcp_client_http_mode():
    src = (ROOT / "src" / "mcp" / "client.py").read_text(encoding="utf-8")
    assert "MAINTIDOC_MCP_URL" in src
    assert "streamable_http_client" in src


def test_telegram_bot_uses_bot_api_and_approval():
    src = (ROOT / "src" / "telegram" / "bot.py").read_text(encoding="utf-8")
    assert "api.telegram.org" in src
    assert "/v1/ask" in src
    assert "/v1/approve" in src
    assert "inline_keyboard" in src


def test_dockerfile_has_pythonpath():
    df = (ROOT / "Dockerfile").read_text(encoding="utf-8")
    assert "PYTHONPATH=/app" in df
