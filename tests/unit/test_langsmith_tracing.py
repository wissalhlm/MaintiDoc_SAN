"""Tests Phase 5 — Observabilité LangSmith.

Couvre : désactivé par défaut, activation par variables d'environnement,
client jamais créé sans opt-in, anonymizer (masquage secrets + contenu
d'ordres pour agent_maintenance), fonctionnement sans LangSmith.
"""
from __future__ import annotations

import contextlib

import pytest

from src.agents import workflow
from src.security.redaction import redact_sensitive_data


class _FakeGraph:
    def __init__(self):
        self.calls = []

    def invoke(self, initial, config):
        self.calls.append((initial, config))
        return {"status": "answered", "llm_calls": 1, "mcp_calls": 0}


@pytest.mark.parametrize(
    ("tracing", "api_key"),
    [("false", "not-a-real-key"), ("true", ""), ("", "")],
)
def test_langsmith_client_is_not_created_without_explicit_tracing(monkeypatch, tracing, api_key):
    import langsmith

    def fail_if_created(*args, **kwargs):
        raise AssertionError("LangSmith Client must not be created")

    monkeypatch.setattr(langsmith, "Client", fail_if_created)
    monkeypatch.setenv("LANGSMITH_TRACING", tracing)
    monkeypatch.setenv("LANGSMITH_API_KEY", api_key)
    monkeypatch.setenv("LANGCHAIN_TRACING_V2", "true")

    graph = _FakeGraph()
    assert workflow._invoke_with_optional_langsmith_tracing(graph, {}) == {
        "status": "answered", "llm_calls": 1, "mcp_calls": 0
    }
    assert len(graph.calls) == 1


def _enable_tracing(monkeypatch):
    """Active la voie tracée avec des clients/langsmith simulés."""
    import langchain_core.tracers.context as tracing_ctx
    import langsmith

    created = {}

    class FakeClient:
        def __init__(self, api_key=None, anonymizer=None, **kw):
            created["api_key"] = api_key
            created["anonymizer"] = anonymizer
            created["updates"] = []

        def update_run(self, run_id, extra=None):
            created["updates"].append((run_id, extra))

        def close(self):
            created["closed"] = True

    @contextlib.contextmanager
    def fake_tracing_v2(*args, **kwargs):
        created["tracing_v2"] = kwargs
        yield

    monkeypatch.setattr(langsmith, "Client", FakeClient)
    monkeypatch.setattr(tracing_ctx, "tracing_v2_enabled", fake_tracing_v2)
    monkeypatch.setenv("LANGSMITH_TRACING", "true")
    monkeypatch.setenv("LANGSMITH_API_KEY", "lsv2-test-key")
    monkeypatch.setenv("LANGSMITH_PROJECT", "maintidoc-test")
    return created


def test_tracing_enabled_creates_client_and_updates_run(monkeypatch):
    created = _enable_tracing(monkeypatch)
    graph = _FakeGraph()
    initial = {
        "selected_agents": ["agent_documentaire"],
        "user_roles": ["technician"],
        "llm_calls": 0,
        "mcp_calls": 0,
        "routing_reason": "documentaire",
    }

    result = workflow._invoke_with_optional_langsmith_tracing(graph, initial)

    assert result["status"] == "answered"
    # Le graphe a bien été invoqué avec run_name/tags/metadata.
    _, config = graph.calls[0]
    assert config["run_name"] == "run_agent"
    assert "agent:orchestrateur" in config["tags"]
    assert "agent:documentaire" in config["tags"]
    assert config["metadata"]["selected_agents"] == ["agent_documentaire"]
    # Client créé avec la clé et l'anonymizer, projet dédié, run mis à jour.
    assert created["api_key"] == "lsv2-test-key"
    assert created["tracing_v2"]["project_name"] == "maintidoc-test"
    assert created["updates"] and created["updates"][0][1]["metadata"]["status"] == "answered"
    assert created.get("closed") is True


def test_anonymizer_redacts_sensitive_fields(monkeypatch):
    created = _enable_tracing(monkeypatch)
    initial = {
        "selected_agents": ["agent_documentaire"],
        "user_roles": [],
    }
    workflow._invoke_with_optional_langsmith_tracing(_FakeGraph(), initial)
    anonymizer = created["anonymizer"]

    payload = {
        "question": "comment changer le title: secret ?",
        "api_key": "sk-abcdef1234567890abcdef",
        "nested": {"password": "hunter2", "note": "ok"},
        "auth": "Authorization: Bearer abc.def.ghi",
    }
    out = anonymizer(payload)

    assert out["api_key"] == "[REDACTED]"
    assert out["nested"]["password"] == "[REDACTED]"
    assert out["nested"]["note"] == "ok"
    assert "hunter2" not in str(out)
    assert "abc.def.ghi" not in str(out)
    assert "sk-abcdef" not in str(out)


def test_anonymizer_hides_order_content_for_maintenance(monkeypatch):
    created = _enable_tracing(monkeypatch)
    initial = {
        "selected_agents": ["agent_maintenance"],
        "user_roles": [],
        "maintenance_trace_redaction": True,
    }
    workflow._invoke_with_optional_langsmith_tracing(_FakeGraph(), initial)
    anonymizer = created["anonymizer"]

    payload = {
        "question": "historique VEH-2000",
        "history": [{"title": "Vidange", "description": "détails client"}],
        "answer": "Le véhicule a eu 3 interventions.",
        "tool": "get_equipment_history",
        "ok": True,
    }
    out = anonymizer(payload)

    assert out["question"] == "[REDACTED]"
    assert out["history"] == "[REDACTED]"
    assert out["answer"] == "[REDACTED]"
    # Les métadonnées techniques restent visibles.
    assert out["tool"] == "get_equipment_history"
    assert out["ok"] is True


def test_maintenance_redaction_not_applied_for_other_agents(monkeypatch):
    created = _enable_tracing(monkeypatch)
    initial = {"selected_agents": ["agent_documentaire"], "user_roles": []}
    workflow._invoke_with_optional_langsmith_tracing(_FakeGraph(), initial)
    anonymizer = created["anonymizer"]

    out = anonymizer({"question": "visible", "history": "visible aussi"})
    assert out["question"] == "visible"
    assert out["history"] == "visible aussi"


def test_redaction_masks_repair_order_fields_and_credentials():
    data = {
        "repair_order": {
            "title": "Remplacer la batterie",
            "description": "Le moteur ne démarre pas",
        },
        "token": "sensitive-token",
        "password": "sensitive-password",
        "message": (
            "TELEGRAM_BOT_TOKEN=telegram-secret api_key: service-secret "
            "Authorization: Bearer bearer-secret"
        ),
        "serialized_order": '{"title": "raw title", "description": "raw description"}',
    }

    redacted = redact_sensitive_data(data)

    assert redacted["repair_order"] == {
        "title": "[REDACTED]",
        "description": "[REDACTED]",
    }
    assert redacted["token"] == "[REDACTED]"
    assert redacted["password"] == "[REDACTED]"
    assert "telegram-secret" not in redacted["message"]
    assert "service-secret" not in redacted["message"]
    assert "bearer-secret" not in redacted["message"]
    assert "raw title" not in redacted["serialized_order"]
    assert "raw description" not in redacted["serialized_order"]


def test_agent_addressing_skips_project_name_and_sets_thread_id(monkeypatch):
    """Workspace agent-based : pas de project_name (il primerait sur
    LANGSMITH_AGENT_ID) et thread_id = conversation_id dans les métadonnées."""
    created = _enable_tracing(monkeypatch)
    monkeypatch.setenv("LANGSMITH_AGENT_ID", "maintidoc")
    monkeypatch.setenv("LANGSMITH_AGENT_ENVIRONMENT", "local")
    monkeypatch.setenv("LANGSMITH_PROJECT", "ne-doit-pas-etre-utilise")

    initial = {
        "selected_agents": ["agent_documentaire"],
        "user_roles": [],
        "conversation_id": "conv-42",
    }
    graph = _FakeGraph()
    workflow._invoke_with_optional_langsmith_tracing(graph, initial)

    # Workspace agent-based : project_name désactivé pour ne pas primer
    # sur LANGSMITH_AGENT_ID / LANGSMITH_AGENT_ENVIRONMENT.
    assert created["tracing_v2"]["project_name"] is None
    # thread_id = conversation_id dans les métadonnées du run racine.
    assert graph.calls[0][1]["metadata"]["thread_id"] == "conv-42"


def test_project_fully_functional_without_langsmith(monkeypatch):
    """Sans tracing ni clé : exécution identique, aucun effet de bord."""
    monkeypatch.setenv("LANGSMITH_TRACING", "false")
    monkeypatch.delenv("LANGSMITH_API_KEY", raising=False)
    monkeypatch.delenv("LANGCHAIN_TRACING_V2", raising=False)

    graph = _FakeGraph()
    result = workflow._invoke_with_optional_langsmith_tracing(
        graph, {"selected_agents": [], "user_roles": []})

    assert result["status"] == "answered"
    assert graph.calls[0][1]["recursion_limit"] == 20
