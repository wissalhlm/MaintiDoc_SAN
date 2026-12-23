"""Tests Étape 3 — Orchestration : limites et clarifications ciblées.

Critères :
- compteur d'appels modèle (max 6) et d'appels MCP (max 3) ;
- timeout global 60 s (hors attente humaine) ;
- clarification ciblée : véhicule manquant, marque/modèle/année, photo illisible ;
- sorties complètes : status, answer, citations, uncertainties,
  clarification_question, proposed_action.
"""
from __future__ import annotations

import time
from pathlib import Path

import pytest

from config.settings import Settings
from src.agents.nodes import (
    _clarification_for,
    _global_timeout_exceeded,
    analyze_question,
    execute_mcp_tools,
    generate_answer,
)
from src.agents.workflow import run_agent
from src.common.models import AnswerStatus, GeneratedAnswer
from src.services.runtime import MaintiDocRuntime

AUTO_PDF = (
    Path(__file__).resolve().parent.parent / "data" / "documents" / "automobile"
    / "Sonde lambda - Contrôle, dépannage et remplacement _ HELLA.pdf"
)


def _settings(tmp_path, **overrides) -> Settings:
    base = dict(
        project_root=tmp_path,
        documents_dir=tmp_path / "documents",
        processed_dir=tmp_path / "processed",
        images_dir=tmp_path / "storage" / "images",
        storage_dir=tmp_path / "storage",
        qdrant_path=tmp_path / "storage" / "qdrant",
        mcp_data_dir=tmp_path / "storage" / "mcp",
        text_embedder="hashing",
        visual_embedder="fallback",
        mlflow_enabled=False,
    )
    base.update(overrides)
    return Settings(**base)


# ---------------------------------------------------------------- clarifications
def test_clarification_vehicle_missing_for_history():
    kind, question = _clarification_for("Donne-moi l'historique de ma voiture", None)
    assert kind == "vehicule_manquant"
    assert "VEH-2000" in question and "marque" in question.lower()


def test_clarification_vehicle_missing_for_ticket():
    kind, _ = _clarification_for("Prépare un ticket pour une fuite de liquide", None)
    assert kind == "vehicule_manquant"


def test_clarification_brand_model_year():
    kind, question = _clarification_for("Ma Clio ne démarre plus ce matin", None)
    assert kind == "vehicule_attributs"
    assert "marque" in question.lower() and "année" in question.lower()


def test_clarification_unreadable_photo():
    kind, question = _clarification_for("?", [b"\x89PNG\r\n\x1a\nfake"])
    assert kind == "photo_illisible"
    assert "photo" in question.lower()


def test_no_clarification_when_vehicle_id_present():
    assert _clarification_for("Historique de VEH-2000", None) is None
    assert _clarification_for("Prépare un ticket pour VEH-2001 : fuite AdBlue", None) is None


def test_analyze_question_returns_pydantic_complete(tmp_path):
    runtime = MaintiDocRuntime(settings=_settings(tmp_path))
    out = analyze_question(
        {"question": "Ma Golf ne démarre plus", "steps": []}, runtime
    )
    assert out["needs_clarification"] is True
    ans = out["answer"]
    assert isinstance(ans, GeneratedAnswer)
    assert ans.status == AnswerStatus.NEEDS_CLARIFICATION
    assert ans.clarification_question
    assert ans.proposed_action == "clarify_vehicule_attributs"
    assert isinstance(ans.uncertainties, list)


def test_documentation_question_with_panne_not_ambiguous(tmp_path):
    """« causes de panne » est une question documentaire valide, pas une ambiguïté."""
    runtime = MaintiDocRuntime(settings=_settings(tmp_path))
    out = analyze_question(
        {"question": "Comment contrôler le fonctionnement d'une sonde lambda "
                     "et quelles sont les causes fréquentes de panne ?",
         "steps": []},
        runtime,
    )
    assert out["needs_clarification"] is False


def test_vague_panne_still_ambiguous(tmp_path):
    runtime = MaintiDocRuntime(settings=_settings(tmp_path))
    out = analyze_question({"question": "J'ai une panne", "steps": []}, runtime)
    assert out["needs_clarification"] is True


# ------------------------------------------------------------------- limites --
class CountingGenerator:
    def __init__(self):
        self.calls = 0

    def generate(self, question, selected, operational_context=None,
                 prefer_vision=False, user_images=None):
        self.calls += 1
        return GeneratedAnswer(status=AnswerStatus.ANSWERED, answer="ok", citations=[])


class _Runtime:
    def __init__(self, settings, generator):
        self.settings = settings
        self.generator = generator


def test_model_call_limit_blocks_generation(tmp_path):
    settings = _settings(tmp_path, agent_max_llm_calls=6)
    gen = CountingGenerator()
    runtime = _Runtime(settings, gen)
    state = {
        "question": "question", "selected": [object()], "steps": [],
        "llm_calls": 6, "timings_ms": {},
    }
    out = generate_answer(state, runtime)
    assert gen.calls == 0  # aucun appel modèle au-delà de la limite
    assert out["status"] == "insufficient_evidence"
    assert "Limite" in out["answer"].answer and "repli" in out["answer"].answer
    assert out["answer"].proposed_action == "retry_or_clarify"

    # Sous la limite : l'appel est comptabilisé
    out2 = generate_answer({**state, "llm_calls": 5}, runtime)
    assert gen.calls == 1
    assert out2["llm_calls"] == 6


def test_mcp_call_counter_and_cap(tmp_path):
    settings = _settings(tmp_path, mcp_max_tool_calls=3)
    runtime = MaintiDocRuntime(settings=settings)
    state = {
        "question": "historique VEH-2000 et VEH-2001 et tickets",
        "planned_tools": [
            {"name": "get_vehicle_history", "args": {"vehicle_id": "VEH-2000"}},
            {"name": "get_vehicle_history", "args": {"vehicle_id": "VEH-2001"}},
            {"name": "get_open_repair_orders", "args": {"vehicle_id": ""}},
            {"name": "get_open_repair_orders", "args": {"vehicle_id": "VEH-2000"}},
        ],
        "tool_results": [], "user_roles": ["admin"], "actor": "test",
        "mcp_calls": 0, "steps": [], "timings_ms": {},
    }
    out = execute_mcp_tools(state, runtime)
    assert out["mcp_calls"] <= 3
    assert len(out["tool_results"]) <= 3

    # Déjà à la limite : aucun appel supplémentaire
    out2 = execute_mcp_tools({**state, "mcp_calls": 3}, runtime)
    assert out2["mcp_calls"] == 3
    assert out2["tool_results"] == []


def test_global_timeout(tmp_path):
    settings = _settings(tmp_path, agent_global_timeout_seconds=0.0001)
    runtime = MaintiDocRuntime(settings=settings)
    state = {"started_at": time.monotonic() - 10, "steps": []}
    assert _global_timeout_exceeded(state, runtime) is True
    out = execute_mcp_tools(
        {**state, "planned_tools": [], "tool_results": [], "user_roles": ["admin"]},
        runtime,
    )
    assert out["status"] == "error"
    assert "délai" in out["error"].lower()


def test_run_agent_end_to_end_counts_and_answers(tmp_path):
    settings = _settings(tmp_path)
    rt = MaintiDocRuntime(settings=settings)
    rt.indexing.index_pdf(AUTO_PDF)

    r = rt.ask("Donne-moi l'historique des interventions de VEH-2000")
    assert r["status"] == "answered"
    assert r["mcp_calls"] >= 1
    assert r["llm_calls"] <= settings.agent_max_llm_calls
    # Sortie complète exposée au client
    assert "proposed_action" in r

    # Clarification véhicule de bout en bout
    r2 = rt.ask("Donne-moi l'historique de ma voiture")
    assert r2["status"] == "needs_clarification"
    assert "VEH-2000" in (r2["answer"] or "")  # question de clarification véhicule
    assert r2["proposed_action"] == "clarify_vehicule_manquant"
    rt.close()
