"""Tests Étape 3 : Orchestration agentique LangGraph.

Vérifie :
- classification et routage des intentions métier + cas ambigu,
- clarification sur demande ambiguë,
- abstention lorsque la question est hors-sujet (preuves insuffisantes),
- respect de la limite d'appels d'outils MCP (mcp_max_tool_calls),
- brouillon d'ordre de réparation en pending_approval (validation humaine).
"""
from __future__ import annotations

from pathlib import Path

from config.settings import Settings
from src.agents.workflow import classify_intent
from src.services.runtime import MaintiDocRuntime

AUTO_PDF = (
    Path(__file__).resolve().parent.parent / "data" / "documents" / "automobile"
    / "Sonde lambda - Contrôle, dépannage et remplacement _ HELLA.pdf"
)


def test_intent_classifier_four_core_routes_and_ambiguity():
    assert classify_intent("Que signifie le code défaut P0420 dans la documentation ?")[0] == "manual_question"
    assert classify_intent("Quel est l'historique des interventions sur VEH-2000 ?")[0] == "equipment_history"
    assert classify_intent("Peux-tu lister les tickets ouverts ?")[0] == "open_tickets"
    assert classify_intent("Préparer un ticket pour VEH-2000 suite au défaut P0420")[0] == "ticket_preparation"
    assert classify_intent("aide")[0] == "ambiguous"


def test_langgraph_workflow_routes_abstention_and_limits(tmp_path: Path):
    settings = Settings(
        project_root=tmp_path,
        documents_dir=tmp_path / "documents",
        processed_dir=tmp_path / "processed",
        images_dir=tmp_path / "storage" / "images",
        storage_dir=tmp_path / "storage",
        qdrant_path=tmp_path / "storage" / "qdrant",
        mcp_data_dir=tmp_path / "storage" / "mcp",
        text_embedder="hashing",
        visual_embedder="fallback",
    )
    rt = MaintiDocRuntime(settings=settings)
    rt.indexing.index_pdf(AUTO_PDF)

    # 1. Question de diagnostic sur le corpus -> citations valides
    r_man = rt.ask("Comment contrôler le fonctionnement d'une sonde lambda ?")
    assert r_man["intent"] == "manual_question"
    assert r_man["status"] == "answered"
    assert len(r_man["citations"]) >= 1
    assert "sonde" in r_man["answer"].lower() or "lambda" in r_man["answer"].lower()

    # 2. Demande ambiguë -> clarification
    r_amb = rt.ask("problème")
    assert r_amb["intent"] == "ambiguous"
    assert r_amb["status"] == "needs_clarification"

    # 3. Question hors-sujet -> abstention (preuves insuffisantes)
    r_abs = rt.ask("Quelle est la recette traditionnelle de la tarte aux pommes caramélisées ?")
    assert r_abs["status"] == "abstained"
    assert r_abs["citations"] == []

    # 4. Historique véhicule via MCP
    r_hist = rt.ask("Donne-moi l'historique des interventions de VEH-2000")
    assert r_hist["intent"] == "equipment_history"
    assert r_hist["status"] == "answered"
    assert "EVT-0002" in r_hist["answer"]

    # 5. Ordres de réparation ouverts via MCP
    r_open = rt.ask("Quels sont les tickets ouverts actuellement ?")
    assert r_open["intent"] == "open_tickets"
    assert r_open["status"] == "answered"
    assert "TKT-1001" in r_open["answer"]

    # 6. Préparation d'ordre de réparation -> brouillon pending_approval, jamais d'ordre "open" créé
    open_before = rt.get_open_tickets()["tickets"]
    r_prep = rt.ask(
        "Préparer un ticket pour VEH-2000 : remplacement sonde lambda amont suite à défaut DTC P0135"
    )
    open_after = rt.get_open_tickets()["tickets"]
    assert r_prep["intent"] == "ticket_preparation"
    assert r_prep["status"] == "awaiting_human_validation"
    assert r_prep["ticket_draft"] is not None
    assert len(open_after) == len(open_before)  # aucun ordre "open" sans validation humaine
    assert r_prep["ticket_draft"]["status"] == "pending_approval"

    # 7. Limite d'appels d'outils MCP respectée (mcp_max_tool_calls=1 -> 1 seul outil exécuté)
    rt.settings.mcp_max_tool_calls = 1
    r_lim = rt.ask("Donne l'historique et les tickets ouverts de VEH-2000")
    assert len(r_lim["tool_results"]) <= 1

    rt.close()
