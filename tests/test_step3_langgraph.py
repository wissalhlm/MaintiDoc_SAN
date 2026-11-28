"""Tests Étape 3 : Orchestration agentique LangGraph.

Vérifie :
- classification et routage des 4 intentions métier + cas ambigu,
- clarification sur demande ambiguë,
- abstention lorsque la question est hors-sujet (preuves insuffisantes),
- respect de la limite d'appels d'outils (max_tool_calls),
- absence totale d'écriture de ticket lors de la phase de préparation.
"""
from __future__ import annotations

from pathlib import Path

from config.settings import Settings
from src.agents.workflow import classify_intent
from src.services.runtime import MaintiDocRuntime

MANUAL_PDF = Path(__file__).resolve().parent.parent / "data" / "documents" / "Manuel_Maintenance_SAN_Projet_Integrateur.pdf"


def test_intent_classifier_four_core_routes_and_ambiguity():
    assert classify_intent("Que signifie l'alarme AL-02 dans le manuel ?")[0] == "manual_question"
    assert classify_intent("Quel est l'historique des interventions sur SAN-LAB-2000 ?")[0] == "equipment_history"
    assert classify_intent("Peux-tu lister les tickets ouverts ?")[0] == "open_tickets"
    assert classify_intent("Préparer un ticket pour SAN-LAB-2000 suite à l'alerte AL-01")[0] == "ticket_preparation"
    assert classify_intent("aide")[0] == "ambiguous"


def test_langgraph_workflow_routes_abstention_and_limits(tmp_path: Path):
    settings = Settings(
        project_root=tmp_path,
        documents_dir=tmp_path / "documents",
        processed_dir=tmp_path / "processed",
        qdrant_path=tmp_path / "qdrant",
        demo_db_dir=tmp_path / "demo_maintenance",
        text_embedder="hashing",
        visual_embedder="fallback",
        llm_backend="extractive",
    )
    rt = MaintiDocRuntime(settings=settings)
    rt.indexing.index_pdf(MANUAL_PDF, document_id="SAN-MAN-001")

    # 1. Question sur le manuel -> citations valides
    r_man = rt.ask("Que signifie l'alarme AL-01 et quel composant est concerné ?")
    assert r_man["intent"] == "manual_question"
    assert r_man["status"] == "answered"
    assert len(r_man["citations"]) >= 1
    assert "AL-01" in r_man["answer"]

    # 2. Demande ambiguë -> clarification
    r_amb = rt.ask("problème")
    assert r_amb["intent"] == "ambiguous"
    assert r_amb["status"] == "needs_clarification"

    # 3. Question hors-sujet -> abstention (preuves insuffisantes)
    r_abs = rt.ask("Quelle est la recette traditionnelle de la tarte aux pommes caramélisées ?")
    assert r_abs["status"] == "abstained"
    assert r_abs["citations"] == []

    # 4. Historique équipement via MCP
    r_hist = rt.ask("Donne-moi l'historique des interventions de SAN-LAB-2000")
    assert r_hist["intent"] == "equipment_history"
    assert r_hist["status"] == "answered"
    assert "INC-104" in r_hist["answer"]

    # 5. Tickets ouverts via MCP
    r_open = rt.ask("Quels sont les tickets ouverts actuellement ?")
    assert r_open["intent"] == "open_tickets"
    assert r_open["status"] == "answered"
    assert "TKT-001" in r_open["answer"]

    # 6. Préparation de ticket -> DOIT s'arrêter en awaiting_human_validation sans créer le ticket
    before_count = len(rt.mcp_client.get_open_tickets()["tickets"])
    r_prep = rt.ask(
        "Préparer un ticket pour SAN-LAB-2000 : Alerte AL-04 sur volume VOL-DB à 92 %, analyse requise"
    )
    after_count = len(rt.mcp_client.get_open_tickets()["tickets"])
    assert r_prep["intent"] == "ticket_preparation"
    assert r_prep["status"] == "awaiting_human_validation"
    assert after_count == before_count  # aucune écriture sans validation humaine

    # 7. Limite d'appels d'outils respectée
    r_lim = rt.graph.invoke({"query": "Que signifie AL-03 ?", "tool_calls_count": 3, "max_tool_calls": 3})
    assert r_lim["status"] in ("abstained", "error")

    rt.close()
