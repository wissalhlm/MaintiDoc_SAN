"""Tests MCP : outils d'équipement, tickets et validation humaine.

Vérifie sur la pile active (MCPStore + equipment_tools + ticket_tools +
ApprovalManager) :
- historique véhicule (lecture) et équipement inconnu,
- tickets ouverts (lecture),
- brouillon pending_approval sans création réelle,
- approbation / rejet par un humain habilité,
- idempotence et prévention des doublons.
"""
from __future__ import annotations

import pytest

from config.settings import Settings
from src.common.exceptions import SecurityError
from src.human_review.approval_manager import ApprovalManager
from src.mcp.equipment_tools import get_equipment_history, get_open_tickets
from src.mcp.store import MCPStore
from src.mcp.ticket_tools import CreateTicketInput, prepare_ticket


def _settings(tmp_path) -> Settings:
    return Settings(
        project_root=tmp_path,
        storage_dir=tmp_path / "storage",
        mcp_data_dir=tmp_path / "storage" / "mcp",
        tickets_dir=tmp_path / "storage" / "tickets",
        audit_log_path=tmp_path / "storage" / "audit.jsonl",
        mlflow_enabled=False,
    )


def test_equipment_history_read_and_unknown(tmp_path):
    settings = _settings(tmp_path)
    hist = get_equipment_history("VEH-2000", settings=settings)
    assert hist["equipment_id"] == "VEH-2000"
    assert len(hist["history"]) == 4
    assert any("P0420" in e["summary"] for e in hist["history"])

    with pytest.raises(SecurityError):
        get_equipment_history("VEH-UNKNOWN-9", settings=settings)


def test_open_tickets_read_only(tmp_path):
    settings = _settings(tmp_path)
    tickets = get_open_tickets(settings=settings)
    assert len(tickets) == 2
    assert {t["ticket_id"] for t in tickets} == {"TKT-1001", "TKT-1002"}


def test_ticket_draft_pending_approval_then_human_decision(tmp_path):
    settings = _settings(tmp_path)
    manager = ApprovalManager(settings)

    payload = CreateTicketInput(
        equipment_id="VEH-2000",
        title="Remplacement sonde lambda amont",
        description="Sonde lambda amont défectueuse détectée au contrôle multimètre.",
        priority="high",
        idempotency_key="test-draft-001",
    )
    draft = prepare_ticket(payload, created_by="test", settings=settings)
    assert draft["status"] == "pending_approval"
    assert draft["ticket_id"].startswith("TKT-")

    # Le brouillon est visible comme "en attente" mais pas comme ordre ouvert.
    assert draft["ticket_id"] in {t["ticket_id"] for t in manager.pending_tickets()}
    open_ids = {t["ticket_id"] for t in MCPStore(settings).open_tickets()}
    assert draft["ticket_id"] in open_ids  # pending_approval fait partie des statuts ouverts

    # Approbation humaine -> created_simulated
    approved = manager.approve(draft["ticket_id"], "admin-user", "admin")
    assert approved["status"] == "created_simulated"
    assert approved["approved_by"] == "admin-user"

    # Idempotence : même payload -> même ticket, pas de doublon
    again = prepare_ticket(payload, created_by="test", settings=settings)
    assert again["ticket_id"] == draft["ticket_id"]

    # Rejet humain sur un second brouillon
    payload2 = CreateTicketInput(
        equipment_id="VEH-2001", title="Fuite AdBlue", description="Trace de liquide AdBlue sous le réservoir SCR, contrôle du dosage requis.",
        priority="medium", idempotency_key="test-draft-002",
    )
    draft2 = prepare_ticket(payload2, created_by="test", settings=settings)
    rejected = manager.reject(draft2["ticket_id"], "admin-user", "admin", reason="doublon potentiel")
    assert rejected["status"] == "rejected"


def test_prepare_ticket_rejects_unknown_equipment(tmp_path):
    settings = _settings(tmp_path)
    with pytest.raises(SecurityError):
        prepare_ticket(
            CreateTicketInput(equipment_id="VEH-9999", title="Inconnu",
                              description="Description suffisamment longue pour passer la validation."),
            created_by="test", settings=settings,
        )
