"""Tests Étape 4 : Connexion réelle Client <-> Serveur MCP (stdio).

Vérifie :
- négociation MCP réelle et liste des 3 outils obligatoires,
- consultation de l'historique (lecture) et gestion d'équipement inconnu,
- consultation des tickets ouverts (lecture),
- séparation lecture / écriture côté client MCP,
- blocage strict de create_ticket tant que human_confirmed != True,
- création effective après confirmation humaine explicite,
- prévention des créations en double (idempotence et ticket ouvert similaire),
- journal d'audit MCP écrit sur disque.
"""
from __future__ import annotations

from pathlib import Path

from src.mcp.client import MaintiDocMCPClient
from src.mcp.demo_db import DemoDB


def test_real_mcp_stdio_tools_human_validation_and_deduplication(tmp_path: Path):
    project_root = Path(__file__).resolve().parent.parent
    demo_dir = tmp_path / "demo_maintenance"
    DemoDB(demo_dir)

    client = MaintiDocMCPClient(project_root=project_root, demo_db_dir=demo_dir)

    # 1. Connexion réelle au serveur MCP et découverte des 3 outils
    tools = client.list_tools()
    tool_names = {t["name"] for t in tools}
    assert {"get_equipment_history", "get_open_tickets", "create_ticket"}.issubset(tool_names)

    # 2. get_equipment_history()
    hist = client.get_equipment_history("SAN-LAB-2000")
    assert hist["ok"] is True
    assert hist["mode"] == "READ"
    assert hist["interventions_count"] == 4

    hist_unknown = client.get_equipment_history("SAN-UNKNOWN-9999")
    assert hist_unknown["ok"] is False
    assert "SAN-LAB-2000" in hist_unknown["known_equipment"]

    # 3. get_open_tickets()
    open_before = client.get_open_tickets()
    assert open_before["ok"] is True
    assert open_before["open_count"] == 2

    # 4. Séparation lecture / écriture côté client (allow_write=False par défaut)
    blocked_client = client.call_tool(
        "create_ticket",
        {"equipment_id": "SAN-LAB-2000", "title": "Test blocage", "description": "Description suffisamment longue"},
        allow_write=False,
    )
    assert blocked_client["ok"] is False
    assert blocked_client["status"] == "write_blocked_by_client"

    # 5. Règle obligatoire côté serveur MCP : refus si human_confirmed=False
    blocked_server = client.create_ticket_confirmed(
        equipment_id="SAN-LAB-2000",
        title="Contrôle préventif contrôleur B",
        description="Vérification suite à événement INC-130 sur le contrôleur B.",
        priority="medium",
        evidence_ids=["P06-TAB01"],
        human_confirmed=False,
        confirmation_token="",
    )
    assert blocked_server["ok"] is False
    assert blocked_server["status"] == "awaiting_human_validation"
    assert client.get_open_tickets()["open_count"] == 2

    # 6. Création effective APRÈS confirmation humaine explicite
    created = client.create_ticket_confirmed(
        equipment_id="SAN-LAB-2000",
        title="Contrôle préventif contrôleur B",
        description="Vérification suite à événement INC-130 sur le contrôleur B.",
        priority="medium",
        evidence_ids=["P06-TAB01"],
        human_confirmed=True,
        confirmation_token="HUMAN-OK-TEST01",
    )
    assert created["ok"] is True
    assert created["status"] == "created"
    assert created["ticket"]["ticket_id"] == "TKT-003"
    assert client.get_open_tickets()["open_count"] == 3

    # 7. Prévention des doublons : même demande confirmée une 2e fois -> pas de TKT-004
    dup = client.create_ticket_confirmed(
        equipment_id="SAN-LAB-2000",
        title="Contrôle préventif contrôleur B",
        description="Vérification suite à événement INC-130 sur le contrôleur B.",
        priority="medium",
        evidence_ids=["P06-TAB01"],
        human_confirmed=True,
        confirmation_token="HUMAN-OK-TEST02",
    )
    assert dup["ok"] is True
    assert dup["deduplicated"] is True
    assert dup["ticket"]["ticket_id"] == "TKT-003"
    assert client.get_open_tickets()["open_count"] == 3

    # 8. Traçabilité : audit serveur + traces client
    audit_file = demo_dir / "mcp_audit.jsonl"
    assert audit_file.exists()
    assert len(audit_file.read_text(encoding="utf-8").splitlines()) >= 5
    assert len(client.traces) >= 5
