"""Serveur MCP MaintiDoc (protocole MCP via stdio, SDK mcp>=2).

Expose trois outils avec séparation lecture / écriture, validation stricte
des paramètres, prévention des doublons par clé d'idempotence, journalisation
d'audit et garde-fou obligatoire de validation humaine pour create_ticket.

Les outils retournent des chaînes JSON pour rester compatibles avec le client
stdio historique (src.mcp.client) qui parse result.content[].text.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

from mcp.server.mcpserver import MCPServer

from config.logging_config import get_logger
from src.mcp.demo_db import DemoDB

logger = get_logger(__name__)

VALID_PRIORITIES = {"low", "medium", "high", "critical"}
EQUIPMENT_PATTERN = re.compile(r"^[A-Z0-9][A-Z0-9_-]{2,31}$")

mcp = MCPServer("maintidoc-san")


def _db() -> DemoDB:
    db_dir = Path(os.getenv(
        "MAINTIDOC_DEMO_DB_DIR",
        str(Path(__file__).resolve().parents[2] / "data" / "demo_maintenance"),
    ))
    return DemoDB(db_dir)


def _audit(operation_mode: str, tool_name: str, params: dict, status: str, detail: str = "") -> None:
    db_dir = _db().db_dir
    audit_path = db_dir / "mcp_audit.jsonl"
    entry = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "mode": operation_mode,  # READ | WRITE
        "tool": tool_name,
        "params": params,
        "status": status,
        "detail": detail,
    }
    try:
        with audit_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    except Exception as exc:
        logger.warning("Audit MCP impossible : %s", exc)


def compute_idempotency_key(equipment_id: str, title: str, description: str) -> str:
    norm = f"{equipment_id.strip().upper()}|{title.strip().lower()}|{description.strip().lower()[:200]}"
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()[:24]


def _json(payload: dict) -> str:
    return json.dumps(payload, ensure_ascii=False)


@mcp.tool()
def get_equipment_history(equipment_id: str = "SAN-LAB-2000") -> str:
    """[LECTURE] Historique des interventions d'un équipement SAN (base démo fictive)."""
    eq_id = (equipment_id or "").strip().upper()
    params = {"equipment_id": equipment_id}
    if not eq_id or not EQUIPMENT_PATTERN.match(eq_id):
        _audit("READ", "get_equipment_history", params, "error", "invalid_equipment_id")
        return _json({
            "ok": False,
            "mode": "READ",
            "error": f"Identifiant d'équipement invalide : '{equipment_id}'. Exemple attendu : SAN-LAB-2000.",
            "fictive_data": True,
        })

    db = _db()
    equipment = db.get_equipment(eq_id)
    if not equipment:
        known = [e["equipment_id"] for e in db.list_equipment()]
        _audit("READ", "get_equipment_history", params, "not_found", f"known={known}")
        return _json({
            "ok": False,
            "mode": "READ",
            "error": f"Équipement inconnu : {eq_id}",
            "known_equipment": known,
            "fictive_data": True,
        })

    interventions = db.get_history(eq_id)
    _audit("READ", "get_equipment_history", params, "ok", f"interventions={len(interventions)}")
    return _json({
        "ok": True,
        "mode": "READ",
        "equipment": equipment,
        "interventions": interventions,
        "interventions_count": len(interventions),
        "fictive_data": True,
    })


@mcp.tool()
def get_open_tickets(equipment_id: str = "") -> str:
    """[LECTURE] Tickets de maintenance actuellement ouverts (base démo fictive)."""
    eq_id = (equipment_id or "").strip().upper()
    params = {"equipment_id": equipment_id}
    if eq_id and not EQUIPMENT_PATTERN.match(eq_id):
        _audit("READ", "get_open_tickets", params, "error", "invalid_equipment_id")
        return _json({
            "ok": False,
            "mode": "READ",
            "error": f"Identifiant d'équipement invalide : '{equipment_id}'.",
            "fictive_data": True,
        })

    db = _db()
    tickets = db.get_open_tickets(eq_id or None)
    _audit("READ", "get_open_tickets", params, "ok", f"open={len(tickets)}")
    return _json({
        "ok": True,
        "mode": "READ",
        "tickets": tickets,
        "open_count": len(tickets),
        "fictive_data": True,
    })


@mcp.tool()
def create_ticket(
    equipment_id: str,
    title: str,
    description: str,
    priority: str = "medium",
    evidence_ids: list[str] | None = None,
    idempotency_key: str = "",
    human_confirmed: bool = False,
    confirmation_token: str = "",
) -> str:
    """[ÉCRITURE] Crée un ticket UNIQUEMENT après validation humaine explicite."""
    params = {
        "equipment_id": equipment_id,
        "title": title,
        "description": description,
        "priority": priority,
        "evidence_ids": evidence_ids or [],
        "idempotency_key": idempotency_key,
        "human_confirmed": bool(human_confirmed),
    }

    eq_id = (equipment_id or "").strip().upper()
    clean_title = (title or "").strip()
    clean_desc = (description or "").strip()
    prio = (priority or "medium").strip().lower()
    ev_ids = [str(x).strip() for x in (evidence_ids or []) if str(x).strip()]
    idem = (idempotency_key or "").strip() or compute_idempotency_key(eq_id, clean_title, clean_desc)

    db = _db()

    # 1. Validation stricte des paramètres
    if not eq_id or not EQUIPMENT_PATTERN.match(eq_id):
        _audit("WRITE", "create_ticket", params, "unknown_equipment")
        return _json({
            "ok": False,
            "mode": "WRITE",
            "status": "unknown_equipment",
            "error": f"Équipement inconnu ou identifiant invalide : '{equipment_id}'.",
            "fictive_data": True,
        })
    if db.get_equipment(eq_id) is None:
        known = [e["equipment_id"] for e in db.list_equipment()]
        _audit("WRITE", "create_ticket", params, "unknown_equipment")
        return _json({
            "ok": False,
            "mode": "WRITE",
            "status": "unknown_equipment",
            "error": f"Équipement inconnu : {eq_id}",
            "known_equipment": known,
            "fictive_data": True,
        })
    if not clean_title or len(clean_title) < 3 or len(clean_title) > 200:
        _audit("WRITE", "create_ticket", params, "missing_or_invalid_fields", "title")
        return _json({
            "ok": False,
            "mode": "WRITE",
            "status": "missing_or_invalid_fields",
            "error": "Le titre doit contenir entre 3 et 200 caractères.",
            "fictive_data": True,
        })
    if not clean_desc or len(clean_desc) < 10 or len(clean_desc) > 4000:
        _audit("WRITE", "create_ticket", params, "missing_or_invalid_fields", "description")
        return _json({
            "ok": False,
            "mode": "WRITE",
            "status": "missing_or_invalid_fields",
            "error": "La description doit contenir entre 10 et 4000 caractères.",
            "fictive_data": True,
        })
    if prio not in VALID_PRIORITIES:
        _audit("WRITE", "create_ticket", params, "missing_or_invalid_fields", "priority")
        return _json({
            "ok": False,
            "mode": "WRITE",
            "status": "missing_or_invalid_fields",
            "error": f"Priorité invalide : '{priority}'. Valeurs acceptées : {sorted(VALID_PRIORITIES)}.",
            "fictive_data": True,
        })

    # 2. Garde-fou absolu : validation humaine obligatoire côté serveur MCP
    if not human_confirmed or not str(confirmation_token).startswith("HUMAN-OK"):
        _audit("WRITE", "create_ticket", params, "awaiting_human_validation")
        return _json({
            "ok": False,
            "mode": "WRITE",
            "status": "awaiting_human_validation",
            "error": "Création refusée : confirmation humaine explicite requise (human_confirmed=True et jeton HUMAN-OK-*).",
            "fictive_data": True,
        })

    # 3. Création idempotente (dédoublonnage par clé + ticket identique ouvert)
    idem = idem or compute_idempotency_key(eq_id, clean_title, clean_desc)
    ticket = db.create_ticket(
        equipment_id=eq_id,
        title=clean_title,
        description=clean_desc,
        priority=prio,
        evidence_ids=ev_ids,
        idempotency_key=idem,
    )
    deduplicated = bool(ticket.pop("deduplicated", False))
    _audit("WRITE", "create_ticket", params, "created" if not deduplicated else "deduplicated", ticket["ticket_id"])
    return _json({
        "ok": True,
        "mode": "WRITE",
        "status": "created",
        "deduplicated": deduplicated,
        "ticket": ticket,
        "fictive_data": True,
    })


if __name__ == "__main__":
    mcp.run()
