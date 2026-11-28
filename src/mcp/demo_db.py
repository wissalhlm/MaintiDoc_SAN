"""Base de démonstration locale (données fictives) pour les outils MCP.

Fichiers JSON dans data/demo_maintenance/ : equipment, history, tickets.
Toutes les données sont clairement fictives (SAN-LAB 2000 pédagogique).
"""
from __future__ import annotations

import json
import threading
from datetime import datetime, timezone
from pathlib import Path

from config.logging_config import get_logger

logger = get_logger(__name__)

_LOCK = threading.Lock()

DEFAULT_EQUIPMENT = [
    {"equipment_id": "SAN-LAB-2000", "name": "Baie SAN-LAB 2000 (fictive)", "site": "Laboratoire pédagogique",
     "controllers": ["A", "B"], "fabrics": ["FC-A", "FC-B"], "fictive": True},
    {"equipment_id": "SAN-LAB-2001", "name": "Baie SAN-LAB 2001 (fictive)", "site": "Laboratoire pédagogique",
     "controllers": ["A", "B"], "fabrics": ["FC-A", "FC-B"], "fictive": True},
]

DEFAULT_HISTORY = [
    {"incident_id": "INC-104", "equipment_id": "SAN-LAB-2000", "date": "2026-09-18",
     "asset": "Fabric A", "observation": "Perte temporaire de chemin HBA1 ; surveillance",
     "status": "closed", "fictive": True},
    {"incident_id": "INC-117", "equipment_id": "SAN-LAB-2000", "date": "2026-10-02",
     "asset": "Disque B03", "observation": "Pré-alerte ; examen du groupe de protection",
     "status": "closed", "fictive": True},
    {"incident_id": "INC-125", "equipment_id": "SAN-LAB-2000", "date": "2026-10-20",
     "asset": "Volume VOL-DB", "observation": "Capacité à 88 % ; analyse de tendance",
     "status": "closed", "fictive": True},
    {"incident_id": "INC-130", "equipment_id": "SAN-LAB-2000", "date": "2026-10-25",
     "asset": "Contrôleur B", "observation": "Événement non reproductible ; suivi",
     "status": "closed", "fictive": True},
]

DEFAULT_TICKETS = [
    {"ticket_id": "TKT-001", "equipment_id": "SAN-LAB-2000", "title": "Alerte AL-01 sur fabric A",
     "description": "Chemin FC dégradé sur HBA1, récurrence à vérifier",
     "priority": "medium", "status": "open", "created_at": "2026-10-26T09:00:00+00:00",
     "evidence_ids": ["P05-TAB01", "P03-IMG01"], "idempotency_key": "seed-tkt-001", "fictive": True},
    {"ticket_id": "TKT-002", "equipment_id": "SAN-LAB-2000", "title": "Disque B03 en pré-alerte",
     "description": "Examen du groupe de protection requis (INC-117)",
     "priority": "high", "status": "open", "created_at": "2026-10-27T10:30:00+00:00",
     "evidence_ids": ["P04-TAB01"], "idempotency_key": "seed-tkt-002", "fictive": True},
]


class DemoDB:
    def __init__(self, db_dir: Path):
        self.db_dir = Path(db_dir)
        self.db_dir.mkdir(parents=True, exist_ok=True)
        self._ensure("equipment.json", DEFAULT_EQUIPMENT)
        self._ensure("history.json", DEFAULT_HISTORY)
        self._ensure("tickets.json", DEFAULT_TICKETS)

    def _path(self, name: str) -> Path:
        return self.db_dir / name

    def _ensure(self, name: str, default: list) -> None:
        p = self._path(name)
        if not p.exists():
            p.write_text(json.dumps(default, ensure_ascii=False, indent=2), encoding="utf-8")
            logger.info("Base démo initialisée : %s", p)

    def _read(self, name: str) -> list:
        return json.loads(self._path(name).read_text(encoding="utf-8"))

    def _write(self, name: str, data: list) -> None:
        tmp = self._path(name).with_suffix(".tmp")
        tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(self._path(name))

    # -- lectures ------------------------------------------------------------
    def list_equipment(self) -> list[dict]:
        with _LOCK:
            return self._read("equipment.json")

    def get_equipment(self, equipment_id: str) -> dict | None:
        for eq in self.list_equipment():
            if eq["equipment_id"] == equipment_id:
                return eq
        return None

    def get_history(self, equipment_id: str) -> list[dict]:
        with _LOCK:
            rows = self._read("history.json")
        return sorted([r for r in rows if r["equipment_id"] == equipment_id],
                      key=lambda r: r["date"], reverse=True)

    def get_open_tickets(self, equipment_id: str | None = None) -> list[dict]:
        with _LOCK:
            rows = self._read("tickets.json")
        out = [r for r in rows if r.get("status") == "open"]
        if equipment_id:
            out = [r for r in out if r["equipment_id"] == equipment_id]
        return sorted(out, key=lambda r: r.get("created_at", ""), reverse=True)

    # -- écriture (idempotente) ------------------------------------------------
    def create_ticket(self, equipment_id: str, title: str, description: str,
                      priority: str, evidence_ids: list[str], idempotency_key: str) -> dict:
        """Crée un ticket sauf si la clé d'idempotence existe déjà."""
        with _LOCK:
            tickets = self._read("tickets.json")
            for t in tickets:
                if t.get("idempotency_key") == idempotency_key:
                    logger.info("Doublon évité (idempotence) : %s", t["ticket_id"])
                    return {**t, "deduplicated": True}
            n = len(tickets) + 1
            ticket = {
                "ticket_id": f"TKT-{n:03d}",
                "equipment_id": equipment_id,
                "title": title,
                "description": description,
                "priority": priority,
                "status": "open",
                "created_at": datetime.now(timezone.utc).isoformat(),
                "evidence_ids": evidence_ids,
                "idempotency_key": idempotency_key,
                "fictive": True,
            }
            tickets.append(ticket)
            self._write("tickets.json", tickets)
            logger.info("Ticket créé : %s", ticket["ticket_id"])
            return ticket
