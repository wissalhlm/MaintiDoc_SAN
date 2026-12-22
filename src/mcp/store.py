from __future__ import annotations

import hashlib
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from config.settings import Settings, get_settings
from src.common.exceptions import SecurityError
from src.utils.helpers import read_json, write_json


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def compute_idempotency_key(equipment_id: str, title: str, description: str) -> str:
    norm = f"{equipment_id.strip().upper()}|{title.strip().lower()}|{description.strip().lower()[:200]}"
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()[:24]


class MCPStore:
    """Données simulées locales pour les outils MCP (équipements et tickets)."""

    def __init__(self, settings: Settings | None = None):
        self.settings = settings or get_settings()
        self.settings.mcp_data_dir.mkdir(parents=True, exist_ok=True)
        self.equipment_path = self.settings.mcp_data_dir / "equipment.json"
        self.tickets_path = self.settings.mcp_data_dir / "tickets.json"
        self._seed_if_empty()

    def _seed_if_empty(self) -> None:
        if not self.equipment_path.exists():
            write_json(self.equipment_path, {
                "VEH-2000": {
                    "equipment_id": "VEH-2000",
                    "name": "Utilitaire Ford Transit 2.0 TDCi 2020 (simulé)",
                    "brand": "Ford",
                    "model": "Transit 2.0 TDCi",
                    "year": 2020,
                    "history": [
                        {"event_id": "EVT-001", "occurred_at": "2026-09-14T08:15:00Z", "kind": "maintenance", "summary": "Vidange moteur et remplacement du filtre à huile effectués.", "severity": "info"},
                        {"event_id": "EVT-002", "occurred_at": "2026-10-02T14:40:00Z", "kind": "anomaly", "summary": "Voyant moteur allumé : défaut DTC P0420 (rendement catalyseur) détecté.", "severity": "warning"},
                        {"event_id": "EVT-003", "occurred_at": "2026-10-05T09:05:00Z", "kind": "maintenance", "summary": "Contrôle de la sonde lambda amont et relevé des mesures multimètre.", "severity": "info"},
                        {"event_id": "EVT-004", "occurred_at": "2026-10-18T16:20:00Z", "kind": "anomaly", "summary": "Bruit de fonctionnement du compresseur de climatisation signalé par le client.", "severity": "warning"},
                    ],
                },
                "VEH-2001": {
                    "equipment_id": "VEH-2001",
                    "name": "Citroën Berlingo 1.6 BlueHDi 2019 (simulé)",
                    "brand": "Citroën",
                    "model": "Berlingo 1.6 BlueHDi",
                    "year": 2019,
                    "history": [
                        {"event_id": "EVT-101", "occurred_at": "2026-10-11T10:30:00Z", "kind": "anomaly", "summary": "Fuite d'AdBlue détectée au niveau du réservoir SCR.", "severity": "warning"},
                    ],
                },
            })
        if not self.tickets_path.exists():
            write_json(self.tickets_path, [
                {"ticket_id": "TKT-1001", "equipment_id": "VEH-2000", "title": "Voyant moteur allumé — diagnostic DTC P0420", "description": "Le voyant moteur est allumé ; lecture et effacement des codes défaut à planifier.", "priority": "high", "status": "open", "created_at": _now(), "updated_at": _now()},
                {"ticket_id": "TKT-1002", "equipment_id": "VEH-2001", "title": "Fuite AdBlue réservoir SCR", "description": "Trace de liquide AdBlue sous le réservoir ; contrôle du circuit et du dosage.", "priority": "medium", "status": "in_progress", "created_at": _now(), "updated_at": _now()},
            ])

    def _read_equipment(self) -> dict[str, Any]:
        return read_json(self.equipment_path)

    def _write_equipment(self, data: dict[str, Any]) -> None:
        write_json(self.equipment_path, data)

    def _read_tickets(self) -> list[dict[str, Any]]:
        data = read_json(self.tickets_path)
        return data if isinstance(data, list) else []

    def _write_tickets(self, tickets: list[dict[str, Any]]) -> None:
        write_json(self.tickets_path, tickets)

    def get_equipment(self, equipment_id: str) -> dict[str, Any] | None:
        return self._read_equipment().get(equipment_id)

    def _equipment_exists(self, equipment_id: str) -> bool:
        """Véhicule connu : equipment.json (legacy) ou base SQLite MCP."""
        if self.get_equipment(equipment_id) is not None:
            return True
        try:
            from src.mcp.demo_db import DemoDB
            db_path = Path(self.settings.mcp_data_dir) / "maintidoc_demo.db"
            return DemoDB(db_path).get_vehicle(equipment_id) is not None
        except Exception:
            return False

    def equipment_history(self, equipment_id: str) -> dict[str, Any]:
        equipment = self.get_equipment(equipment_id)
        if equipment is None:
            raise SecurityError(f"Équipement inconnu : {equipment_id}")
        return {"equipment_id": equipment_id, "equipment": equipment.get("name"), "history": equipment.get("history", [])}

    def open_tickets(self, equipment_id: str | None = None, status: str | None = None) -> list[dict[str, Any]]:
        tickets = self._read_tickets()
        open_statuses = {"open", "in_progress", "pending_approval", "approved", "created_simulated"}
        result = [t for t in tickets if t.get("status") in open_statuses]
        if equipment_id:
            result = [t for t in result if t.get("equipment_id") == equipment_id]
        if status:
            result = [t for t in result if t.get("status") == status]
        return result

    def all_tickets(self) -> list[dict[str, Any]]:
        return self._read_tickets()

    def find_ticket_by_idempotency(self, key: str | None) -> dict[str, Any] | None:
        if not key:
            return None
        for ticket in self._read_tickets():
            if ticket.get("idempotency_key") == key:
                return ticket
        return None

    def create_ticket_draft(self, equipment_id: str, title: str, description: str, priority: str,
                            evidence_refs: list[str] | None = None, idempotency_key: str | None = None,
                            created_by: str = "agent") -> dict[str, Any]:
        if not self._equipment_exists(equipment_id):
            raise SecurityError(f"Équipement inconnu : {equipment_id}")
        existing = self.find_ticket_by_idempotency(idempotency_key)
        if existing:
            same = (existing.get("equipment_id") == equipment_id and existing.get("title") == title
                    and existing.get("description") == description and existing.get("priority") == priority)
            if not same:
                raise SecurityError("Clé d'idempotence réutilisée avec un contenu différent.")
            return existing
        ticket = {
            "ticket_id": f"TKT-{uuid.uuid4().hex[:8].upper()}",
            "equipment_id": equipment_id,
            "title": title,
            "description": description,
            "priority": priority,
            "status": "pending_approval",
            "evidence_refs": evidence_refs or [],
            "created_by": created_by,
            "approved_by": None,
            "idempotency_key": idempotency_key,
            "created_at": _now(),
            "updated_at": _now(),
        }
        tickets = self._read_tickets()
        tickets.append(ticket)
        self._write_tickets(tickets)
        return ticket

    def update_ticket(self, ticket_id: str, **fields: Any) -> dict[str, Any]:
        tickets = self._read_tickets()
        for ticket in tickets:
            if ticket.get("ticket_id") == ticket_id:
                ticket.update(fields)
                ticket["updated_at"] = _now()
                self._write_tickets(tickets)
                return ticket
        raise SecurityError(f"Ticket inconnu : {ticket_id}")
