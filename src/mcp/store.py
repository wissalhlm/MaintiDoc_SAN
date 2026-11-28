from __future__ import annotations

import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from config.settings import Settings, get_settings
from src.common.exceptions import SecurityError
from src.utils.helpers import read_json, write_json


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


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
                "SAN-LAB-2000": {
                    "equipment_id": "SAN-LAB-2000",
                    "name": "Baie de stockage SAN-LAB 2000 (simulée)",
                    "controllers": ["CTRL-A", "CTRL-B"],
                    "fabrics": ["FC-FABRIC-A", "FC-FABRIC-B"],
                    "history": [
                        {"event_id": "EVT-001", "occurred_at": "2026-10-02T08:15:00Z", "kind": "info", "summary": "Contrôleur A redémarré après maintenance planifiée.", "severity": "info"},
                        {"event_id": "EVT-002", "occurred_at": "2026-10-11T14:40:00Z", "kind": "anomaly", "summary": "Voyant orange observé sur le contrôleur B ; chemin FC dégradé signalé.", "severity": "warning"},
                        {"event_id": "EVT-003", "occurred_at": "2026-10-12T09:05:00Z", "kind": "maintenance", "summary": "Vérification des chemins FC A/B et zoning LUN.", "severity": "info"},
                    ],
                },
                "SAN-LAB-2000-CTRL-B": {
                    "equipment_id": "SAN-LAB-2000-CTRL-B",
                    "name": "Contrôleur B SAN-LAB 2000 (simulé)",
                    "controllers": ["CTRL-B"],
                    "fabrics": ["FC-FABRIC-B"],
                    "history": [
                        {"event_id": "EVT-101", "occurred_at": "2026-10-11T14:40:00Z", "kind": "anomaly", "summary": "Indicateur orange : chemin FC dégradé.", "severity": "warning"},
                    ],
                },
            })
        if not self.tickets_path.exists():
            write_json(self.tickets_path, [
                {"ticket_id": "TKT-1001", "equipment_id": "SAN-LAB-2000", "title": "Chemin FC dégradé", "description": "Un chemin Fibre Channel est dégradé sur le fabric B.", "priority": "high", "status": "open", "created_at": _now(), "updated_at": _now()},
                {"ticket_id": "TKT-1002", "equipment_id": "SAN-LAB-2000-CTRL-B", "title": "Surveillance voyant orange", "description": "Suivre l'indicateur orange du contrôleur B.", "priority": "medium", "status": "in_progress", "created_at": _now(), "updated_at": _now()},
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

    def equipment_history(self, equipment_id: str) -> dict[str, Any]:
        equipment = self.get_equipment(equipment_id)
        if equipment is None:
            raise SecurityError(f"Équipement inconnu : {equipment_id}")
        return {"equipment_id": equipment_id, "equipment": equipment.get("name"), "history": equipment.get("history", [])}

    def open_tickets(self, equipment_id: str | None = None, status: str | None = None) -> list[dict[str, Any]]:
        tickets = self._read_tickets()
        open_statuses = {"open", "in_progress", "pending_approval", "approved"}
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
        if self.get_equipment(equipment_id) is None:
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
