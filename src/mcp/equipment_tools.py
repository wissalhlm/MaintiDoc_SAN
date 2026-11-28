from __future__ import annotations

from pydantic import BaseModel, Field

from config.settings import Settings
from src.common.exceptions import SecurityError
from src.mcp.store import MCPStore


class EquipmentHistoryInput(BaseModel):
    equipment_id: str = Field(min_length=1, max_length=100)


class OpenTicketsInput(BaseModel):
    equipment_id: str | None = Field(default=None, max_length=100)
    status: str | None = Field(default=None, max_length=50)


def get_equipment_history(equipment_id: str, settings: Settings | None = None) -> dict:
    store = MCPStore(settings)
    return store.equipment_history(equipment_id.strip())


def get_open_tickets(equipment_id: str | None = None, status: str | None = None,
                     settings: Settings | None = None) -> list[dict]:
    store = MCPStore(settings)
    if status and status not in {"open", "in_progress", "pending_approval", "approved", "rejected", "created_simulated"}:
        raise SecurityError(f"Statut de ticket invalide : {status}")
    return store.open_tickets(equipment_id=equipment_id, status=status)
