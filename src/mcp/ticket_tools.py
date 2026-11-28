from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator

from config.settings import Settings, get_settings
from src.common.exceptions import SecurityError
from src.mcp.store import MCPStore
from src.security.input_validation import validate_ticket_text


class CreateTicketInput(BaseModel):
    equipment_id: str = Field(min_length=1, max_length=100)
    title: str = Field(min_length=3, max_length=200)
    description: str = Field(min_length=10, max_length=4000)
    priority: Literal["low", "medium", "high", "critical"] = "medium"
    evidence_refs: list[str] = Field(default_factory=list, max_length=20)
    idempotency_key: str | None = Field(default=None, max_length=120)

    @field_validator("equipment_id", "title", "description")
    @classmethod
    def _non_empty(cls, value: str) -> str:
        return value.strip()

    @field_validator("evidence_refs")
    @classmethod
    def _valid_refs(cls, value: list[str]) -> list[str]:
        return [str(v).strip() for v in value if str(v).strip()]


def prepare_ticket(payload: CreateTicketInput | dict, created_by: str = "agent",
                   settings: Settings | None = None) -> dict:
    """Crée un brouillon de ticket en attente de validation humaine (aucune action réelle)."""
    settings = settings or get_settings()
    data = payload if isinstance(payload, CreateTicketInput) else CreateTicketInput.model_validate(payload)
    store = MCPStore(settings)
    title = validate_ticket_text(data.title, 200)
    description = validate_ticket_text(data.description, 4000)
    return store.create_ticket_draft(
        equipment_id=data.equipment_id,
        title=title,
        description=description,
        priority=data.priority,
        evidence_refs=data.evidence_refs,
        idempotency_key=data.idempotency_key,
        created_by=created_by,
    )


def list_tickets(status: str | None = None, settings: Settings | None = None) -> list[dict]:
    settings = settings or get_settings()
    store = MCPStore(settings)
    tickets = store.open_tickets(status=status) if status else store.all_tickets()
    return tickets
