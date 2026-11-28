from __future__ import annotations

from pathlib import Path
from typing import Any

from config.settings import Settings, get_settings
from src.common.exceptions import ApprovalRequiredError, SecurityError
from src.mcp.store import MCPStore
from src.security.audit_logger import AuditLogger
from src.security.input_validation import validate_ticket_text


class ApprovalManager:
    """Validation humaine obligatoire avant toute création effective de ticket simulé."""

    def __init__(self, settings: Settings | None = None):
        self.settings = settings or get_settings()
        self.store = MCPStore(self.settings)
        self.audit = AuditLogger(self.settings.audit_log_path)

    def pending_tickets(self) -> list[dict[str, Any]]:
        return [t for t in self.store.all_tickets() if t.get("status") == "pending_approval"]

    def get_ticket(self, ticket_id: str) -> dict[str, Any]:
        for ticket in self.store.all_tickets():
            if ticket.get("ticket_id") == ticket_id:
                return ticket
        raise SecurityError(f"Ticket inconnu : {ticket_id}")

    def _require_pending(self, ticket_id: str) -> dict[str, Any]:
        ticket = self.get_ticket(ticket_id)
        if ticket.get("status") != "pending_approval":
            raise ApprovalRequiredError(f"Le ticket {ticket_id} n'est pas en attente de validation.")
        return ticket

    @staticmethod
    def _require_admin(actor_role: str) -> None:
        # La validation des tickets est réservée au rôle admin, indépendamment de l'UI.
        if (actor_role or "").strip().lower() != "admin":
            raise SecurityError("Seul un administrateur peut modifier, approuver ou rejeter un ticket.")

    def update_draft(self, ticket_id: str, actor: str, actor_role: str, title: str | None = None,
                     description: str | None = None, priority: str | None = None,
                     evidence_refs: list[str] | None = None) -> dict[str, Any]:
        self._require_admin(actor_role)
        self._require_pending(ticket_id)
        fields: dict[str, Any] = {}
        if title is not None:
            fields["title"] = validate_ticket_text(title, 200)
        if description is not None:
            fields["description"] = validate_ticket_text(description, 4000)
        if priority is not None:
            if priority not in {"low", "medium", "high", "critical"}:
                raise SecurityError("Priorité invalide.")
            fields["priority"] = priority
        if evidence_refs is not None:
            fields["evidence_refs"] = [str(r).strip() for r in evidence_refs if str(r).strip()]
        updated = self.store.update_ticket(ticket_id, **fields)
        self.audit.log("ticket_draft_updated", actor=actor, ticket_id=ticket_id, fields=sorted(fields))
        return updated

    def approve(self, ticket_id: str, actor: str, actor_role: str) -> dict[str, Any]:
        self._require_admin(actor_role)
        self._require_pending(ticket_id)
        updated = self.store.update_ticket(ticket_id, status="created_simulated", approved_by=actor)
        self.audit.log("ticket_approved", actor=actor, ticket_id=ticket_id)
        return updated

    def reject(self, ticket_id: str, actor: str, actor_role: str, reason: str | None = None) -> dict[str, Any]:
        self._require_admin(actor_role)
        self._require_pending(ticket_id)
        updated = self.store.update_ticket(ticket_id, status="rejected", approved_by=actor,
                                           rejection_reason=reason or "Refusé par l'utilisateur")
        self.audit.log("ticket_rejected", actor=actor, ticket_id=ticket_id, reason=reason)
        return updated
