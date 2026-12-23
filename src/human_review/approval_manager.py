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
        """Approbation humaine -> création RÉELLE de l'ordre via le serveur MCP.

        Le client MCP émet le jeton HMAC lié à l'approbateur et au contenu
        exact ; le serveur revérifie RBAC, jeton et idempotence. La clé
        d'idempotence du brouillon est réutilisée -> pas de doublon même en
        cas de double appel. Une fois approuvé, le statut n'est plus
        pending_approval : toute seconde approbation est refusée.
        """
        self._require_admin(actor_role)
        ticket = self._require_pending(ticket_id)

        from src.mcp.client import MaintiDocMCPClient
        db_path = Path(self.settings.mcp_data_dir) / "maintidoc_demo.db"
        client = MaintiDocMCPClient(
            user_id=actor,
            roles=[actor_role],
            db_path=db_path,
            secret=getattr(self.settings, "approval_hmac_secret", "") or None,
        )
        idem = ticket.get("idempotency_key") or f"draft-{ticket_id}"
        res = client.create_ticket_approved(
            equipment_id=ticket.get("equipment_id") or "",
            title=ticket.get("title") or "",
            description=ticket.get("description") or "",
            idempotency_key=idem,
            priority=ticket.get("priority") or "medium",
        )
        if not res.get("ok"):
            self.audit.log("ticket_approve_mcp_failed", actor=actor, ticket_id=ticket_id,
                           error=str(res.get("error"))[:200])
            raise SecurityError(
                f"Approbation impossible : création MCP refusée ({res.get('error', 'erreur inconnue')}).")
        order = res.get("order") or res.get("ticket") or {}

        updated = self.store.update_ticket(
            ticket_id, status="created_simulated", approved_by=actor,
            mcp_order_id=order.get("order_id"),
            mcp_deduplicated=bool(res.get("deduplicated")))
        self.audit.log("ticket_approved", actor=actor, ticket_id=ticket_id,
                       mcp_order_id=order.get("order_id"))
        return updated

    def reject(self, ticket_id: str, actor: str, actor_role: str, reason: str | None = None) -> dict[str, Any]:
        self._require_admin(actor_role)
        self._require_pending(ticket_id)
        updated = self.store.update_ticket(ticket_id, status="rejected", approved_by=actor,
                                           rejection_reason=reason or "Refusé par l'utilisateur")
        self.audit.log("ticket_rejected", actor=actor, ticket_id=ticket_id, reason=reason)
        return updated
