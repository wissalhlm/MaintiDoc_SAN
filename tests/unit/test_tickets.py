import pytest

from src.common.exceptions import ApprovalRequiredError, SecurityError
from src.human_review.approval_manager import ApprovalManager
from src.mcp.ticket_tools import CreateTicketInput, prepare_ticket


def test_ticket_requires_equipment_and_idempotency(tmp_settings):
    payload = CreateTicketInput(equipment_id="SAN-LAB-2000", title="Test ticket",
                                description="Description suffisamment longue", priority="high",
                                idempotency_key="key-1")
    first = prepare_ticket(payload, created_by="test", settings=tmp_settings)
    second = prepare_ticket(payload, created_by="test", settings=tmp_settings)
    assert first["ticket_id"] == second["ticket_id"]
    assert first["status"] == "pending_approval"
    with pytest.raises(SecurityError):
        prepare_ticket(CreateTicketInput(equipment_id="UNKNOWN", title="Bad", description="Description suffisamment longue"), created_by="test", settings=tmp_settings)


def test_ticket_approval_flow(tmp_settings):
    manager = ApprovalManager(tmp_settings)
    ticket = prepare_ticket(CreateTicketInput(equipment_id="SAN-LAB-2000", title="Approve me",
                                              description="Description suffisamment longue",
                                              idempotency_key="key-2"), created_by="test", settings=tmp_settings)
    approved = manager.approve(ticket["ticket_id"], actor="admin", actor_role="admin")
    assert approved["status"] == "created_simulated"
    assert approved["approved_by"] == "admin"
    with pytest.raises(ApprovalRequiredError):
        manager.approve(ticket["ticket_id"], actor="admin", actor_role="admin")


def test_ticket_approval_requires_admin_role(tmp_settings):
    manager = ApprovalManager(tmp_settings)
    ticket = prepare_ticket(CreateTicketInput(equipment_id="SAN-LAB-2000", title="Tech cannot approve",
                                              description="Description suffisamment longue",
                                              idempotency_key="key-tech"), created_by="test", settings=tmp_settings)
    with pytest.raises(SecurityError):
        manager.approve(ticket["ticket_id"], actor="tech", actor_role="technician")
    with pytest.raises(SecurityError):
        manager.reject(ticket["ticket_id"], actor="tech", actor_role="technician")
    with pytest.raises(SecurityError):
        manager.update_draft(ticket["ticket_id"], actor="tech", actor_role="technician", title="Hack")
    assert manager.get_ticket(ticket["ticket_id"])["status"] == "pending_approval"
