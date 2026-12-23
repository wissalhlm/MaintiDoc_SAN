"""Tests Phase 2 — Serveur et client MCP (noms canoniques de la spec).

Outils exposés : get_equipment_history, get_open_tickets, create_ticket.
Vérifie : connexion, découverte (list_tools), lecture historique/tickets,
refus sans jeton d'approbation, création après approbation, approbation non
autorisée refusée, idempotence (pas de doublons), traçabilité (audit +
métadonnées client) et robustesse face aux coupures/erreurs serveur.
"""
from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path

import pytest

from config.settings import Settings
from src.common.exceptions import ApprovalRequiredError, SecurityError
from src.human_review.approval_manager import ApprovalManager
from src.mcp.approval_token import issue_approval_token
from src.mcp.client import MaintiDocMCPClient
from src.mcp.demo_db import DemoDB
from src.mcp.store import MCPStore

SECRET = "test-hmac-secret-dev-only"
EXPECTED_TOOLS = {"get_equipment_history", "get_open_tickets", "create_ticket"}


@pytest.fixture()
def mcp_env(tmp_path, monkeypatch):
    monkeypatch.delenv("MAINTIDOC_MCP_URL", raising=False)  # force stdio
    monkeypatch.setenv("MAINTIDOC_APPROVAL_HMAC_SECRET", SECRET)
    db_path = tmp_path / "mcp" / "maintidoc_demo.db"
    DemoDB(db_path)  # seed déterministe
    return db_path


def _client(db_path: Path, user_id: str = "tech-1", roles=("technicien",), **kw) -> MaintiDocMCPClient:
    return MaintiDocMCPClient(user_id=user_id, roles=list(roles),
                              db_path=db_path, secret=SECRET, **kw)


# ---------------------------------------------------------------- connexion --
def test_connection_and_tool_discovery(mcp_env):
    client = _client(mcp_env)
    tools = client.list_tools()
    assert set(tools) == EXPECTED_TOOLS
    # Un appel réel fonctionne (connexion stdio établie)
    res = client.get_open_tickets()
    assert res["ok"] is True


def test_unknown_tool_refused_client_side(mcp_env):
    client = _client(mcp_env)
    res = client.call_tool("drop_database", {})
    assert res["ok"] is False
    assert "inconnu" in res["error"].lower()


# ------------------------------------------------------------------ lectures --
def test_equipment_history(mcp_env):
    res = _client(mcp_env, roles=("admin",)).get_equipment_history("VEH-2000")
    assert res["ok"] is True
    assert res["vehicle"]["vehicle_id"] == "VEH-2000"
    assert len(res["interventions"]) >= 3
    assert any("P0420" in i["summary"] for i in res["interventions"])


def test_open_tickets_all_and_filtered(mcp_env):
    client = _client(mcp_env, roles=("admin",))
    all_res = client.get_open_tickets()
    assert all_res["ok"] is True
    assert all_res["open_count"] >= 5
    one = client.get_open_tickets("VEH-2000")
    assert one["ok"] is True
    assert all(o["vehicle_id"] == "VEH-2000" for o in one["orders"])


def test_read_denied_without_role(mcp_env):
    res = _client(mcp_env, roles=("inconnu",)).get_equipment_history("VEH-2000")
    assert res["ok"] is False


# ------------------------------------------------------- approbation / écriture
def _ticket_args(**over):
    args = {"equipment_id": "VEH-2000", "title": "Remplacement sonde lambda amont",
            "description": "Sonde lambda amont HS détectée au multimètre.",
            "idempotency_key": "p2-idem-1"}
    args.update(over)
    return args


def test_create_ticket_refused_without_approval(mcp_env):
    args = _ticket_args(approval_token="", idempotency_key="p2-no-token")
    res = _client(mcp_env, roles=("admin",)).call_tool("create_ticket", args, allow_write=True)
    assert res["ok"] is False
    assert res.get("status") == "approval_token_invalid"


def test_create_ticket_refused_for_wrong_user_token(mcp_env):
    args = _ticket_args(idempotency_key="p2-wrong-user")
    args["approval_token"] = issue_approval_token(
        "autre-user", args["equipment_id"], args["title"], args["description"], SECRET)
    res = _client(mcp_env, user_id="tech-1", roles=("admin",)).call_tool(
        "create_ticket", args, allow_write=True)
    assert res["ok"] is False
    assert res.get("status") == "approval_token_invalid"


def test_create_ticket_refused_for_reader_role(mcp_env):
    client = _client(mcp_env, user_id="reader-1", roles=("lecteur",))
    res = client.create_ticket_approved(
        equipment_id="VEH-2000", title="Titre valide ici",
        description="Description suffisamment longue pour validation.",
        idempotency_key="p2-reader")
    assert res["ok"] is False


def test_create_ticket_after_approval_and_idempotence(mcp_env):
    client = _client(mcp_env, user_id="tech-1", roles=("admin",))
    res = client.create_ticket_approved(
        equipment_id="VEH-2000", title="Remplacement sonde lambda amont",
        description="Sonde lambda amont HS détectée au multimètre.",
        idempotency_key="p2-ok-1", priority="high")
    assert res["ok"] is True
    assert res["status"] == "created"
    order_id = res["order"]["order_id"]
    assert res["order"]["priority"] == "high"

    # Idempotence : même clé -> même ordre, aucun doublon en base.
    res2 = client.create_ticket_approved(
        equipment_id="VEH-2000", title="Remplacement sonde lambda amont",
        description="Sonde lambda amont HS détectée au multimètre.",
        idempotency_key="p2-ok-1", priority="high")
    assert res2["ok"] is True
    assert res2["deduplicated"] is True
    assert res2["order"]["order_id"] == order_id
    count = sqlite3.connect(str(mcp_env)).execute(
        "SELECT COUNT(*) FROM repair_orders WHERE idempotency_key='p2-ok-1'").fetchone()[0]
    assert count == 1

    # Visible dans les tickets ouverts.
    orders = client.get_open_tickets("VEH-2000")
    assert order_id in {o["order_id"] for o in orders["orders"]}


# ------------------------------------------------------------------- alias --
def test_legacy_tool_names_and_args_still_work(mcp_env):
    client = _client(mcp_env, roles=("admin",))
    hist = client.call_tool("get_vehicle_history", {"vehicle_id": "VEH-2000"})
    assert hist["ok"] is True
    orders = client.call_tool("get_open_repair_orders", {"vehicle_id": ""})
    assert orders["ok"] is True
    res = client.create_repair_order_approved(
        vehicle_id="VEH-2000", title="Alias legacy ordre",
        description="Description suffisamment longue pour l'alias.",
        idempotency_key="p2-alias")
    assert res["ok"] is True


# ---------------------------------------------------------------- traçabilité
def test_traceability_audit_and_client_meta(mcp_env):
    client = _client(mcp_env, user_id="tech-1", roles=("admin",))
    client.get_equipment_history("VEH-2000")
    client.create_ticket_approved(
        equipment_id="VEH-2000", title="Traçabilité ordre",
        description="Description suffisamment longue pour traçabilité.",
        idempotency_key="p2-trace")
    meta = client.last_call_meta
    assert meta["tool"] == "create_ticket"
    assert meta["user_id"] == "tech-1"
    assert meta["ok"] is True
    assert meta["latency_ms"] >= 0

    audit_path = mcp_env.parent / "mcp_audit.jsonl"
    assert audit_path.exists()
    entries = [json.loads(l) for l in audit_path.read_text(encoding="utf-8").splitlines()]
    tools = {e["tool"] for e in entries}
    assert {"get_equipment_history", "create_ticket"} <= tools
    created = [e for e in entries if e["tool"] == "create_ticket" and e["status"] == "created"]
    assert created and created[0]["caller"] == "tech-1"
    # Jamais de contenu métier en clair dans l'audit.
    raw = audit_path.read_text(encoding="utf-8")
    assert "Traçabilité ordre" not in raw
    assert "Description suffisamment" not in raw


# ------------------------------------------------------- erreurs / coupures --
def test_unreachable_server_returns_structured_error(mcp_env, tmp_path):
    client = MaintiDocMCPClient(
        user_id="tech-1", roles=["admin"],
        server_script=tmp_path / "nexiste_pas.py",
        db_path=mcp_env, secret=SECRET, timeout=5, max_retries=0)
    res = client.get_open_tickets()
    assert res["ok"] is False
    assert "injoignable" in res["error"].lower() or "error" in res


def test_unreachable_http_url_returns_structured_error(mcp_env):
    client = MaintiDocMCPClient(
        user_id="tech-1", roles=["admin"], db_path=mcp_env, secret=SECRET,
        url="http://127.0.0.1:9/mcp", timeout=5, max_retries=0)
    res = client.get_equipment_history("VEH-2000")
    assert res["ok"] is False


def test_hanging_server_times_out(mcp_env, tmp_path):
    fake = tmp_path / "fake_server.py"
    fake.write_text("import time\ntime.sleep(120)\n", encoding="utf-8")
    client = MaintiDocMCPClient(
        user_id="tech-1", roles=["admin"], server_script=fake,
        db_path=mcp_env, secret=SECRET, timeout=2, max_retries=0)
    t0 = time.perf_counter()
    res = client.get_open_tickets()
    assert res["ok"] is False
    assert time.perf_counter() - t0 < 30  # n'attend pas les 120 s


# ------------------------------------------------ brouillon -> approbation -> MCP
def _settings(tmp_path: Path) -> Settings:
    return Settings(
        project_root=tmp_path,
        storage_dir=tmp_path / "storage",
        mcp_data_dir=tmp_path / "storage" / "mcp",
        tickets_dir=tmp_path / "storage" / "tickets",
        audit_log_path=tmp_path / "storage" / "audit.jsonl",
        auth_users_path=tmp_path / "storage" / "auth_users.json",
        approval_hmac_secret=SECRET,
        mlflow_enabled=False,
    )


def test_draft_approval_creates_order_via_mcp_and_blocks_double(tmp_path, monkeypatch):
    monkeypatch.delenv("MAINTIDOC_MCP_URL", raising=False)
    settings = _settings(tmp_path)
    settings.ensure_dirs()
    store = MCPStore(settings)
    draft = store.create_ticket_draft(
        equipment_id="VEH-2000",
        title="Panne vibration direction",
        description="Vibration anormale au volant signalée par le client.",
        priority="high",
        idempotency_key="p2-draft-1",
        created_by="agent",
    )
    assert draft["status"] == "pending_approval"

    manager = ApprovalManager(settings)
    approved = manager.approve(draft["ticket_id"], "admin-user", "admin")
    assert approved["status"] == "created_simulated"
    assert approved["approved_by"] == "admin-user"
    assert approved.get("mcp_order_id", "").startswith("TKT-")

    # Anti double-validation : une seconde approbation est refusée.
    with pytest.raises(ApprovalRequiredError):
        manager.approve(draft["ticket_id"], "admin-user", "admin")

    # L'ordre existe réellement dans la base MCP (SQLite), une seule fois.
    db = DemoDB(settings.mcp_data_dir / "maintidoc_demo.db")
    orders = [o for o in db.get_open_orders("VEH-2000")
              if o.get("idempotency_key") == "p2-draft-1"]
    assert len(orders) == 1
    assert orders[0]["order_id"] == approved["mcp_order_id"]
    assert orders[0]["priority"] == "high"


def test_approval_requires_admin_role(tmp_path, monkeypatch):
    monkeypatch.delenv("MAINTIDOC_MCP_URL", raising=False)
    settings = _settings(tmp_path)
    settings.ensure_dirs()
    store = MCPStore(settings)
    draft = store.create_ticket_draft(
        equipment_id="VEH-2000", title="Titre valide",
        description="Description suffisamment longue.",
        priority="low", idempotency_key="p2-draft-2", created_by="agent")
    manager = ApprovalManager(settings)
    with pytest.raises(SecurityError):
        manager.approve(draft["ticket_id"], "tech-user", "technician")
    # Toujours en attente : aucune création.
    assert manager.get_ticket(draft["ticket_id"])["status"] == "pending_approval"
