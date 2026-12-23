"""Tests Étape 4 — Serveur MCP stdio réel (src/mcp/server.py + client.py).

Critères vérifiés :
- exactement 3 outils exposés (get_equipment_history, get_open_tickets,
  create_ticket — noms canoniques ; alias legacy acceptés côté client), aucun autre ;
- base SQLite fictive : 10 véhicules, ~40 interventions, ordres ouverts ;
- l'agent/client passe par le serveur stdio (pas d'accès direct au store) ;
- approval_token HMAC lié à l'utilisateur ET au contenu exact :
  refus sans jeton, jeton d'un autre utilisateur, contenu modifié ;
- RBAC côté serveur à chaque appel ;
- idempotence par idempotency_key ;
- audit JSONL sans title/description en clair.
"""
from __future__ import annotations

import json
import os
import sqlite3
from pathlib import Path

import pytest

from src.mcp.approval_token import content_hash, issue_approval_token
from src.mcp.client import MaintiDocMCPClient
from src.mcp.demo_db import DemoDB

SECRET = "test-hmac-secret-dev-only"


@pytest.fixture()
def mcp_env(tmp_path, monkeypatch):
    db_path = tmp_path / "mcp" / "maintidoc_demo.db"
    monkeypatch.setenv("MAINTIDOC_APPROVAL_HMAC_SECRET", SECRET)
    DemoDB(db_path)  # seed
    return db_path


def _client(db_path: Path, user_id: str = "tech-1", roles=("technicien",)) -> MaintiDocMCPClient:
    return MaintiDocMCPClient(user_id=user_id, roles=list(roles),
                              db_path=db_path, secret=SECRET)


# ------------------------------------------------------------------ schéma --
def test_sqlite_seed_10_vehicles_40_interventions(mcp_env):
    db = DemoDB(mcp_env)
    assert len(db.list_vehicles()) == 10
    total = 0
    for v in db.list_vehicles():
        total += len(db.get_history(v["vehicle_id"]))
    assert 35 <= total <= 45  # ~40 interventions
    assert len(db.get_open_orders()) >= 5  # quelques ordres ouverts
    # cohérence axes du corpus
    axes = {i["axis"] for v in db.list_vehicles() for i in db.get_history(v["vehicle_id"])}
    assert axes & {"eclairage", "capteurs", "climatisation", "echappement"}


def test_seed_reproducible(tmp_path):
    p1 = tmp_path / "a.db"
    DemoDB(p1)
    conn = sqlite3.connect(str(p1))
    n1 = conn.execute("SELECT COUNT(*) FROM interventions").fetchone()[0]
    conn.close()
    p1.unlink()
    DemoDB(p1)
    conn = sqlite3.connect(str(p1))
    n2 = conn.execute("SELECT COUNT(*) FROM interventions").fetchone()[0]
    conn.close()
    assert n1 == n2 == 40


# ------------------------------------------------------------------- outils --
def test_exactly_three_tools_exposed(mcp_env):
    """Le serveur n'expose que les 3 outils de la spec."""
    client = _client(mcp_env)
    for bad in ("get_diagnostic_history", "get_vehicle_maintenance",
                "create_service_request", "prepare_ticket", "delete_all"):
        res = client.call_tool(bad, {})
        assert res.get("ok") is False
        assert "inconnu" in res.get("error", "").lower()


def test_read_tools_via_stdio_server(mcp_env):
    client = _client(mcp_env, roles=("admin",))
    hist = client.get_vehicle_history("VEH-2000")
    assert hist["ok"] is True
    assert hist["vehicle"]["vehicle_id"] == "VEH-2000"
    assert len(hist["interventions"]) >= 3
    assert any("P0420" in i["summary"] for i in hist["interventions"])

    orders = client.get_open_repair_orders("VEH-2000")
    assert orders["ok"] is True
    assert orders["open_count"] >= 1
    assert all(o["vehicle_id"] == "VEH-2000" for o in orders["orders"])

    all_orders = client.get_open_repair_orders("")
    assert all_orders["open_count"] >= 5


# --------------------------------------------------------------------- RBAC --
def test_rbac_denies_read_without_role(mcp_env):
    client = _client(mcp_env, roles=("inconnu",))
    res = client.get_vehicle_history("VEH-2000")
    assert res["ok"] is False
    assert "rôle" in res["error"].lower() or "role" in res["error"].lower()


def test_rbac_denies_write_for_reader(mcp_env):
    client = _client(mcp_env, user_id="reader-1", roles=("lecteur",))
    token = issue_approval_token("reader-1", "VEH-2000", "Titre valide", "Description suffisamment longue.", SECRET)
    res = client.call_tool("create_repair_order", {
        "vehicle_id": "VEH-2000", "title": "Titre valide",
        "description": "Description suffisamment longue.",
        "approval_token": token, "idempotency_key": "rbac-test-1",
    }, allow_write=True)
    assert res["ok"] is False


# ------------------------------------------------------------- approval_token
def _create_args(user="tech-1", vehicle="VEH-2000", title="Remplacement sonde lambda",
                 desc="Sonde lambda amont HS détectée au multimètre.", idem="idem-1"):
    return {"vehicle_id": vehicle, "title": title, "description": desc,
            "idempotency_key": idem}


def test_create_refused_without_token(mcp_env):
    client = _client(mcp_env)
    args = _create_args()
    args["approval_token"] = ""
    res = client.call_tool("create_repair_order", args, allow_write=True)
    assert res["ok"] is False
    assert res.get("status") == "approval_token_invalid"


def test_create_refused_with_other_user_token(mcp_env):
    client = _client(mcp_env, user_id="tech-1")
    args = _create_args(idem="idem-user")
    # Jeton émis pour un AUTRE utilisateur
    args["approval_token"] = issue_approval_token(
        "other-user", args["vehicle_id"], args["title"], args["description"], SECRET)
    res = client.call_tool("create_repair_order", args, allow_write=True)
    assert res["ok"] is False
    assert res.get("status") == "approval_token_invalid"


def test_create_refused_with_modified_content(mcp_env):
    client = _client(mcp_env, user_id="tech-1")
    args = _create_args(idem="idem-content")
    args["approval_token"] = issue_approval_token(
        "tech-1", args["vehicle_id"], args["title"], args["description"], SECRET)
    # Modification du contenu après émission du jeton -> invalide
    args["description"] = "Description modifiée après approbation humaine."
    res = client.call_tool("create_repair_order", args, allow_write=True)
    assert res["ok"] is False
    assert res.get("status") == "approval_token_invalid"


def test_create_approved_flow_and_idempotence(mcp_env):
    client = _client(mcp_env, user_id="tech-1", roles=("admin",))
    res = client.create_repair_order_approved(
        vehicle_id="VEH-2000",
        title="Remplacement sonde lambda amont",
        description="Sonde lambda amont HS détectée au multimètre.",
        idempotency_key="idem-ok-1",
    )
    assert res["ok"] is True
    assert res["status"] == "created"
    order_id = res["order"]["order_id"]
    assert order_id.startswith("TKT-")
    assert res["order"]["vehicle_id"] == "VEH-2000"

    # Doublon : même clé d'idempotence -> même ordre, pas de création
    res2 = client.create_repair_order_approved(
        vehicle_id="VEH-2000",
        title="Remplacement sonde lambda amont",
        description="Sonde lambda amont HS détectée au multimètre.",
        idempotency_key="idem-ok-1",
    )
    assert res2["ok"] is True
    assert res2["deduplicated"] is True
    assert res2["order"]["order_id"] == order_id
    count = sqlite3.connect(str(mcp_env)).execute(
        "SELECT COUNT(*) FROM repair_orders WHERE idempotency_key='idem-ok-1'").fetchone()[0]
    assert count == 1

    # L'ordre apparaît dans get_open_repair_orders
    orders = client.get_open_repair_orders("VEH-2000")
    assert order_id in {o["order_id"] for o in orders["orders"]}


# -------------------------------------------------------------------- audit --
def test_audit_has_no_raw_content(mcp_env):
    client = _client(mcp_env, user_id="tech-1", roles=("admin",))
    client.create_repair_order_approved(
        vehicle_id="VEH-2000", title="Titre confidentiel audit",
        description="Description confidentielle ne doit pas être journalisée.",
        idempotency_key="idem-audit",
    )
    audit_path = mcp_env.parent / "mcp_audit.jsonl"
    assert audit_path.exists()
    content = audit_path.read_text(encoding="utf-8")
    assert "Titre confidentiel" not in content
    assert "Description confidentielle" not in content
    assert "content_sha256" in content
    entries = [json.loads(l) for l in content.strip().splitlines()]
    assert any(e["tool"] == "create_ticket" and e["status"] == "created" for e in entries)


def test_content_hash_is_stable():
    h1 = content_hash("veh-2000", "  Titre   X ", "Desc Y")
    h2 = content_hash("VEH-2000", "titre x", "desc y")
    assert h1 == h2  # normalisation : casse + espaces
