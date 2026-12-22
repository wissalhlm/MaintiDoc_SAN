"""Serveur MCP automobile (protocole MCP via stdio, SDK mcp 2.x).

Expose EXACTEMENT trois outils :
- get_vehicle_history(vehicle_id)              [LECTURE]
- get_open_repair_orders(vehicle_id)           [LECTURE]
- create_repair_order(vehicle_id, title, description, approval_token, idempotency_key) [ÉCRITURE]

Garde-fous côté serveur :
- RBAC à chaque appel (rôle lu depuis MAINTIDOC_MCP_USER_ROLES, injecté par le client).
- create_repair_order exige un approval_token HMAC lié à l'utilisateur appelant
  ET au contenu exact (vehicle_id|title|description) — toute modification invalide.
- Idempotence par idempotency_key (UNIQUE en base).
- Audit JSONL sans title/description en clair (empreinte SHA-256 uniquement).

Données : base SQLite fictive (src/mcp/demo_db.py), seed déterministe.
"""
from __future__ import annotations

import contextvars
import hashlib
import json
import os
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

from mcp.server.mcpserver import MCPServer

from config.logging_config import get_logger
from src.mcp.approval_token import verify_approval_token
from src.mcp.demo_db import DemoDB

logger = get_logger(__name__)

READ_ROLES = {"admin", "technician", "technicien", "chef_atelier", "reader", "lecteur"}
WRITE_ROLES = {"admin", "technician", "technicien", "chef_atelier"}

VEHICLE_PATTERN = re.compile(r"^VEH[-_ ]?\d{3,4}$", re.IGNORECASE)
TITLE_MIN, TITLE_MAX = 3, 200
DESC_MIN, DESC_MAX = 10, 4000

mcp = MCPServer("maintidoc-automobile")

# Identité en mode HTTP (streamable-http) : injectée par requête via en-têtes.
_CTX_USER_ID: contextvars.ContextVar[str] = contextvars.ContextVar("mcp_user_id", default="")
_CTX_USER_ROLES: contextvars.ContextVar[str] = contextvars.ContextVar("mcp_user_roles", default="")


def _env(name: str, default: str = "") -> str:
    return os.getenv(name, default)


def _db() -> DemoDB:
    db_path = _env("MAINTIDOC_MCP_DB_PATH") or None
    return DemoDB(db_path)


def _caller_roles() -> set[str]:
    raw = _CTX_USER_ROLES.get() or _env("MAINTIDOC_MCP_USER_ROLES") or _env("MAINTIDOC_MCP_USER_ROLE")
    return {r.strip().lower() for r in raw.replace(";", ",").split(",") if r.strip()}


def _caller_id() -> str:
    return _CTX_USER_ID.get() or _env("MAINTIDOC_MCP_USER_ID") or _env("MAINTIDOC_MCP_USER") or ""


def _audit(tool: str, mode: str, status: str, vehicle_id: str = "", content_sha: str = "",
           order_id: str = "") -> None:
    """Audit sans contenu métier en clair : identifiants + empreintes uniquement."""
    db = _db()
    audit_path = Path(db.db_path).parent / "mcp_audit.jsonl"
    entry = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "mode": mode,
        "tool": tool,
        "caller": _caller_id() or "anonymous",
        "roles": sorted(_caller_roles()),
        "vehicle_id": vehicle_id,
        "content_sha256": content_sha[:16] or None,
        "order_id": order_id or None,
        "status": status,
    }
    try:
        audit_path.parent.mkdir(parents=True, exist_ok=True)
        with audit_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    except Exception as exc:  # noqa: BLE001
        logger.warning("Audit MCP impossible : %s", exc)


def _json(payload: dict) -> str:
    return json.dumps(payload, ensure_ascii=False)


def _normalize_vehicle_id(vehicle_id: str) -> str:
    raw = (vehicle_id or "").strip().upper().replace("VEHICULE", "VEH").replace("_", "-").replace(" ", "-")
    if raw.startswith("VEH-") is False and raw.startswith("VEH"):
        raw = "VEH-" + raw[3:]
    return raw


def _check_read(tool: str, vehicle_id: str) -> str | None:
    """Retourne une réponse d'erreur JSON si refus, sinon None."""
    roles = _caller_roles()
    if not roles & READ_ROLES:
        _audit(tool, "READ", "denied_role", vehicle_id)
        return _json({"ok": False, "mode": "READ", "error": "Rôle insuffisant pour la lecture MCP.", "fictive_data": True})
    return None


def _vehicle_or_error(vehicle_id: str, tool: str, mode: str) -> tuple[dict | None, str | None]:
    db = _db()
    vehicle = db.get_vehicle(vehicle_id)
    if vehicle is None:
        known = [v["vehicle_id"] for v in db.list_vehicles()]
        _audit(tool, mode, "unknown_vehicle", vehicle_id)
        return None, _json({
            "ok": False, "mode": mode, "error": f"Véhicule inconnu : {vehicle_id}",
            "known_vehicles": known, "fictive_data": True,
        })
    return vehicle, None


@mcp.tool()
def get_vehicle_history(vehicle_id: str) -> str:
    """[LECTURE] Historique des interventions d'un véhicule (base fictive)."""
    vid = _normalize_vehicle_id(vehicle_id)
    denied = _check_read("get_vehicle_history", vid)
    if denied:
        return denied
    if not vid or not VEHICLE_PATTERN.match(vid):
        _audit("get_vehicle_history", "READ", "invalid_vehicle_id", vid)
        return _json({"ok": False, "mode": "READ", "error": f"Identifiant véhicule invalide : '{vehicle_id}'. Attendu : VEH-2000.", "fictive_data": True})
    vehicle, err = _vehicle_or_error(vid, "get_vehicle_history", "READ")
    if err:
        return err
    interventions = _db().get_history(vid)
    _audit("get_vehicle_history", "READ", "ok", vid)
    return _json({
        "ok": True,
        "mode": "READ",
        "vehicle": vehicle,
        "interventions": interventions,
        "interventions_count": len(interventions),
        # alias de compatibilité
        "equipment_id": vid,
        "history": interventions,
        "fictive_data": True,
    })


@mcp.tool()
def get_open_repair_orders(vehicle_id: str = "") -> str:
    """[LECTURE] Ordres de réparation ouverts ; vehicle_id vide = tous véhicules."""
    vid = _normalize_vehicle_id(vehicle_id) if vehicle_id else ""
    denied = _check_read("get_open_repair_orders", vid)
    if denied:
        return denied
    if vid and not VEHICLE_PATTERN.match(vid):
        _audit("get_open_repair_orders", "READ", "invalid_vehicle_id", vid)
        return _json({"ok": False, "mode": "READ", "error": f"Identifiant véhicule invalide : '{vehicle_id}'.", "fictive_data": True})
    orders = _db().get_open_orders(vid or None)
    _audit("get_open_repair_orders", "READ", "ok", vid)
    return _json({
        "ok": True,
        "mode": "READ",
        "orders": orders,
        "open_count": len(orders),
        # alias de compatibilité
        "tickets": orders,
        "fictive_data": True,
    })


@mcp.tool()
def create_repair_order(vehicle_id: str, title: str, description: str,
                        approval_token: str, idempotency_key: str) -> str:
    """[ÉCRITURE] Crée un ordre de réparation — exige un jeton d'approbation humaine valide."""
    vid = _normalize_vehicle_id(vehicle_id)
    clean_title = " ".join((title or "").split())
    clean_desc = " ".join((description or "").split())
    idem = (idempotency_key or "").strip()
    content_sha = hashlib.sha256(f"{vid}|{clean_title}|{clean_desc}".encode("utf-8")).hexdigest()
    tool = "create_repair_order"

    roles = _caller_roles()
    if not roles & WRITE_ROLES:
        _audit(tool, "WRITE", "denied_role", vid, content_sha)
        return _json({"ok": False, "mode": "WRITE", "error": "Rôle insuffisant pour créer un ordre de réparation.", "fictive_data": True})

    db = _db()
    vehicle, err = _vehicle_or_error(vid, tool, "WRITE")
    if err:
        return err
    if not clean_title or not (TITLE_MIN <= len(clean_title) <= TITLE_MAX):
        _audit(tool, "WRITE", "invalid_title", vid, content_sha)
        return _json({"ok": False, "mode": "WRITE", "error": f"Titre invalide ({TITLE_MIN}-{TITLE_MAX} caractères).", "fictive_data": True})
    if not clean_desc or not (DESC_MIN <= len(clean_desc) <= DESC_MAX):
        _audit(tool, "WRITE", "invalid_description", vid, content_sha)
        return _json({"ok": False, "mode": "WRITE", "error": f"Description invalide ({DESC_MIN}-{DESC_MAX} caractères).", "fictive_data": True})
    if not idem:
        _audit(tool, "WRITE", "missing_idempotency_key", vid, content_sha)
        return _json({"ok": False, "mode": "WRITE", "error": "Clé d'idempotence requise.", "fictive_data": True})

    # Garde-fou absolu : jeton HMAC lié à l'appelant ET au contenu exact.
    secret = _env("MAINTIDOC_APPROVAL_HMAC_SECRET")
    caller = _caller_id()
    if not verify_approval_token(approval_token, caller, vid, clean_title, clean_desc, secret):
        _audit(tool, "WRITE", "invalid_or_missing_approval_token", vid, content_sha)
        return _json({
            "ok": False,
            "mode": "WRITE",
            "status": "approval_token_invalid",
            "error": "Crétion refusée : jeton d'approbation absent, invalide ou lié à un autre utilisateur/contenu.",
            "fictive_data": True,
        })

    order = db.create_order(vid, clean_title, clean_desc, idem, approved_by=caller)
    dedup = bool(order.pop("deduplicated", False))
    _audit(tool, "WRITE", "deduplicated" if dedup else "created", vid, content_sha, order.get("order_id", ""))
    return _json({
        "ok": True,
        "mode": "WRITE",
        "status": "created",
        "deduplicated": dedup,
        "order": order,
        "ticket": order,  # alias compat
        "fictive_data": True,
    })


try:
    from starlette.responses import JSONResponse

    @mcp.custom_route("/healthz", methods=["GET"])
    async def _healthz(request):  # noqa: ANN001, ANN202
        return JSONResponse({"status": "ok", "service": "maintidoc-mcp"})
except Exception:  # noqa: BLE001 - healthz optionnel selon version du SDK
    pass


# --------------------------------------------------------------------------
# Point d'entrée : stdio (défaut) ou streamable-http (déploiement Docker).
# En HTTP, l'identité voyage dans les en-têtes x-mcp-user-id / x-mcp-user-roles
# (une session MCP = un utilisateur) ; le RBAC reste côté serveur.
# --------------------------------------------------------------------------

def _identity_middleware(app):
    """ASGI middleware : propage l'identité HTTP vers les contextvars MCP."""
    async def wrapped(scope, receive, send):
        if scope["type"] in ("http", "websocket"):
            headers = {k.decode().lower(): v.decode() for k, v in scope.get("headers", [])}
            uid = headers.get("x-mcp-user-id", "")
            uroles = headers.get("x-mcp-user-roles", "")
            if uid or uroles:
                tok_id = _CTX_USER_ID.set(uid)
                tok_roles = _CTX_USER_ROLES.set(uroles)
                try:
                    await app(scope, receive, send)
                    return
                finally:
                    _CTX_USER_ID.reset(tok_id)
                    _CTX_USER_ROLES.reset(tok_roles)
        await app(scope, receive, send)
    return wrapped


def _serve_http(host: str, port: int) -> None:
    import uvicorn
    from mcp.server.transport_security import TransportSecuritySettings

    # Réseau interne Docker : autoriser les noms de services + localhost.
    security = TransportSecuritySettings(
        allowed_hosts=["mcp", "mcp:8000", "localhost", "127.0.0.1", "api", "ui",
                       "host.docker.internal", "*"],
        allowed_origins=["*"],
    )
    app = mcp.streamable_http_app(
        streamable_http_path="/mcp", json_response=True, stateless_http=True,
        transport_security=security,
    )
    uvicorn.run(_identity_middleware(app), host=host, port=port, log_level="info")


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Serveur MCP MaintiDoc automobile.")
    parser.add_argument("--transport", choices=["stdio", "streamable-http"], default="stdio")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    if args.transport == "streamable-http":
        _serve_http(args.host, args.port)
    else:
        mcp.run()


if __name__ == "__main__":
    main()
