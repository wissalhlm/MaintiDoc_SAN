"""Client MCP pour le serveur automobile (src/mcp/server.py).

Transport : stdio (dev, un sous-processus par appel = isolation maximale) ou
streamable-http via MAINTIDOC_MCP_URL (déploiement Docker).

Outils canoniques (spec) : get_equipment_history, get_open_tickets, create_ticket.
Les anciens noms (get_vehicle_history, get_open_repair_orders, create_repair_order,
vehicle_id) sont acceptés et traduits côté client pour compatibilité.

Robustesse : timeout par appel (MAINTIDOC_MCP_TIMEOUT_SECONDS, défaut 30 s),
une reconnexion/retry sur erreur transitoire, erreurs toujours retournées en
dict ``{"ok": False, ...}`` — jamais d'exception non gérée. Chaque appel est
journalisé (outil, latence, tentative) pour la traçabilité.
"""
from __future__ import annotations

import asyncio
import json
import os
import sys
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from config.logging_config import get_logger
from src.mcp.approval_token import issue_approval_token

logger = get_logger(__name__)

# Outils canoniques exposés par le serveur (spec Phase 2).
READ_TOOLS = {"get_equipment_history", "get_open_tickets"}
WRITE_TOOLS = {"create_ticket"}
ALL_TOOLS = READ_TOOLS | WRITE_TOOLS

# Alias historiques -> (nom canonique, traduction des arguments).
TOOL_ALIASES: dict[str, tuple[str, dict[str, str]]] = {
    "get_vehicle_history": ("get_equipment_history", {"vehicle_id": "equipment_id"}),
    "get_open_repair_orders": ("get_open_tickets", {"vehicle_id": "equipment_id"}),
    "create_repair_order": ("create_ticket", {"vehicle_id": "equipment_id"}),
}

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SERVER_SCRIPT = PROJECT_ROOT / "src" / "mcp" / "server.py"


def _env_passthrough() -> dict[str, str]:
    keep = [
        "MAINTIDOC_MCP_DB_PATH", "MAINTIDOC_APPROVAL_HMAC_SECRET",
        "PATH", "SYSTEMROOT", "SYSTEMDRIVE", "WINDIR", "TEMP", "TMP",
        "USERPROFILE", "HOME", "PYTHONPATH", "PYTHONIOENCODING",
    ]
    env = {k: v for k, v in os.environ.items() if k in keep}
    for k in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "OLLAMA_HOST", "HF_TOKEN"):
        if os.getenv(k):
            env[k] = os.environ[k]
    return env


def _resolve_tool(tool: str, arguments: dict) -> tuple[str, dict] | None:
    """Traduit un appel legacy vers l'outil canonique ; None si inconnu."""
    if tool in ALL_TOOLS:
        return tool, dict(arguments)
    alias = TOOL_ALIASES.get(tool)
    if not alias:
        return None
    canonical, arg_map = alias
    args = dict(arguments)
    for old, new in arg_map.items():
        if old in args and new not in args:
            args[new] = args.pop(old)
    return canonical, args


class MaintiDocMCPClient:
    """Client synchrone : un appel = une session MCP courte (isolation + audit)."""

    def __init__(self, user_id: str = "", roles: list[str] | tuple[str, ...] | None = None,
                 server_script: str | Path | None = None,
                 db_path: str | Path | None = None, secret: str | None = None,
                 url: str | None = None,
                 timeout: float | None = None, max_retries: int = 1):
        self.user_id = (user_id or "anonymous").strip()
        self.roles = [r.strip().lower() for r in (roles or []) if r and r.strip()]
        self.server_script = Path(server_script) if server_script else SERVER_SCRIPT
        self.db_path = Path(db_path) if db_path else None
        self.secret = secret
        # Mode HTTP (déploiement) : MAINTIDOC_MCP_URL prime sur le stdio local.
        self.url = (url or os.getenv("MAINTIDOC_MCP_URL", "") or "").strip() or None
        self.timeout = float(
            timeout if timeout is not None
            else os.getenv("MAINTIDOC_MCP_TIMEOUT_SECONDS", "30") or 30
        )
        self.max_retries = max(0, int(max_retries))
        # Traçabilité : métadonnées du dernier appel (outil, latence, tentatives).
        self.last_call_meta: dict[str, Any] = {}

    # ------------------------------------------------------------ session
    @asynccontextmanager
    async def _session_http(self):
        """Session streamable-http : identité propagée par en-têtes par requête."""
        import httpx2
        from mcp.client.streamable_http import streamable_http_client

        headers = {
            "x-mcp-user-id": self.user_id,
            "x-mcp-user-roles": ",".join(self.roles),
        }
        async with httpx2.AsyncClient(headers=headers, timeout=self.timeout) as http:
            async with streamable_http_client(self.url, http_client=http) as streams:
                read, write = streams[0], streams[1]
                async with ClientSession(read, write) as session:
                    await session.initialize()
                    yield session

    @asynccontextmanager
    async def _session(self):
        if self.url:
            async with self._session_http() as session:
                yield session
            return
        env = _env_passthrough()
        env["MAINTIDOC_MCP_USER_ID"] = self.user_id
        env["MAINTIDOC_MCP_USER_ROLES"] = ",".join(self.roles)
        if self.db_path is not None:
            env["MAINTIDOC_MCP_DB_PATH"] = str(self.db_path)
        if self.secret:
            env["MAINTIDOC_APPROVAL_HMAC_SECRET"] = self.secret
        # Le serveur tourne comme script : le projet doit être importable.
        existing_pp = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = str(PROJECT_ROOT) + (os.pathsep + existing_pp if existing_pp else "")
        params = StdioServerParameters(
            command=sys.executable,
            args=[str(self.server_script)],
            env=env,
        )
        async with stdio_client(params) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()
                yield session

    async def _call_async(self, tool: str, arguments: dict) -> dict:
        """Appel complet (connexion + initialize + call_tool) sous timeout global."""
        async def _run() -> dict:
            async with self._session() as session:
                result = await session.call_tool(tool, arguments)
            texts = [c.text for c in result.content if getattr(c, "text", None)]
            raw = "\n".join(texts).strip()
            if not raw:
                return {"ok": False, "error": "Réponse MCP vide."}
            try:
                return json.loads(raw)
            except json.JSONDecodeError:
                return {"ok": False, "error": f"Réponse MCP non JSON : {raw[:300]}"}

        return await asyncio.wait_for(_run(), timeout=self.timeout)

    async def _list_tools_async(self) -> list[str]:
        async def _run() -> list[str]:
            async with self._session() as session:
                listing = await session.list_tools()
            return sorted(t.name for t in listing.tools)

        return await asyncio.wait_for(_run(), timeout=self.timeout)

    # ------------------------------------------------------------- appels
    def _error(self, tool: str, message: str, **extra: Any) -> dict:
        logger.warning("MCP call_tool %s -> erreur : %s", tool, message)
        return {"ok": False, "error": message, "fictive_data": True, **extra}

    def call_tool(self, tool: str, arguments: dict | None = None,
                  allow_write: bool | None = None) -> dict:
        """Appel synchrone avec timeout, retry (reconnexion = nouvelle session)
        et erreurs structurées. Ne lève jamais d'exception."""
        arguments = dict(arguments or {})
        resolved = _resolve_tool(tool, arguments)
        if resolved is None:
            return self._error(tool, f"Outil inconnu du serveur MCP : {tool}")
        canonical, args = resolved
        if allow_write is False and canonical in WRITE_TOOLS:
            return self._error(canonical, "Appel en écriture refusé par le client.", mode="WRITE")

        attempts = 1 + self.max_retries
        last_error = "Erreur MCP inconnue."
        for attempt in range(1, attempts + 1):
            t0 = time.perf_counter()
            try:
                result = asyncio.run(self._call_async(canonical, args))
            except Exception as exc:  # noqa: BLE001 - timeout, serveur coupé, etc.
                last_error = f"{type(exc).__name__}: {exc}"[:300]
                logger.warning("MCP %s tentative %d/%d en échec : %s",
                               canonical, attempt, attempts, last_error)
                continue
            latency_ms = round((time.perf_counter() - t0) * 1000, 1)
            self.last_call_meta = {
                "tool": canonical, "requested_tool": tool,
                "user_id": self.user_id, "attempts": attempt,
                "latency_ms": latency_ms, "ok": bool(result.get("ok")),
            }
            logger.info("MCP %s user=%s ok=%s latency_ms=%s",
                        canonical, self.user_id, result.get("ok"), latency_ms)
            return result
        self.last_call_meta = {"tool": canonical, "requested_tool": tool,
                               "user_id": self.user_id, "attempts": attempts,
                               "ok": False}
        return self._error(canonical, f"Serveur MCP injoignable après {attempts} tentative(s) : {last_error}")

    def list_tools(self) -> list[str]:
        """Découverte : noms des outils exposés par le serveur ([] si injoignable)."""
        try:
            return asyncio.run(self._list_tools_async())
        except Exception as exc:  # noqa: BLE001
            logger.warning("MCP list_tools en échec : %s", exc)
            return []

    # --------------------------------------------------------- helpers métier
    def issue_approval_token(self, vehicle_id: str, title: str, description: str) -> str:
        """Émet un jeton d'approbation pour CE utilisateur (validation humaine requise en amont)."""
        secret = self.secret or os.getenv("MAINTIDOC_APPROVAL_HMAC_SECRET", "")
        return issue_approval_token(self.user_id, vehicle_id, title, description, secret)

    def create_ticket_approved(self, equipment_id: str, title: str, description: str,
                               idempotency_key: str, priority: str = "medium") -> dict:
        """Crée un ticket APRÈS approbation humaine : émet le jeton puis appelle le serveur."""
        token = self.issue_approval_token(equipment_id, title, description)
        return self.call_tool("create_ticket", {
            "equipment_id": equipment_id,
            "title": title,
            "description": description,
            "approval_token": token,
            "idempotency_key": idempotency_key,
            "priority": priority,
        }, allow_write=True)

    # -------------------------------------------- alias historiques (compat)
    def get_equipment_history(self, equipment_id: str = "VEH-2000") -> dict:
        return self.call_tool("get_equipment_history", {"equipment_id": equipment_id})

    def get_open_tickets(self, equipment_id: str = "") -> dict:
        return self.call_tool("get_open_tickets", {"equipment_id": equipment_id})

    def get_vehicle_history(self, vehicle_id: str) -> dict:
        """Alias historique -> get_equipment_history."""
        return self.get_equipment_history(vehicle_id)

    def get_open_repair_orders(self, vehicle_id: str = "") -> dict:
        """Alias historique -> get_open_tickets."""
        return self.get_open_tickets(vehicle_id)

    def create_repair_order_approved(self, vehicle_id: str, title: str, description: str,
                                     idempotency_key: str) -> dict:
        """Alias historique -> create_ticket_approved."""
        return self.create_ticket_approved(vehicle_id, title, description, idempotency_key)

    # ------------------------------------------------ aliases compat UI -----
    def get_equipment_history_compat(self, equipment_id: str = "VEH-2000") -> dict:
        """Même appel MCP, format equipment/history (compat UI legacy)."""
        res = self.get_equipment_history(equipment_id)
        if not res.get("ok"):
            return {"ok": False, "error": res.get("error", "Erreur MCP")}
        vehicle = res.get("vehicle") or {}
        interventions = res.get("interventions") or res.get("history") or []
        equipment = {
            "equipment_id": res.get("equipment_id") or vehicle.get("vehicle_id"),
            "vehicle_id": vehicle.get("vehicle_id"),
            "name": f"{vehicle.get('brand', '')} {vehicle.get('model', '')}".strip(),
            "brand": vehicle.get("brand"), "model": vehicle.get("model"),
            "year": vehicle.get("year"), "plate": vehicle.get("plate"),
        }
        return {
            "ok": True,
            "equipment_id": equipment["equipment_id"],
            "equipment": equipment,
            "vehicle": vehicle,
            "history": interventions,
            "interventions": interventions,
            "fictive_data": True,
        }

    def get_open_tickets_compat(self, equipment_id: str = "") -> dict:
        """Alias historique : ordres de réparation ouverts au format tickets."""
        res = self.get_open_tickets(equipment_id or "")
        if not res.get("ok"):
            return {"ok": False, "error": res.get("error", "Erreur MCP"), "tickets": []}
        tickets = []
        for o in res.get("orders") or res.get("tickets") or []:
            tickets.append({**o,
                            "ticket_id": o.get("order_id"),
                            "equipment_id": o.get("vehicle_id")})
        return {"ok": True, "tickets": tickets, "open_count": len(tickets),
                "orders": res.get("orders") or tickets, "fictive_data": True}
