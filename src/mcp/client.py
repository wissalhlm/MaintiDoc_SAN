"""Client MCP réel connecté au serveur MaintiDoc via stdio (protocole MCP).

Lance `python -m src.mcp.server` en sous-processus isolé, négocie la session
MCP officielle (`ClientSession`), liste et appelle les outils avec timeout,
traçabilité et séparation explicite des appels de lecture et d'écriture.
"""
from __future__ import annotations

import asyncio
import json
import os
import sys
import time
from dataclasses import dataclass, asdict
from datetime import datetime, timezone
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from config.logging_config import get_logger

logger = get_logger(__name__)

READ_TOOLS = {"get_equipment_history", "get_open_tickets"}
WRITE_TOOLS = {"create_ticket"}


@dataclass
class MCPCallTrace:
    timestamp: str
    tool_name: str
    mode: str
    arguments: dict
    duration_ms: float
    ok: bool
    summary: str

    def to_dict(self) -> dict:
        return asdict(self)


class MaintiDocMCPClient:
    """Client MCP synchrone/asynchrone compatible Streamlit et Windows."""

    def __init__(self, project_root: Path | None = None, demo_db_dir: Path | None = None,
                 timeout_seconds: float = 20.0):
        self.project_root = Path(project_root or Path(__file__).resolve().parents[2])
        self.demo_db_dir = Path(demo_db_dir or (self.project_root / "data" / "demo_maintenance"))
        self.timeout_seconds = timeout_seconds
        self.traces: list[MCPCallTrace] = []

    def _server_params(self) -> StdioServerParameters:
        env = dict(os.environ)
        existing_pp = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = str(self.project_root) + (os.pathsep + existing_pp if existing_pp else "")
        env["MAINTIDOC_DEMO_DB_DIR"] = str(self.demo_db_dir)
        env["PYTHONIOENCODING"] = "utf-8"
        return StdioServerParameters(
            command=sys.executable,
            args=["-m", "src.mcp.server"],
            env=env,
            cwd=str(self.project_root),
        )

    def _run_coro(self, coro):
        """Exécute une coroutine même si une boucle asyncio existe déjà dans un thread."""
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return asyncio.run(coro)
        # Si une boucle tourne déjà (rare sous Streamlit, courant sous certains runners), thread dédié
        import concurrent.futures

        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
            return pool.submit(asyncio.run, coro).result(timeout=self.timeout_seconds + 5)

    async def _list_tools_async(self) -> list[dict]:
        params = self._server_params()
        async with stdio_client(params) as (read_stream, write_stream):
            async with ClientSession(read_stream, write_stream) as session:
                await asyncio.wait_for(session.initialize(), timeout=self.timeout_seconds)
                res = await asyncio.wait_for(session.list_tools(), timeout=self.timeout_seconds)
                return [{"name": t.name, "description": t.description or ""} for t in res.tools]

    def list_tools(self) -> list[dict]:
        return self._run_coro(self._list_tools_async())

    async def _call_tool_async(self, tool_name: str, arguments: dict) -> dict:
        params = self._server_params()
        async with stdio_client(params) as (read_stream, write_stream):
            async with ClientSession(read_stream, write_stream) as session:
                await asyncio.wait_for(session.initialize(), timeout=self.timeout_seconds)
                result = await asyncio.wait_for(
                    session.call_tool(tool_name, arguments=arguments),
                    timeout=self.timeout_seconds,
                )
                texts = [getattr(c, "text", "") for c in (result.content or []) if getattr(c, "text", "")]
                raw = "\n".join(texts).strip()
                if not raw:
                    return {"ok": not bool(result.isError), "raw": ""}
                try:
                    return json.loads(raw)
                except json.JSONDecodeError:
                    return {"ok": not bool(result.isError), "raw": raw}

    def call_tool(self, tool_name: str, arguments: dict | None = None, allow_write: bool = False) -> dict:
        arguments = dict(arguments or {})
        mode = "WRITE" if tool_name in WRITE_TOOLS else "READ"
        t0 = time.perf_counter()
        now = datetime.now(timezone.utc).isoformat()

        if tool_name not in READ_TOOLS | WRITE_TOOLS:
            err = {"ok": False, "mode": mode, "error": f"Outil MCP non autorisé : {tool_name}"}
            self.traces.append(MCPCallTrace(now, tool_name, mode, arguments, 0.0, False, err["error"]))
            return err

        if mode == "WRITE" and not allow_write:
            err = {
                "ok": False,
                "mode": "WRITE",
                "status": "write_blocked_by_client",
                "error": "Séparation lecture/écriture : écriture refusée sans autorisation explicite (allow_write=True).",
            }
            self.traces.append(MCPCallTrace(now, tool_name, mode, arguments, 0.0, False, err["error"]))
            return err

        try:
            payload = self._run_coro(self._call_tool_async(tool_name, arguments))
            dt = round((time.perf_counter() - t0) * 1000, 1)
            ok = bool(payload.get("ok", False))
            summary = payload.get("status") or payload.get("error") or "ok"
            self.traces.append(MCPCallTrace(now, tool_name, mode, arguments, dt, ok, str(summary)[:120]))
            logger.info("MCP %s (%s) en %sms -> ok=%s", tool_name, mode, dt, ok)
            return payload
        except Exception as exc:
            dt = round((time.perf_counter() - t0) * 1000, 1)
            msg = f"Erreur de communication MCP ({tool_name}) : {exc}"
            logger.error(msg)
            self.traces.append(MCPCallTrace(now, tool_name, mode, arguments, dt, False, msg[:120]))
            return {"ok": False, "mode": mode, "error": msg}

    # -- méthodes métier typées ----------------------------------------------
    def get_equipment_history(self, equipment_id: str = "SAN-LAB-2000") -> dict:
        return self.call_tool("get_equipment_history", {"equipment_id": equipment_id}, allow_write=False)

    def get_open_tickets(self, equipment_id: str = "") -> dict:
        args = {"equipment_id": equipment_id} if equipment_id else {}
        return self.call_tool("get_open_tickets", args, allow_write=False)

    def create_ticket_confirmed(
        self,
        equipment_id: str,
        title: str,
        description: str,
        priority: str,
        evidence_ids: list[str] | None,
        human_confirmed: bool,
        confirmation_token: str,
        idempotency_key: str = "",
    ) -> dict:
        """Seul point d'entrée d'écriture : exige human_confirmed=True + jeton."""
        return self.call_tool(
            "create_ticket",
            {
                "equipment_id": equipment_id,
                "title": title,
                "description": description,
                "priority": priority,
                "evidence_ids": evidence_ids or [],
                "human_confirmed": bool(human_confirmed),
                "confirmation_token": confirmation_token,
                "idempotency_key": idempotency_key,
            },
            allow_write=True,
        )
