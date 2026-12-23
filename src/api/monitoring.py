"""Agrégation des données de monitoring MaintiDoc — sources réelles uniquement.

Aucun appel LLM. Chaque section est isolée : une source en échec retourne
``{"error": ...}`` sans bloquer les autres.
"""
from __future__ import annotations

import json
import statistics
import time
from pathlib import Path
from typing import Any

import httpx

from config.settings import Settings

_TIMEOUT = 3.0


def _read_jsonl(path: Path, limit: int | None = None) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    lines = path.read_text(encoding="utf-8").splitlines()
    if limit:
        lines = lines[-limit:]
    rows = []
    for line in lines:
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return rows


def _check_http(name: str, url: str, ok_marker: str | None = None) -> dict[str, Any]:
    t0 = time.perf_counter()
    try:
        resp = httpx.get(url, timeout=_TIMEOUT)
        latency = round((time.perf_counter() - t0) * 1000)
        ok = resp.status_code < 400
        if ok_marker:
            ok = ok and ok_marker in resp.text
        return {"name": name, "ok": ok, "status_code": resp.status_code,
                "latency_ms": latency}
    except Exception as exc:  # noqa: BLE001
        return {"name": name, "ok": False, "error": type(exc).__name__,
                "latency_ms": round((time.perf_counter() - t0) * 1000)}


def service_status(settings: Settings) -> list[dict[str, Any]]:
    """Disponibilité des dépendances (API, MCP, Ollama, Qdrant, Telegram)."""
    services = [{"name": "api", "ok": True, "status_code": 200,
                 "detail": "FastAPI en cours d'exécution"}]

    import os
    mcp_url = (os.getenv("MAINTIDOC_MCP_URL", "") or "").rstrip("/")
    if mcp_url:
        # MAINTIDOC_MCP_URL pointe sur le endpoint MCP (/mcp) ; /healthz est à la racine.
        base = mcp_url[:-4] if mcp_url.endswith("/mcp") else mcp_url
        services.append(_check_http("mcp", f"{base}/healthz"))
    else:
        services.append({"name": "mcp", "ok": False, "detail": "MAINTIDOC_MCP_URL non configuré"})

    ollama = (getattr(settings, "ollama_host", "") or "").rstrip("/")
    if ollama:
        services.append(_check_http("ollama", f"{ollama}/api/tags"))
    else:
        services.append({"name": "ollama", "ok": False, "detail": "MAINTIDOC_OLLAMA_HOST non configuré"})

    qdrant = (getattr(settings, "qdrant_url", "") or "").rstrip("/")
    if qdrant:
        services.append(_check_http("qdrant", f"{qdrant}/collections"))
    else:
        services.append({"name": "qdrant", "ok": False, "detail": "Qdrant local (pas d'URL configurée)"})

    tg_token = os.getenv("TELEGRAM_BOT_TOKEN", "")
    if tg_token:
        services.append(_check_http("telegram", f"https://api.telegram.org/bot{tg_token}/getMe"))
    else:
        services.append({"name": "telegram", "ok": False,
                         "detail": "TELEGRAM_BOT_TOKEN non configuré"})
    return services


def agent_stats(metrics_path: Path) -> dict[str, Any]:
    """Statistiques agents depuis metrics.jsonl (endpoint=ask)."""
    rows = [r for r in _read_jsonl(metrics_path) if r.get("endpoint") == "ask"]
    if not rows:
        return {"total": 0, "note": "Aucune requête /v1/ask enregistrée."}
    by_status: dict[str, int] = {}
    by_agents: dict[str, int] = {}
    latencies = []
    errors = 0
    for r in rows:
        status = str(r.get("status") or "unknown")
        by_status[status] = by_status.get(status, 0) + 1
        if status == "error":
            errors += 1
        if r.get("latency_s") is not None:
            latencies.append(float(r["latency_s"]))
        for agent in r.get("agents") or []:
            by_agents[str(agent)] = by_agents.get(str(agent), 0) + 1
    latencies.sort()
    return {
        "total": len(rows),
        "by_status": by_status,
        "by_agents": by_agents,
        "errors": errors,
        "latency_median_s": round(statistics.median(latencies), 3) if latencies else None,
        "latency_p95_s": (round(latencies[min(len(latencies) - 1,
                                            int(0.95 * (len(latencies) - 1)))], 3)
                          if latencies else None),
        "llm_calls_total": sum(int(r.get("llm_calls") or 0) for r in rows),
        "mcp_calls_total": sum(int(r.get("mcp_calls") or 0) for r in rows),
    }


def mcp_stats(audit_path: Path, limit: int = 500) -> dict[str, Any]:
    """Appels MCP depuis l'audit (mcp_tool_call / mcp_tool_denied)."""
    events = [e for e in _read_jsonl(audit_path, limit=limit)
              if str(e.get("event", "")).startswith("mcp_tool")]
    by_tool: dict[str, dict[str, int]] = {}
    durations = []
    for e in events:
        tool = str((e.get("details") or {}).get("tool") or "inconnu")
        entry = by_tool.setdefault(tool, {"total": 0, "ok": 0, "failed": 0})
        entry["total"] += 1
        ok = bool((e.get("details") or {}).get("ok"))
        entry["ok" if ok else "failed"] += 1
        dur = (e.get("details") or {}).get("duration_ms")
        if isinstance(dur, (int, float)):
            durations.append(float(dur))
    durations.sort()
    return {
        "total": len(events),
        "by_tool": by_tool,
        "avg_duration_ms": round(statistics.mean(durations), 1) if durations else None,
        "p95_duration_ms": (round(durations[min(len(durations) - 1,
                                              int(0.95 * (len(durations) - 1)))], 1)
                            if durations else None),
        "recent": events[-20:],
    }


def ticket_stats(settings: Settings) -> dict[str, Any]:
    """Tickets depuis le store MCP local (brouillons, approbations, rejets)."""
    try:
        from src.mcp.store import MCPStore
        tickets = MCPStore(settings).all_tickets()
    except Exception as exc:  # noqa: BLE001
        return {"error": f"Store tickets illisible : {exc}"}
    by_status: dict[str, int] = {}
    for t in tickets:
        status = str(t.get("status") or "unknown")
        by_status[status] = by_status.get(status, 0) + 1
    recent = sorted(tickets, key=lambda t: str(t.get("updated_at") or ""))[-20:]
    slim = [{
        "ticket_id": t.get("ticket_id"),
        "equipment_id": t.get("equipment_id"),
        "title": t.get("title"),
        "priority": t.get("priority"),
        "status": t.get("status"),
        "created_by": t.get("created_by"),
        "approved_by": t.get("approved_by"),
        "mcp_order_id": t.get("mcp_order_id"),
        "created_at": t.get("created_at"),
        "updated_at": t.get("updated_at"),
    } for t in reversed(recent)]
    return {
        "total": len(tickets),
        "by_status": by_status,
        "pending_approval": by_status.get("pending_approval", 0),
        "approved": by_status.get("created_simulated", 0),
        "rejected": by_status.get("rejected", 0),
        "recent": slim,
    }


def recent_logs(audit_path: Path, limit: int = 200) -> dict[str, Any]:
    """Événements d'audit récents (déjà sanitisés par AuditLogger)."""
    events = _read_jsonl(audit_path, limit=limit)
    return {"count": len(events), "events": list(reversed(events))}


def build_summary(settings: Settings, metrics_path: Path) -> dict[str, Any]:
    """Vue consolidée pour l'onglet Monitoring — données réelles, sans LLM."""
    return {
        "generated_at": time.time(),
        "services": service_status(settings),
        "agents": agent_stats(metrics_path),
        "mcp": mcp_stats(settings.audit_log_path),
        "tickets": ticket_stats(settings),
        "logs": recent_logs(settings.audit_log_path),
    }
