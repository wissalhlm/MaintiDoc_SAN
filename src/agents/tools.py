from __future__ import annotations

import hashlib
import json
import re
from typing import Any, Sequence

from config.settings import Settings
from src.common.exceptions import SecurityError
from src.mcp.equipment_tools import get_equipment_history, get_open_tickets
from src.mcp.ticket_tools import CreateTicketInput, prepare_ticket
from src.security.audit_logger import AuditLogger

ALLOWED_TOOL_ROLES = {"admin", "technician"}

_EQUIPMENT_RE = re.compile(r"\bSAN-[A-Za-z0-9]+(?:-[A-Za-z0-9]+)*\b", re.IGNORECASE)
_TICKET_LIST_RE = re.compile(
    r"\b(tickets?|interventions?)\b[^.?!]*\b(ouverts?|en cours|actifs?|en attente|maintenance|pending)\b"
    r"|\b(ouverts?|en cours|actifs?|en attente)\b[^.?!]*\b(tickets?|interventions?)\b",
    re.IGNORECASE,
)
_TICKET_CREATE_RE = re.compile(
    r"\b(prépare|prepare|préparation|préparer|crée|cree|créer|ouvrir|signale|signaler|ticket|intervention)\b",
    re.IGNORECASE,
)
_HISTORY_RE = re.compile(r"\b(historique|interventions?|événements?|evenements?|panne|anomalie|état|etat)\b", re.IGNORECASE)
_TICKET_TOPIC_RE = re.compile(r"\b(ticket|panne|surchauffe|anomalie|problème|probleme|voyant|alarme|intervention|maintenance)\b", re.IGNORECASE)


def _equipment_ids(question: str) -> list[str]:
    return sorted({m.group(0).upper() for m in _EQUIPMENT_RE.finditer(question)})


def _priority(question: str) -> str:
    q = question.lower()
    if any(w in q for w in ("critique", "urgent", "grave", "arrêt", "arret")):
        return "critical"
    if any(w in q for w in ("surchauffe", "panne", "anomalie", "voyant", "dégradé", "degrade", "alarme")):
        return "high"
    if any(w in q for w in ("maintenance", "contrôle", "controle", "vérification", "verification")):
        return "medium"
    return "low"


def _idempotency_key(equipment_id: str, title: str, description: str) -> str:
    digest = hashlib.sha256(f"{equipment_id}|{title}|{description}".encode("utf-8")).hexdigest()
    return f"agent-{digest[:20]}"


def plan_tools(question: str, roles: Sequence[str] | None, settings: Settings) -> list[dict[str, Any]]:
    """Sélection déterministe des outils MCP pertinents (pas d'appel LLM pour le routage)."""
    if not getattr(settings, "agent_tools_enabled", True):
        return []
    q = (question or "").strip()
    if not q:
        return []
    lowered = q.lower()
    equipment_ids = _equipment_ids(q)
    tools: list[dict[str, Any]] = []

    wants_ticket_list = bool(_TICKET_LIST_RE.search(lowered)) or (
        "ticket" in lowered and any(w in lowered for w in ("ouvert", "cours", "actif", "maintenance", "attente"))
    )
    wants_ticket_create = bool(_TICKET_CREATE_RE.search(lowered)) and not wants_ticket_list and bool(_TICKET_TOPIC_RE.search(lowered))
    wants_history = bool(_HISTORY_RE.search(lowered)) or bool(equipment_ids and any(w in lowered for w in ("état", "etat", "panne", "anomalie")))

    if wants_history and equipment_ids:
        for equipment_id in equipment_ids[:2]:
            tools.append({"name": "get_equipment_history", "args": {"equipment_id": equipment_id}})

    if wants_ticket_list:
        tools.append({
            "name": "get_open_tickets",
            "args": {"equipment_id": equipment_ids[0] if equipment_ids else None, "status": None},
        })

    if wants_ticket_create:
        equipment_id = equipment_ids[0] if equipment_ids else None
        title = re.sub(r"\s+", " ", q).strip()[:120] or "Demande agent"
        description = q[:1000]
        tools.append({
            "name": "prepare_ticket",
            "args": {
                "equipment_id": equipment_id,
                "title": title,
                "description": description,
                "priority": _priority(q),
                "evidence_refs": [],
                "idempotency_key": _idempotency_key(equipment_id or "unknown", title, description),
            },
        })

    # Déduplique les appels identiques et borne le nombre d'appels.
    seen = set()
    unique = []
    for tool in tools:
        key = (tool["name"], json.dumps(tool.get("args", {}), sort_keys=True, ensure_ascii=False))
        if key in seen:
            continue
        seen.add(key)
        unique.append(tool)
    return unique[: max(1, int(getattr(settings, "mcp_max_tool_calls", 3)))]


def _roles_allowed(roles: Sequence[str] | None) -> bool:
    return bool({str(r).lower() for r in roles or []} & ALLOWED_TOOL_ROLES)


def _call_tool(spec: dict[str, Any], settings: Settings, actor: str) -> Any:
    name = spec.get("name")
    args = dict(spec.get("args") or {})
    if name == "get_equipment_history":
        return get_equipment_history(args["equipment_id"], settings=settings)
    if name == "get_open_tickets":
        return get_open_tickets(args.get("equipment_id"), args.get("status"), settings=settings)
    if name == "prepare_ticket":
        if not args.get("equipment_id"):
            raise SecurityError("Équipement non identifié : impossible de préparer le ticket.")
        payload = CreateTicketInput(
            equipment_id=args["equipment_id"],
            title=args["title"],
            description=args["description"],
            priority=args.get("priority") or "medium",
            evidence_refs=args.get("evidence_refs") or [],
            idempotency_key=args.get("idempotency_key"),
        )
        return prepare_ticket(payload, created_by=actor, settings=settings)
    raise SecurityError(f"Outil MCP inconnu : {name}")


def execute_tools(planned: Sequence[dict[str, Any]], settings: Settings,
                  actor: str = "agent", roles: Sequence[str] | None = None) -> list[dict[str, Any]]:
    """Exécute les outils planifiés avec journalisation et gestion d'erreurs."""
    planned = list(planned or [])[: max(1, int(getattr(settings, "mcp_max_tool_calls", 3)))]
    if not planned:
        return []
    audit = AuditLogger(settings.audit_log_path)
    if not _roles_allowed(roles):
        results = [{"tool": t.get("name"), "ok": False, "error": "Permission refusée : rôle invalide pour les outils MCP."} for t in planned]
        for result in results:
            audit.log("mcp_tool_denied", actor=actor, tool=result["tool"])
        return results

    results: list[dict[str, Any]] = []
    for spec in planned:
        name = spec.get("name")
        try:
            data = _call_tool(spec, settings, actor)
            result = {"tool": name, "ok": True, "data": data}
        except Exception as exc:  # noqa: BLE001 - on isole chaque outil
            result = {"tool": name, "ok": False, "error": str(exc)}
        audit.log("mcp_tool_call", actor=actor, tool=name, ok=bool(result["ok"]),
                  error=result.get("error"))
        results.append(result)
    return results


def has_successful_tools(results: Sequence[dict[str, Any]] | None) -> bool:
    return any(isinstance(r, dict) and r.get("ok") for r in results or [])


def tool_context_text(results: Sequence[dict[str, Any]] | None, max_chars: int = 5000) -> str:
    """Sérialise les résultats MCP pour le prompt de génération."""
    lines = []
    for result in results or []:
        if not isinstance(result, dict):
            continue
        name = result.get("tool")
        if result.get("ok"):
            payload = result.get("data")
            lines.append(f"[{name}] OK : {json.dumps(payload, ensure_ascii=False, default=str)}")
        else:
            lines.append(f"[{name}] ERREUR : {result.get('error')}")
    text = "\n".join(lines)
    return text[:max_chars]
