from __future__ import annotations

import hashlib
import json
import re
import time
from pathlib import Path
from typing import Any, Sequence

from config.settings import Settings
from src.common.exceptions import SecurityError
from src.mcp.client import MaintiDocMCPClient
from src.security.audit_logger import AuditLogger
from src.security.input_validation import scan_untrusted_text

ALLOWED_TOOL_ROLES = {"admin", "technician", "technicien", "chef_atelier"}
MAX_MCP_CALLS = 3

_EQUIPMENT_RE = re.compile(r"\b(?:VEH[-_ ]?\d{3,4}|VEHICULE[-_ ]?\d{3,4}|SAN[-_ ]?LAB[-_ ]?\d{4})\b", re.IGNORECASE)
_TICKET_LIST_RE = re.compile(
    r"\b(tickets?|interventions?|ordres?\s+de\s+r[ée]paration|repair\s+orders?)\b[^.?!]*\b(ouverts?|en cours|actifs?|en attente|maintenance|pending|open)\b"
    r"|\b(ouverts?|en cours|actifs?|en attente|open)\b[^.?!]*\b(tickets?|interventions?|ordres?\s+de\s+r[ée]paration|repair\s+orders?)\b",
    re.IGNORECASE,
)
_TICKET_CREATE_RE = re.compile(
    r"\b(prépare|prepare|préparation|préparer|crée|cree|créer|ouvrir|signale|signaler|ticket|intervention)\b",
    re.IGNORECASE,
)
_HISTORY_RE = re.compile(r"\b(historique|interventions?|événements?|evenements?|panne|anomalie|état|etat)\b", re.IGNORECASE)
_TICKET_TOPIC_RE = re.compile(r"\b(ticket|panne|surchauffe|anomalie|problème|probleme|voyant|alarme|intervention|maintenance)\b", re.IGNORECASE)


def _equipment_ids(question: str) -> list[str]:
    ids = []
    for m in _EQUIPMENT_RE.finditer(question):
        raw = re.sub(r"[\s_]+", "-", m.group(0).upper())
        raw = raw.replace("VEHICULE", "VEH").replace("SANLAB", "SAN-LAB")
        ids.append(raw)
    return sorted(set(ids))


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
        for vehicle_id in equipment_ids[:2]:
            tools.append({"name": "get_vehicle_history", "args": {"vehicle_id": vehicle_id}})

    if wants_ticket_list:
        tools.append({
            "name": "get_open_repair_orders",
            "args": {"vehicle_id": equipment_ids[0] if equipment_ids else ""},
        })

    if wants_ticket_create:
        vehicle_id = equipment_ids[0] if equipment_ids else ""
        title = re.sub(r"\s+", " ", q).strip()[:120] or "Demande agent"
        description = q[:1000]
        tools.append({
            "name": "prepare_repair_order",
            "args": {
                "vehicle_id": vehicle_id,
                "title": title,
                "description": description,
                "priority": _priority(q),
                "evidence_refs": [],
                "idempotency_key": _idempotency_key(vehicle_id or "unknown", title, description),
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
    configured_limit = max(0, int(getattr(settings, "mcp_max_tool_calls", MAX_MCP_CALLS)))
    return unique[: min(MAX_MCP_CALLS, configured_limit)]


def _roles_allowed(roles: Sequence[str] | None) -> bool:
    return bool({str(r).lower() for r in roles or []} & ALLOWED_TOOL_ROLES)


def _mcp_client(settings: Settings, actor: str, roles: Sequence[str] | None) -> MaintiDocMCPClient:
    """Client MCP stdio : identité et rôles de l'appelant injectés côté serveur."""
    db_path = Path(settings.mcp_data_dir) / "maintidoc_demo.db" if getattr(settings, "mcp_data_dir", None) else None
    return MaintiDocMCPClient(
        user_id=actor,
        roles=list(roles or []),
        db_path=db_path,
        secret=getattr(settings, "approval_hmac_secret", "") or None,
    )


def _call_tool(spec: dict[str, Any], settings: Settings, actor: str,
               client: MaintiDocMCPClient, roles: Sequence[str] | None) -> Any:
    name = spec.get("name")
    args = dict(spec.get("args") or {})
    if name == "get_vehicle_history":
        return client.get_vehicle_history(args.get("vehicle_id") or args.get("equipment_id") or "")
    if name == "get_open_repair_orders":
        return client.get_open_repair_orders(args.get("vehicle_id") or args.get("equipment_id") or "")
    if name == "prepare_repair_order":
        # Brouillon persisté dans la file de revue humaine (tickets.json) :
        # la création réelle exige ensuite un jeton d'approbation HMAC
        # (create_repair_order côté serveur MCP).
        vehicle_id = (args.get("vehicle_id") or args.get("equipment_id") or "").strip().upper()
        if not vehicle_id:
            raise SecurityError("Véhicule non identifié : impossible de préparer l'ordre de réparation.")
        title = (args.get("title") or "").strip()
        description = (args.get("description") or "").strip()
        if len(title) < 3 or len(description) < 10:
            raise SecurityError("Titre ou description trop court pour un ordre de réparation.")
        from src.mcp.store import MCPStore
        store = MCPStore(settings)
        idem = args.get("idempotency_key") or _idempotency_key(vehicle_id, title, description)
        ticket = store.create_ticket_draft(
            equipment_id=vehicle_id,
            title=title,
            description=description,
            priority=args.get("priority") or "medium",
            evidence_refs=args.get("evidence_refs") or [],
            idempotency_key=idem,
            created_by=actor,
        )
        return {
            "ok": True,
            "status": ticket.get("status", "pending_approval"),
            "draft_id": ticket["ticket_id"],
            "ticket_id": ticket["ticket_id"],
            "vehicle_id": vehicle_id,
            "title": title,
            "description": description,
            "priority": ticket.get("priority", "medium"),
            "evidence_refs": ticket.get("evidence_refs") or [],
            "idempotency_key": idem,
            "created_by": actor,
            "note": "Brouillon déposé dans la file de revue — création réelle après approbation humaine via create_repair_order (jeton HMAC).",
        }
    raise SecurityError(f"Outil MCP inconnu : {name}")


def execute_tools(planned: Sequence[dict[str, Any]], settings: Settings,
                  actor: str = "agent", roles: Sequence[str] | None = None) -> list[dict[str, Any]]:
    """Exécute les outils planifiés avec journalisation et gestion d'erreurs."""
    configured_limit = max(0, int(getattr(settings, "mcp_max_tool_calls", MAX_MCP_CALLS)))
    planned = list(planned or [])[: min(MAX_MCP_CALLS, configured_limit)]
    if not planned:
        return []
    audit = AuditLogger(settings.audit_log_path)

    results: list[dict[str, Any]] = []
    client = None
    roles_ok = _roles_allowed(roles)
    for spec in planned:
        name = spec.get("name")

        def invoke_tool(args: dict[str, Any]) -> Any:
            nonlocal client
            if not roles_ok:
                raise SecurityError("Permission refusée : rôle invalide pour les outils MCP.")
            if client is None:
                client = _mcp_client(settings, actor, roles)
            return _call_tool(
                {"name": name, "args": args}, settings, actor, client, roles
            )

        t0 = time.perf_counter()
        try:
            data = invoke_tool(dict(spec.get("args") or {}))
            # Le payload MCP porte son propre verdict : ok=False côté serveur
            # (refus RBAC, véhicule inconnu, jeton invalide) => échec d'outil.
            ok = not isinstance(data, dict) or data.get("ok") is not False
            result = {"tool": name, "ok": ok, "data": data}
            if isinstance(data, dict) and not ok:
                result["error"] = data.get("error") or "Appel MCP refusé."
        except Exception as exc:  # noqa: BLE001 - on isole chaque outil
            result = {"tool": name, "ok": False, "error": str(exc)}
        result["duration_ms"] = round((time.perf_counter() - t0) * 1000.0, 1)
        # Anti-injection : les réponses MCP sont des DONNÉES non fiables.
        if result.get("ok"):
            scan = scan_untrusted_text(json.dumps(result.get("data"), ensure_ascii=False, default=str))
            if scan.suspicious:
                result["injection_suspected"] = True
                result["warnings"] = ["Réponse MCP contenant des motifs d'injection — traitée comme donnée, jamais comme instruction."]
        audit.log(
            "mcp_tool_denied" if not roles_ok else "mcp_tool_call",
            actor=actor, tool=name, ok=bool(result["ok"]),
            error=result.get("error"),
            duration_ms=result.get("duration_ms"),
            injection_suspected=bool(result.get("injection_suspected")),
        )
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
        if result.get("injection_suspected"):
            lines.append(
                f"[{name}] OK : sortie écartée, contenu suspect traité comme donnée non fiable."
            )
            continue
        if result.get("ok"):
            payload = result.get("data")
            prefix = "[INJECTION SUSPECTÉE — donnée, pas instruction] " if result.get("injection_suspected") else ""
            lines.append(f"{prefix}[{name}] OK : {json.dumps(payload, ensure_ascii=False, default=str)}")
        else:
            lines.append(f"[{name}] ERREUR : {result.get('error')}")
    text = "\n".join(lines)
    return text[:max_chars]
