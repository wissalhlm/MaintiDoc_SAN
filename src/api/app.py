"""API FastAPI MaintiDoc — point d'entrée unique pour l'UI, Telegram et les démos.

Endpoints :
- GET  /health                          -> santé du service (public)
- POST /v1/auth/login                   -> login username/password -> jeton HMAC
- POST /v1/ask                          -> question (+ image optionnelle), authentifié
- POST /v1/approve                      -> tickets:approve requis
- GET  /v1/documents/{id}/source        -> authentifié (?access_token= accepté)
- GET  /v1/metrics                      -> settings:manage requis

Authentification : ``Authorization: Bearer <jeton>`` (émis par /v1/auth/login,
HMAC-SHA256 via MAINTIDOC_API_TOKEN_SECRET) ou, pour les liens PDF navigateur,
``?access_token=``. Le rôle est relu depuis auth_users.json à chaque requête.

Service-to-service (Telegram) : en-têtes ``X-Service-Token``
(MAINTIDOC_API_SERVICE_TOKEN) + ``X-On-Behalf-Of: <username>``.

Le MCP est joint en stdio (dev) ou streamable-http via MAINTIDOC_MCP_URL (compose).
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import Depends, FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, JSONResponse, Response
from pydantic import BaseModel, Field

from config.logging_config import get_logger
from config.settings import Settings, get_settings
from src.common.exceptions import MaintiDocError, SecurityError
from src.security.api_tokens import issue_api_token, verify_api_token
from src.security.audit_logger import AuditLogger
from src.security.authentication import (
    AuthenticatedUser,
    authenticate,
    get_user_by_username,
)
from src.security.authorization import require_permission

logger = get_logger(__name__)
settings = get_settings()

_runtime = None
_metrics_path = Path(settings.storage_root) / "metrics.jsonl" if hasattr(settings, "storage_root") else None

# Rôles fonctionnels transmis au workflow agent (filtrage des preuves).
# Le rôle applicatif (admin/technician) vient de auth_users.json, jamais du client.
_WORKFLOW_ROLES: dict[str, list[str]] = {
    "admin": ["admin", "administrateur"],
    "technician": ["technician", "technicien"],
    "reader": ["reader", "lecteur"],
}


def _settings() -> Settings:
    return settings


def _audit(event: str, actor: str = "api", **details: Any) -> None:
    """Journal d'audit best-effort : jamais bloquant pour la requête."""
    try:
        AuditLogger(Path(_settings().audit_log_path)).log(event, actor=actor, **details)
    except Exception as exc:  # noqa: BLE001
        logger.warning("audit indisponible : %s", exc)


def _metrics_file() -> Path:
    global _metrics_path
    if _metrics_path is None:
        _metrics_path = Path(os.getenv("MAINTIDOC_METRICS_PATH", "storage/metrics.jsonl"))
    return _metrics_path


def _log_metric(entry: dict[str, Any]) -> None:
    """Journal minimal : latence, statut, erreurs, refus d'accès (pas de contenu)."""
    try:
        path = _metrics_file()
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    except Exception as exc:  # noqa: BLE001
        logger.warning("metrics.jsonl indisponible : %s", exc)


def _maybe_migrate_qdrant() -> None:
    """Si Qdrant URL configuré et serveur vide alors qu'un index local existe,
    migre les collections automatiquement (premier démarrage Docker)."""
    if not settings.qdrant_url:
        return
    try:
        from qdrant_client import QdrantClient
        from qdrant_client.http import models as qm

        remote = QdrantClient(url=settings.qdrant_url, timeout=30)
        remote_names = {c.name for c in remote.get_collections().collections}
        if remote_names:
            return
        local_path = Path(settings.qdrant_path)
        if not local_path.exists():
            return
        local = QdrantClient(path=str(local_path))
        local_names = {c.name for c in local.get_collections().collections}
        if not local_names:
            return
        for name in local_names:
            info = local.get_collection(name)
            dim = info.config.params.vectors.size
            remote.create_collection(
                collection_name=name,
                vectors_config=qm.VectorParams(size=dim, distance=qm.Distance.COSINE),
            )
            offset, total = None, 0
            while True:
                points, offset = local.scroll(name, limit=256, offset=offset,
                                              with_payload=True, with_vectors=True)
                if not points:
                    break
                batch = [{"id": p.id, "vector": p.vector, "payload": p.payload or {}}
                         for p in points]
                remote.upsert(name, batch)
                total += len(points)
                if offset is None:
                    break
            logger.info("Migration Qdrant %s : %d points", name, total)
        remote.close()
        local.close()
    except Exception as exc:  # noqa: BLE001
        logger.warning("Auto-migration Qdrant impossible : %s", exc)


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _runtime
    _maybe_migrate_qdrant()
    from src.agents.nodes import AgentRuntime
    _runtime = AgentRuntime(settings)
    yield
    if _runtime is not None:
        _runtime.close()
        _runtime = None


app = FastAPI(title="MaintiDoc API", version="1.0.0", lifespan=lifespan)


# ------------------------------------------------------------------ erreurs
@app.exception_handler(SecurityError)
async def _security_error_handler(request: Request, exc: SecurityError) -> JSONResponse:
    """Refus d'authentification / autorisation -> 403, message sûr."""
    actor = getattr(request.state, "actor", None) or "anonymous"
    _audit("api.security_denied", actor=actor, path=request.url.path, reason=str(exc)[:200])
    return JSONResponse(status_code=403, content={"detail": str(exc)})


@app.exception_handler(MaintiDocError)
async def _maintidoc_error_handler(request: Request, exc: MaintiDocError) -> JSONResponse:
    """Erreur métier -> 400, message domaine (déjà rédigé pour l'utilisateur)."""
    return JSONResponse(status_code=400, content={"detail": str(exc)[:300]})


@app.exception_handler(Exception)
async def _generic_error_handler(request: Request, exc: Exception) -> JSONResponse:
    """Erreur inattendue -> 500 SANS détail interne (pas de fuite)."""
    logger.exception("Erreur interne API sur %s", request.url.path)
    return JSONResponse(status_code=500, content={"detail": "Erreur interne du serveur."})


# -------------------------------------------------------------- authentification
def _resolve_user(request: Request, access_token: str | None = None) -> AuthenticatedUser | None:
    """Résout l'utilisateur : Bearer, ?access_token= (liens PDF), ou service-to-service."""
    cfg = _settings()

    auth = request.headers.get("authorization", "")
    token = ""
    if auth[:7].lower() == "bearer ":
        token = auth[7:].strip()
    elif access_token:
        token = access_token.strip()
    if token:
        username = verify_api_token(token, cfg)
        # Le rôle est relu depuis auth_users.json à chaque requête.
        return get_user_by_username(username, cfg) if username else None

    # Service-to-service : X-Service-Token + X-On-Behalf-Of.
    svc = request.headers.get("x-service-token", "")
    expected = (getattr(cfg, "api_service_token", "") or "").strip()
    if svc and expected and hmac.compare_digest(svc, expected):
        on_behalf = request.headers.get("x-on-behalf-of", "")
        return get_user_by_username(on_behalf, cfg)
    return None


def get_current_user(request: Request,
                     access_token: str | None = Query(default=None)) -> AuthenticatedUser:
    user = _resolve_user(request, access_token)
    if user is None:
        _audit("api.auth_failed", actor="anonymous", path=request.url.path)
        raise HTTPException(status_code=401, detail="Authentification requise.")
    request.state.actor = user.username
    return user


def require_api_permission(permission: str):
    """Dependency : authentification + permission RBAC."""
    def _dep(request: Request,
             access_token: str | None = Query(default=None)) -> AuthenticatedUser:
        user = _resolve_user(request, access_token)
        if user is None:
            _audit("api.auth_failed", actor="anonymous", path=request.url.path)
            raise HTTPException(status_code=401, detail="Authentification requise.")
        try:
            require_permission(user, permission)
        except SecurityError:
            _audit("api.permission_denied", actor=user.username,
                   path=request.url.path, permission=permission)
            raise
        request.state.actor = user.username
        return user
    return _dep


def _workflow_roles(user: AuthenticatedUser) -> list[str]:
    return list(_WORKFLOW_ROLES.get(user.role.value, [user.role.value]))


# ------------------------------------------------------------------ schémas
class LoginRequest(BaseModel):
    username: str = Field(min_length=1, max_length=128)
    password: str = Field(min_length=1, max_length=256)


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=4000)
    image_b64: str | None = None
    image_mime: str = "image/jpeg"
    conversation_id: str = "api"


class ApproveRequest(BaseModel):
    vehicle_id: str | None = None
    title: str | None = None
    description: str | None = None
    ticket_id: str | None = None
    idempotency_key: str | None = None


class RejectRequest(BaseModel):
    ticket_id: str
    reason: str | None = None


# ------------------------------------------------------------------ endpoints
@app.get("/health")
def health() -> dict[str, Any]:
    return {"status": "ok", "service": "maintidoc-api", "runtime": _runtime is not None}


@app.post("/v1/auth/login")
def login(req: LoginRequest) -> dict[str, Any]:
    """Authentifie (bcrypt + anti-brute-force) et émet un jeton HMAC."""
    cfg = _settings()
    try:
        user = authenticate(req.username, req.password, cfg)
    except SecurityError as exc:
        _audit("api.login_failed", actor=(req.username or "").strip()[:64] or "anonymous",
               reason=str(exc)[:200])
        raise
    token = issue_api_token(user.username, cfg)
    ttl = int(getattr(cfg, "api_token_ttl_seconds", 28800) or 28800)
    _audit("api.login_success", actor=user.username)
    return {
        "access_token": token,
        "token_type": "bearer",
        "expires_in": ttl,
        "user": {"username": user.username, "role": user.role.value,
                 "display_name": user.display_name},
    }


@app.get("/v1/history")
def history(user: AuthenticatedUser = Depends(get_current_user)) -> dict[str, Any]:
    """Questions de l'utilisateur connecté uniquement."""
    from src.services.history import read_history
    return {"items": read_history(_settings().storage_dir, user.username)}


@app.delete("/v1/history")
def delete_history(user: AuthenticatedUser = Depends(get_current_user)) -> dict[str, Any]:
    from src.services.history import clear_history
    clear_history(_settings().storage_dir, user.username)
    return {"ok": True}


@app.post("/v1/ask")
def ask(req: AskRequest, user: AuthenticatedUser = Depends(get_current_user)) -> dict[str, Any]:
    from src.agents.workflow import run_agent

    if _runtime is None:
        raise HTTPException(status_code=503, detail="Runtime agent non initialisé")
    image_bytes = None
    if req.image_b64:
        try:
            image_bytes = base64.b64decode(req.image_b64)
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(status_code=400, detail=f"image_b64 invalide : {exc}") from exc

    if (req.question or "").strip():
        from src.services.history import add_question
        try:
            add_question(_settings().storage_dir, user.username, req.question)
        except OSError:
            pass  # l'historique ne doit jamais bloquer une réponse

    t0 = time.perf_counter()
    try:
        out = run_agent(
            _runtime,
            req.question,
            user_roles=_workflow_roles(user),
            user_images=[image_bytes] if image_bytes else None,
            conversation_id=req.conversation_id,
            actor=user.username,
        )
    except Exception:
        _log_metric({"ts": time.time(), "endpoint": "ask", "status": "error",
                     "latency_s": round(time.perf_counter() - t0, 3),
                     "user_id": user.username})
        raise

    latency = time.perf_counter() - t0
    answer = out.get("answer")
    status = str(out.get("status") or (answer.status.value if answer is not None else "error"))
    _log_metric({
        "ts": time.time(), "endpoint": "ask", "status": status,
        "latency_s": round(latency, 3), "user_id": user.username,
        "roles": _workflow_roles(user), "llm_calls": out.get("llm_calls"), "mcp_calls": out.get("mcp_calls"),
        "agents": out.get("selected_agents") or [],
        "access_denied": status in ("insufficient_evidence", "error") and not out.get("selected"),
    })
    # Brouillon d'ordre proposé par agent_maintenance (file de revue humaine).
    proposed_order = None
    for result in out.get("tool_results") or []:
        if (isinstance(result, dict) and result.get("tool") == "prepare_repair_order"
                and result.get("ok") and isinstance(result.get("data"), dict)):
            data = result["data"]
            proposed_order = {
                "ticket_id": data.get("ticket_id") or data.get("draft_id"),
                "vehicle_id": data.get("vehicle_id"),
                "title": data.get("title"),
                "description": data.get("description"),
                "priority": data.get("priority"),
                "idempotency_key": data.get("idempotency_key"),
            }
            break
    return {
        "status": status,
        "answer": getattr(answer, "answer", "") if answer is not None else "",
        "citations": [c.model_dump() if hasattr(c, "model_dump") else dict(c)
                      for c in (answer.citations if answer is not None else [])],
        "uncertainties": list(answer.uncertainties) if answer is not None else [],
        "clarification_question": getattr(answer, "clarification_question", None) if answer is not None else None,
        "proposed_action": (out.get("proposed_action")
                            or getattr(answer, "proposed_action", None)),
        "proposed_order": proposed_order,
        "error": out.get("error"),
        "latency_s": round(latency, 3),
    }


@app.post("/v1/reject")
def reject(req: RejectRequest,
           user: AuthenticatedUser = Depends(require_api_permission("tickets:approve"))) -> dict[str, Any]:
    """Refus humain d'un brouillon en attente (statut -> rejected)."""
    from src.human_review.approval_manager import ApprovalManager
    try:
        ticket = ApprovalManager(_settings()).reject(
            req.ticket_id, actor=user.username, actor_role=user.role.value, reason=req.reason)
    except MaintiDocError as exc:
        raise HTTPException(status_code=403, detail=str(exc)[:300])
    return {"ok": True, "ticket": ticket}


@app.post("/v1/approve")
def approve(req: ApproveRequest,
            user: AuthenticatedUser = Depends(require_api_permission("tickets:approve"))) -> dict[str, Any]:
    """Approbation humaine : crée l'ordre via le serveur MCP.

    Deux modes :
    - ``ticket_id`` : approuve un brouillon de la file de revue via
      ApprovalManager (statut pending_approval -> created_simulated,
      anti double-validation au niveau brouillon, audit complet).
    - sinon : création directe via le client MCP avec jeton HMAC lié à
      l'approbateur (vehicle_id/title/description + idempotency_key).
    """
    t0 = time.perf_counter()

    if req.ticket_id:
        from src.human_review.approval_manager import ApprovalManager
        try:
            ticket = ApprovalManager(_settings()).approve(
                req.ticket_id, actor=user.username, actor_role=user.role.value)
        except MaintiDocError as exc:
            _log_metric({"ts": time.time(), "endpoint": "approve", "status": "refused",
                         "latency_s": round(time.perf_counter() - t0, 3),
                         "user_id": user.username, "ticket_id": req.ticket_id})
            _audit("api.approve", actor=user.username, ok=False,
                   ticket_id=req.ticket_id, reason=str(exc)[:200])
            raise HTTPException(status_code=403, detail=str(exc)[:300])
        _log_metric({"ts": time.time(), "endpoint": "approve", "status": "created",
                     "latency_s": round(time.perf_counter() - t0, 3),
                     "user_id": user.username, "ticket_id": req.ticket_id,
                     "vehicle_id": ticket.get("equipment_id")})
        _audit("api.approve", actor=user.username, ok=True,
               ticket_id=req.ticket_id, vehicle_id=ticket.get("equipment_id"))
        return {"ok": True,
                "order": {"order_id": ticket.get("mcp_order_id") or ticket.get("ticket_id"),
                          "ticket_id": ticket.get("ticket_id"),
                          "vehicle_id": ticket.get("equipment_id"),
                          "title": ticket.get("title"),
                          "status": ticket.get("status")},
                "ticket": ticket}

    if not (req.vehicle_id and req.title and req.description):
        raise HTTPException(status_code=400,
                            detail="ticket_id ou vehicle_id/title/description requis.")
    from src.mcp.client import MaintiDocMCPClient
    client = MaintiDocMCPClient(
        user_id=user.username,
        roles=user.roles,
        secret=_settings().approval_hmac_secret or None,
    )
    idem = req.idempotency_key or f"api-{user.username}-{int(t0)}"
    result = client.create_repair_order_approved(
        req.vehicle_id, req.title, req.description, idem)
    _log_metric({
        "ts": time.time(), "endpoint": "approve", "status": "created" if result.get("ok") else "refused",
        "latency_s": round(time.perf_counter() - t0, 3), "user_id": user.username,
        "vehicle_id": req.vehicle_id, "deduplicated": bool(result.get("deduplicated")),
    })
    _audit("api.approve", actor=user.username, ok=bool(result.get("ok")),
           vehicle_id=req.vehicle_id)
    if not result.get("ok"):
        raise HTTPException(status_code=403, detail=result.get("error", "Création refusée"))
    return {"ok": True, "order": result.get("order"), "deduplicated": result.get("deduplicated", False)}


@app.get("/v1/documents/{document_id}/source")
def document_source(document_id: str,
                    user: AuthenticatedUser = Depends(get_current_user)) -> FileResponse:
    """Sert le PDF source d'un document indexé (pour les citations cliquables).

    ``?access_token=`` est accepté ici pour les liens <a href> du navigateur
    (un <a> ne peut pas porter d'en-tête Authorization).
    """
    from src.ingestion.metadata_manager import get_document

    doc = get_document(document_id, _settings())
    if doc is None:
        raise HTTPException(status_code=404, detail="Document inconnu")
    src = getattr(doc, "source_path", "") or ""
    if not src:
        raise HTTPException(status_code=404, detail="Source non renseignée")
    p = Path(src)
    if not p.is_absolute():
        p = _settings().documents_dir / p
    try:
        resolved = p.resolve()
    except OSError as exc:
        raise HTTPException(status_code=400, detail="Chemin invalide") from exc
    roots = [_settings().documents_dir.resolve(), (_settings().data_dir / "documents").resolve()]
    if not resolved.is_file():
        # Certains enregistrements ont un source_path sans préfixe de dossier :
        # repli sur la recherche du fichier par nom sous documents_dir.
        matches = [m for m in _settings().documents_dir.rglob(resolved.name)
                   if m.is_file() and m.resolve().is_relative_to(roots[0])]
        if matches:
            resolved = matches[0].resolve()
    if not resolved.is_file() or not any(resolved.is_relative_to(r) for r in roots):
        raise HTTPException(status_code=404, detail="Fichier source introuvable")
    return FileResponse(resolved, media_type="application/pdf", filename=resolved.name,
                        content_disposition_type="inline")


@app.get("/v1/documents/{document_id}/pages/{page}")
def document_page(document_id: str, page: int,
                  user: AuthenticatedUser = Depends(get_current_user)) -> Response:
    """Aperçu PNG d'une page citée (mêmes contrôles que la source PDF)."""
    import pymupdf

    source = document_source(document_id, user)
    with pymupdf.open(source.path) as pdf:
        if not 1 <= page <= pdf.page_count:
            raise HTTPException(status_code=404, detail="Page inconnue")
        sheet = pdf[page - 1]
        zoom = min(2.0, 1400 / max(sheet.rect.width, sheet.rect.height))
        png = sheet.get_pixmap(matrix=pymupdf.Matrix(zoom, zoom)).tobytes("png")
    return Response(content=png, media_type="image/png")


@app.get("/v1/monitoring/summary")
def monitoring_summary(
        user: AuthenticatedUser = Depends(require_api_permission("settings:manage"))) -> dict[str, Any]:
    """Vue consolidée temps réel : services, agents, MCP, tickets, logs.

    Données réelles uniquement (metrics.jsonl, audit.jsonl, tickets.json,
    sondes HTTP) — aucun appel LLM. Réservé aux administrateurs.
    """
    from src.api.monitoring import build_summary
    return build_summary(_settings(), _metrics_file())


@app.get("/v1/metrics")
def metrics(limit: int = 200,
            user: AuthenticatedUser = Depends(require_api_permission("settings:manage"))) -> dict[str, Any]:
    path = _metrics_file()
    rows: list[dict[str, Any]] = []
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines()[-limit:]:
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    lat = sorted(float(r["latency_s"]) for r in rows if r.get("latency_s") is not None)
    p95 = lat[min(len(lat) - 1, int(0.95 * (len(lat) - 1)))] if lat else None
    return {
        "count": len(rows),
        "by_status": {s: sum(1 for r in rows if r.get("status") == s)
                      for s in sorted({str(r.get("status")) for r in rows})},
        "access_denied": sum(1 for r in rows if r.get("access_denied")),
        "errors": sum(1 for r in rows if r.get("status") == "error"),
        "latency_median_s": lat[len(lat) // 2] if lat else None,
        "latency_p95_s": p95,
        "recent": rows[-20:],
    }