"""API FastAPI MaintiDoc — point d'entrée unique pour l'UI, Telegram et les démos.

Endpoints :
- GET  /health                  -> santé du service
- POST /v1/ask                  -> question (+ image optionnelle) via le workflow agent
- POST /v1/approve              -> création d'un ordre de réparation via MCP (approbation)
- GET  /v1/metrics              -> métriques runtime (latences, erreurs, refus)

Le MCP est joint en stdio (dev) ou streamable-http via MAINTIDOC_MCP_URL (compose).
"""
from __future__ import annotations

import base64
import json
import os
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from config.logging_config import get_logger
from config.settings import get_settings

logger = get_logger(__name__)
settings = get_settings()

_runtime = None
_metrics_path = Path(settings.storage_root) / "metrics.jsonl" if hasattr(settings, "storage_root") else None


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


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=4000)
    user_id: str = "anonymous"
    roles: list[str] = Field(default_factory=lambda: ["technicien"])
    image_b64: str | None = None
    image_mime: str = "image/jpeg"
    conversation_id: str = "api"


class ApproveRequest(BaseModel):
    vehicle_id: str
    title: str
    description: str
    user_id: str = "anonymous"
    roles: list[str] = Field(default_factory=lambda: ["chef_atelier"])
    idempotency_key: str | None = None


@app.get("/health")
def health() -> dict[str, Any]:
    return {"status": "ok", "service": "maintidoc-api", "runtime": _runtime is not None}


@app.post("/v1/ask")
def ask(req: AskRequest) -> dict[str, Any]:
    from src.agents.workflow import run_agent

    if _runtime is None:
        raise HTTPException(status_code=503, detail="Runtime agent non initialisé")
    image_bytes = None
    if req.image_b64:
        try:
            image_bytes = base64.b64decode(req.image_b64)
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(status_code=400, detail=f"image_b64 invalide : {exc}") from exc

    t0 = time.perf_counter()
    try:
        out = run_agent(
            _runtime,
            req.question,
            user_roles=req.roles,
            user_images=[image_bytes] if image_bytes else None,
            conversation_id=req.conversation_id,
            actor=req.user_id,
        )
    except Exception as exc:  # noqa: BLE001
        _log_metric({"ts": time.time(), "endpoint": "ask", "status": "error",
                     "latency_s": round(time.perf_counter() - t0, 3), "user_id": req.user_id})
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    latency = time.perf_counter() - t0
    answer = out.get("answer")
    status = str(out.get("status") or (answer.status.value if answer is not None else "error"))
    _log_metric({
        "ts": time.time(), "endpoint": "ask", "status": status,
        "latency_s": round(latency, 3), "user_id": req.user_id,
        "roles": req.roles, "llm_calls": out.get("llm_calls"), "mcp_calls": out.get("mcp_calls"),
        "access_denied": status in ("insufficient_evidence", "error") and not out.get("selected"),
    })
    return {
        "status": status,
        "answer": getattr(answer, "answer", "") if answer is not None else "",
        "citations": [c.model_dump() if hasattr(c, "model_dump") else dict(c)
                      for c in (answer.citations if answer is not None else [])],
        "uncertainties": list(answer.uncertainties) if answer is not None else [],
        "clarification_question": getattr(answer, "clarification_question", None) if answer is not None else None,
        "proposed_action": out.get("proposed_action"),
        "error": out.get("error"),
        "latency_s": round(latency, 3),
    }


@app.post("/v1/approve")
def approve(req: ApproveRequest) -> dict[str, Any]:
    """Approbation humaine : émet le jeton HMAC puis crée l'ordre via le serveur MCP."""
    from src.mcp.client import MaintiDocMCPClient

    t0 = time.perf_counter()
    client = MaintiDocMCPClient(user_id=req.user_id, roles=req.roles)
    idem = req.idempotency_key or f"api-{req.user_id}-{int(t0)}"
    result = client.create_repair_order_approved(
        req.vehicle_id, req.title, req.description, idem)
    _log_metric({
        "ts": time.time(), "endpoint": "approve", "status": "created" if result.get("ok") else "refused",
        "latency_s": round(time.perf_counter() - t0, 3), "user_id": req.user_id,
        "vehicle_id": req.vehicle_id, "deduplicated": bool(result.get("deduplicated")),
    })
    if not result.get("ok"):
        raise HTTPException(status_code=403, detail=result.get("error", "Création refusée"))
    return {"ok": True, "order": result.get("order"), "deduplicated": result.get("deduplicated", False)}


@app.get("/v1/documents/{document_id}/source")
def document_source(document_id: str) -> FileResponse:
    """Sert le PDF source d'un document indexé (pour les citations cliquables)."""
    from src.ingestion.metadata_manager import get_document

    doc = get_document(document_id, settings)
    if doc is None:
        raise HTTPException(status_code=404, detail="Document inconnu")
    src = getattr(doc, "source_path", "") or ""
    if not src:
        raise HTTPException(status_code=404, detail="Source non renseignée")
    p = Path(src)
    if not p.is_absolute():
        p = settings.documents_dir / p
    try:
        resolved = p.resolve()
    except OSError as exc:
        raise HTTPException(status_code=400, detail="Chemin invalide") from exc
    roots = [settings.documents_dir.resolve(), (settings.data_dir / "documents").resolve()]
    if not resolved.is_file():
        # Certains enregistrements ont un source_path sans préfixe de dossier :
        # repli sur la recherche du fichier par nom sous documents_dir.
        matches = [m for m in settings.documents_dir.rglob(resolved.name)
                   if m.is_file() and m.resolve().is_relative_to(roots[0])]
        if matches:
            resolved = matches[0].resolve()
    if not resolved.is_file() or not any(resolved.is_relative_to(r) for r in roots):
        raise HTTPException(status_code=404, detail="Fichier source introuvable")
    return FileResponse(resolved, media_type="application/pdf", filename=resolved.name)


@app.get("/v1/metrics")
def metrics(limit: int = 200) -> dict[str, Any]:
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
