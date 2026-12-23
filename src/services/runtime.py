"""Conteneur d'application de l'assistant RAG automobile.

Assemble la pile active : DocumentIndexer (ingestion/Qdrant), Retriever
(recherche hybride + reranking), ResponseGenerator (LLM + citations),
AgentRuntime (graphe LangGraph) et MCPStore (équipements/tickets simulés).

Expose aussi une interface de compatibilité (`ask`, `indexing`, `demo_db`,
`mcp_client`, `prepare_ticket_form`, `confirm_ticket_creation`) utilisée par
`app.py` et les tests de bout en bout.
"""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

from config.logging_config import get_logger, setup_logging
from config.settings import Settings, get_settings
from src.agents.nodes import AgentRuntime as _AgentRuntime
from src.agents.workflow import classify_intent, run_agent
from src.common.models import enum_value
from src.human_review.approval_manager import ApprovalManager
from src.llm.response_generator import ResponseGenerator
from src.mcp.client import MaintiDocMCPClient
from src.mcp.demo_db import DemoDB
from src.mcp.store import MCPStore
from src.mcp.ticket_tools import CreateTicketInput
from src.retrieval.retrieval import Retriever
from src.utils.helpers import resolve_asset_path
from src.vectorstore.indexer import DocumentIndexer

logger = get_logger(__name__)

_STATUS_MAP = {
    "answered": "answered",
    "insufficient_evidence": "abstained",
    "needs_clarification": "needs_clarification",
    "error": "error",
}


class _IndexingCompat:
    """Adapte DocumentIndexer à l'API historique `indexing.index_pdf/inventory`."""

    def __init__(self, indexer: DocumentIndexer, settings: Settings):
        self._indexer = indexer
        self._settings = settings

    def index_pdf(self, pdf_path: Path, document_id: str | None = None,
                  force_reindex: bool = False) -> dict:
        pdf_path = Path(pdf_path)
        pdf_bytes = pdf_path.read_bytes()
        if force_reindex:
            # Suppression des points existants pour ce SHA avant réindexation.
            import hashlib
            digest = hashlib.sha256(pdf_bytes).hexdigest()
            if self._indexer.store.is_indexed(digest):
                self._indexer.store.delete_by_document(digest)
        result = self._indexer.index_pdf_bytes(pdf_bytes, pdf_path.name)
        doc = result.document
        upserted_text = result.upserted.get("text", 0)
        upserted_image = result.upserted.get("image", 0)
        if result.unchanged:
            status = "skipped_already_indexed"
        else:
            status = "indexed"
        counts = self._indexer.store.collection_stats()
        return {
            "status": status,
            "document_id": doc.document_id,
            "document_name": doc.file_name,
            "document_sha256": doc.sha256,
            "upserted": {"text": upserted_text, "visual": upserted_image},
            "qdrant_points": {"text": counts.get(self._indexer.store.text_collection, 0),
                              "visual": counts.get(self._indexer.store.image_collection, 0)},
            "message": result.message,
        }

    def inventory(self) -> dict:
        from src.ingestion.metadata_manager import list_documents, load_elements

        elements = []
        totals = {"texts": 0, "tables": 0, "images": 0}
        for doc in list_documents(self._settings):
            for el in load_elements(doc.document_id, self._settings):
                mod = enum_value(el.type)
                totals[{"text": "texts", "table": "tables", "image": "images", "ocr": "texts"}.get(mod, "texts")] += 1
                resolved = resolve_asset_path(el.image_path or el.image_relpath, self._settings.storage_dir)
                elements.append(SimpleNamespace(
                    element_id=el.element_id,
                    document_id=el.document_id,
                    page=el.page,
                    modality=mod,
                    text=el.content,
                    figure_id=el.figure_id or "",
                    image_path=str(resolved) if resolved else "",
                    width=el.width or 0,
                    height=el.height or 0,
                ))
        docs = self._indexer.store.indexed_documents()
        counts = self._indexer.store.collection_stats()
        emb = self._indexer.embeddings
        degraded = getattr(emb, "_degraded", False)
        text_name = getattr(getattr(emb, "_text_embedder", None), "name", None) or self._settings.text_embedding_model
        visual_name = getattr(getattr(emb, "_image_embedder", None), "name", None) or self._settings.image_embedding_model
        return {
            "indexed_documents": docs,
            "qdrant_points": {"text": counts.get(self._indexer.store.text_collection, 0),
                              "visual": counts.get(self._indexer.store.image_collection, 0)},
            "text_embedder": f"{text_name}{' (dégradé)' if degraded else ''}",
            "visual_embedder": f"{visual_name}{' (dégradé)' if degraded else ''}",
            "ocr_available": False,
            "elements": elements,
            "totals": totals,
        }


class MaintiDocRuntime:
    def __init__(self, settings: Settings | None = None):
        self.settings = settings or get_settings()
        setup_logging(level="INFO", log_file=self.settings.project_root / "logs" / "maintidoc.log")
        self.settings.ensure_dirs()

        self.retriever = Retriever(self.settings)
        self.generator = ResponseGenerator(self.settings)
        self.agent_runtime = _AgentRuntime(
            self.settings, retriever=self.retriever, generator=self.generator
        )
        self.indexer = DocumentIndexer(self.settings)
        self.indexing = _IndexingCompat(self.indexer, self.settings)
        self.mcp_store = MCPStore(self.settings)  # file JSON : file d'attente des brouillons (revue humaine)
        self.approval_manager = ApprovalManager(self.settings)
        self._demo_db = DemoDB(Path(self.settings.mcp_data_dir) / "maintidoc_demo.db")
        # Compatibilité UI : objet exposant le nom du modèle LLM actif.
        try:
            llm_available = bool(self.generator.llm.is_available())
        except Exception:
            llm_available = False
        self.llm = SimpleNamespace(
            name="ollama" if llm_available else "unavailable",
            model=self.generator.llm.model,
        )
        # Client MCP stdio réel (serveur src/mcp/server.py + base SQLite fictive).
        self.mcp_client = MaintiDocMCPClient(
            user_id="ui-user",
            roles=["admin"],
            db_path=Path(self.settings.mcp_data_dir) / "maintidoc_demo.db",
            secret=getattr(self.settings, "approval_hmac_secret", "") or None,
        )
        self.traces: list = []
        self.graph = None

    # -- Couche de compatibilité (ex-MaintiDocMCPClient / DemoDB) -------------
    def list_equipment(self) -> list[dict]:
        """Véhicules fictifs SQLite, exposés sous l'ancien format equipment_id."""
        out = []
        for v in self._demo_db.list_vehicles():
            out.append({
                "equipment_id": v["vehicle_id"],
                "vehicle_id": v["vehicle_id"],
                "name": f"{v.get('brand', '')} {v.get('model', '')}".strip(),
                "brand": v.get("brand"), "model": v.get("model"), "year": v.get("year"),
                "plate": v.get("plate"),
            })
        return out

    def get_equipment_history(self, equipment_id: str = "VEH-2000") -> dict:
        """Historique via le serveur MCP stdio (client), format compatible UI."""
        res = self.mcp_client.get_vehicle_history(equipment_id)
        if not res.get("ok"):
            return {"ok": False, "error": res.get("error", "Erreur MCP"),
                    "known_equipment": [v["vehicle_id"] for v in self._demo_db.list_vehicles()]}
        vehicle = res.get("vehicle") or {}
        interventions = res.get("interventions") or res.get("history") or []
        history = [
            {
                "event_id": e.get("event_id"),
                "occurred_at": e.get("occurred_at"),
                "kind": e.get("kind"),
                "axis": e.get("axis"),
                "severity": e.get("severity", "info"),
                "summary": e.get("summary", ""),
                "doc_ref": e.get("doc_ref"),
            }
            for e in interventions
        ]
        equipment = {
            "equipment_id": res.get("equipment_id") or vehicle.get("vehicle_id"),
            "name": f"{vehicle.get('brand', '')} {vehicle.get('model', '')}".strip(),
            "brand": vehicle.get("brand"), "model": vehicle.get("model"),
            "year": vehicle.get("year"), "plate": vehicle.get("plate"),
        }
        return {"ok": True, "equipment_id": equipment["equipment_id"],
                "equipment": equipment, "history": history,
                "interventions": interventions, "vehicle": vehicle,
                "fictive_data": True}

    def get_open_tickets(self, equipment_id: str = "") -> dict:
        """Ordres de réparation ouverts via le serveur MCP stdio."""
        res = self.mcp_client.get_open_repair_orders(equipment_id or "")
        if not res.get("ok"):
            return {"ok": False, "error": res.get("error", "Erreur MCP"), "tickets": []}
        tickets = []
        for o in res.get("orders") or res.get("tickets") or []:
            tickets.append({
                "ticket_id": o.get("order_id"),
                "order_id": o.get("order_id"),
                "equipment_id": o.get("vehicle_id"),
                "vehicle_id": o.get("vehicle_id"),
                "title": o.get("title"),
                "description": o.get("description"),
                "priority": o.get("priority"),
                "status": o.get("status"),
                "created_at": o.get("created_at"),
            })
        return {"ok": True, "tickets": tickets, "open_count": len(tickets),
                "orders": res.get("orders") or tickets, "fictive_data": True}

    # -- Tickets : préparation (sans écriture) puis confirmation humaine ------
    def prepare_ticket_form(self, equipment_id: str, title: str, description: str,
                            priority: str = "medium",
                            evidence_ids: list[str] | None = None) -> dict:
        eq_id = (equipment_id or "").strip().upper()
        clean_title = (title or "").strip()
        clean_desc = (description or "").strip()
        prio = (priority or "medium").strip().lower()
        ev_ids = [e.strip() for e in (evidence_ids or []) if e.strip()]

        idem = self._idempotency_key(eq_id, clean_title or "draft", clean_desc or "draft")

        # Doublon potentiel : ordre déjà présent en base SQLite (même titre).
        dup_id = None
        orders_res = self.mcp_client.get_open_repair_orders(eq_id)
        if orders_res.get("ok"):
            for o in orders_res.get("orders") or []:
                if clean_title and (o.get("title") or "").strip().lower() == clean_title.lower():
                    dup_id = o.get("order_id")
                    break

        # Véhicule connu : vérifié via le client MCP (accès métier unifié).
        vehicle_ok = bool(self.mcp_client.get_equipment_history(eq_id).get("ok"))
        if not vehicle_ok:
            preview = {"status": "unknown_equipment", "ok": False,
                       "error": f"Véhicule inconnu : {eq_id}"}
        elif len(clean_title) < 3 or len(clean_desc) < 10:
            preview = {"status": "missing_or_invalid_fields", "ok": False,
                       "error": "Titre (≥3 car.) et description (≥10 car.) requis."}
        else:
            preview = {"status": "ready", "ok": True}

        return {
            "preview_response": preview,
            "draft": {
                "equipment_id": eq_id,
                "vehicle_id": eq_id,
                "title": clean_title,
                "description": clean_desc,
                "priority": prio,
                "evidence_ids": ev_ids,
                "idempotency_key": idem,
                "potential_duplicate_order_id": dup_id,
            },
        }

    def confirm_ticket_creation(self, draft: dict) -> dict:
        """Confirmation humaine : create_repair_order via le serveur MCP (jeton HMAC)."""
        vehicle_id = (draft.get("vehicle_id") or draft.get("equipment_id") or "").strip().upper()
        title = (draft.get("title") or "").strip()
        description = (draft.get("description") or "").strip()
        idem = (draft.get("idempotency_key") or "").strip()
        if not idem:
            idem = self._idempotency_key(vehicle_id, title or "draft", description or "draft")
        try:
            res = self.mcp_client.create_repair_order_approved(
                vehicle_id=vehicle_id, title=title, description=description,
                idempotency_key=idem,
            )
        except Exception as exc:
            return {"ok": False, "error": str(exc)}
        if not res.get("ok"):
            return {"ok": False, "error": res.get("error", "Création refusée par le serveur MCP."),
                    "status": res.get("status")}
        order = res.get("order") or res.get("ticket") or {}
        return {"ok": True, "status": "created", "order": order,
                "ticket": {**order, "ticket_id": order.get("order_id"),
                           "equipment_id": order.get("vehicle_id")},
                "deduplicated": bool(res.get("deduplicated"))}

    @staticmethod
    def _idempotency_key(equipment_id: str, title: str, description: str) -> str:
        import hashlib
        digest = hashlib.sha256(f"{equipment_id}|{title}|{description}".encode("utf-8")).hexdigest()
        return f"agent-{digest[:20]}"

    # -- Point d'entrée principal --------------------------------------------
    def ask(self, query: str, equipment_id: str = "") -> dict:
        """Exécute le workflow agentique et retourne un dict compatible UI/tests."""
        state = run_agent(self.agent_runtime, query, user_roles=["admin"], actor="ui-user")
        return self._compat_result(state, query)

    def _compat_result(self, state: dict, query: str) -> dict:
        answer_obj = state.get("answer")
        intent, _reason = classify_intent(query)

        answer_text = ""
        uncertainties: list[str] = []
        citations: list[dict] = []
        citation_checks: list[dict] = []
        clarification = None
        if answer_obj is not None:
            answer_text = answer_obj.answer or ""
            uncertainties = list(answer_obj.uncertainties or [])
            clarification = answer_obj.clarification_question
            citations = [{"id": c.ref, "page": c.page} for c in answer_obj.citations]
            citation_checks = [{"citation": c.ref, "valid": c.valid} for c in answer_obj.citations]
        elif state.get("error"):
            answer_text = state.get("answer") or f"Erreur : {state['error']}"

        status = _STATUS_MAP.get(state.get("status"), state.get("status") or "error")
        if status == "needs_clarification" and clarification and clarification not in answer_text:
            answer_text = f"{answer_text}\n\n{clarification}".strip()

        selected = state.get("selected") or []
        evidence = []
        for c in selected:
            resolved = resolve_asset_path(c.image_path or c.image_relpath, self.settings.storage_dir)
            evidence.append({
                "id": c.evidence_id,
                "page": c.page,
                "type": enum_value(c.type),
                "content": c.content,
                "rerank_score": c.rerank_score,
                "image_path": str(resolved) if resolved else "",
                "figure_id": c.figure_id,
            })

        tool_results = state.get("tool_results") or []
        mcp_payload: dict[str, Any] = {}
        ticket_draft = None
        for res in tool_results:
            if not res.get("ok"):
                continue
            name, data = res.get("tool"), res.get("data")
            if name == "get_open_repair_orders":
                mcp_payload["orders"] = data.get("orders") or data.get("tickets") or []
                mcp_payload["tickets"] = mcp_payload["orders"]
                mcp_payload["open_count"] = data.get("open_count", len(mcp_payload["orders"]))
            elif name == "get_vehicle_history" and isinstance(data, dict):
                mcp_payload["vehicle"] = data.get("vehicle")
                mcp_payload["interventions"] = data.get("interventions") or data.get("history") or []
                mcp_payload["equipment_id"] = data.get("equipment_id") or (data.get("vehicle") or {}).get("vehicle_id")
            elif name == "prepare_repair_order" and isinstance(data, dict):
                status = "awaiting_human_validation"
                ticket_draft = {
                    "ticket_id": data.get("draft_id"),
                    "order_id": None,
                    "equipment_id": data.get("vehicle_id"),
                    "vehicle_id": data.get("vehicle_id"),
                    "title": data.get("title"),
                    "description": data.get("description", ""),
                    "priority": data.get("priority", "medium"),
                    "evidence_ids": data.get("evidence_refs") or [],
                    "idempotency_key": data.get("idempotency_key"),
                    "status": data.get("status"),
                }
                recap = (
                    "### Récapitulatif de l'ordre de réparation préparé "
                    "*(brouillon — validation humaine requise)*\n"
                    f"- **Véhicule :** `{data.get('vehicle_id')}`\n"
                    f"- **Titre :** {data.get('title')}\n"
                    f"- **Priorité :** `{data.get('priority')}`\n"
                    f"- **Description :** {data.get('description', '')}\n"
                    f"- **Brouillon :** `{data.get('draft_id')}`\n\n"
                )
                answer_text = recap + answer_text

        return {
            "intent": intent,
            "status": status,
            "answer": answer_text,
            "citations": citations,
            "citation_checks": citation_checks,
            "uncertainties": uncertainties,
            "evidence": evidence,
            "steps_trace": list(state.get("steps") or []),
            "mcp_payload": mcp_payload,
            "ticket_draft": ticket_draft,
            "tool_results": tool_results,
            "timings_ms": state.get("timings_ms") or {},
            "error": state.get("error"),
            "llm_calls": state.get("llm_calls") or 0,
            "mcp_calls": state.get("mcp_calls") or 0,
            "proposed_action": getattr(answer_obj, "proposed_action", None),
        }

    @property
    def demo_db(self):
        """Compatibilité : exposé pour le listing des équipements (app.py)."""
        return SimpleNamespace(list_equipment=self.list_equipment,
                               list_vehicles=self._demo_db.list_vehicles,
                               get_vehicle=self._demo_db.get_vehicle)

    def close(self) -> None:
        try:
            self.agent_runtime.close()
        except Exception:
            pass
        try:
            self.indexer.store.close()
        except Exception:
            pass
