"""Conteneur d'application MaintiDoc : assemble Qdrant, embedders, LLM, MCP et LangGraph.

Initialisation séquentielle et paresseuse pour préserver la mémoire sur un
poste Windows 16 Go RAM sans GPU NVIDIA.
"""
from __future__ import annotations

import secrets
from pathlib import Path

from config.logging_config import get_logger, setup_logging
from config.settings import PROJECT_ROOT as CODE_ROOT, Settings, get_settings
from src.agents.workflow import build_maintidoc_graph, parse_ticket_draft_from_query
from src.embeddings.text_embedder import build_text_embedder
from src.embeddings.visual_embedder import build_visual_embedder
from src.llm.factory import build_llm
from src.mcp.client import MaintiDocMCPClient
from src.mcp.demo_db import DemoDB
from src.mcp.server import compute_idempotency_key
from src.retrieval.hybrid_search import HybridSearcher
from src.services.indexing_service import IndexingService
from src.vectorstore.qdrant_store import QdrantStore

logger = get_logger(__name__)


class MaintiDocRuntime:
    def __init__(self, settings: Settings | None = None):
        self.settings = settings or get_settings()
        setup_logging(level="INFO", log_file=self.settings.project_root / "logs" / "maintidoc.log")
        self.settings.ensure_dirs()

        # Initialiser la base démo fictive dès le démarrage
        self.demo_db = DemoDB(self.settings.demo_db_dir)

        # Chargement séquentiel des modèles / backends
        self.text_embedder = build_text_embedder(
            preference=self.settings.text_embedder,
            model_name=self.settings.text_model,
            hash_dim=self.settings.hash_dim,
        )
        self.visual_embedder = build_visual_embedder(
            preference=self.settings.visual_embedder,
            model_name=self.settings.visual_model,
        )
        self.store = QdrantStore(
            path=self.settings.qdrant_path,
            url=self.settings.qdrant_url,
            text_collection=self.settings.text_collection,
            visual_collection=self.settings.visual_collection,
        )
        self.store.ensure_collections(self.text_embedder.dim, self.visual_embedder.dim)

        self.indexing = IndexingService(
            settings=self.settings,
            store=self.store,
            text_embedder=self.text_embedder,
            visual_embedder=self.visual_embedder,
        )
        self.searcher = HybridSearcher(
            store=self.store,
            text_embedder=self.text_embedder,
            visual_embedder=self.visual_embedder,
            top_k_text=self.settings.top_k_text,
            top_k_visual=self.settings.top_k_visual,
            rrf_k=self.settings.rrf_k,
        )
        self.llm = build_llm(self.settings)
        self.mcp_client = MaintiDocMCPClient(
            project_root=CODE_ROOT,
            demo_db_dir=self.settings.demo_db_dir,
        )
        self.graph = build_maintidoc_graph(
            indexing_service=self.indexing,
            hybrid_searcher=self.searcher,
            llm=self.llm,
            mcp_client=self.mcp_client,
            settings=self.settings,
        )

    def ask(self, query: str, equipment_id: str = "") -> dict:
        """Exécute le workflow LangGraph de bout en bout."""
        initial = {"query": query}
        if equipment_id:
            initial["equipment_id"] = equipment_id
        return self.graph.invoke(initial, config={"recursion_limit": 12})

    def prepare_ticket_form(
        self,
        equipment_id: str,
        title: str,
        description: str,
        priority: str = "medium",
        evidence_ids: list[str] | None = None,
    ) -> dict:
        """Prépare un récapitulatif de ticket depuis un formulaire (aucune écriture)."""
        eq_id = (equipment_id or "").strip().upper()
        clean_title = (title or "").strip()
        clean_desc = (description or "").strip()
        prio = (priority or "medium").strip().lower()
        ev_ids = [e.strip() for e in (evidence_ids or []) if e.strip()]

        # Appel MCP en lecture seule pour détecter les doublons potentiels
        open_res = self.mcp_client.get_open_tickets(eq_id)
        existing = open_res.get("tickets") or [] if open_res.get("ok") else []
        idem = compute_idempotency_key(eq_id, clean_title or "draft", clean_desc or "draft")
        dup_id = None
        for t in existing:
            if compute_idempotency_key(t["equipment_id"], t["title"], t["description"]) == idem \
               or (clean_title and t["title"].strip().lower() == clean_title.lower()):
                dup_id = t["ticket_id"]
                break

        # Appel MCP create_ticket SANS confirmation pour faire valider les paramètres côté serveur MCP
        preview = self.mcp_client.create_ticket_confirmed(
            equipment_id=eq_id,
            title=clean_title,
            description=clean_desc,
            priority=prio,
            evidence_ids=ev_ids,
            human_confirmed=False,
            confirmation_token="",
            idempotency_key=idem,
        )
        return {
            "preview_response": preview,
            "draft": {
                "equipment_id": eq_id,
                "title": clean_title,
                "description": clean_desc,
                "priority": prio,
                "evidence_ids": ev_ids,
                "idempotency_key": idem,
                "potential_duplicate_ticket_id": dup_id,
            },
        }

    def confirm_ticket_creation(self, draft: dict) -> dict:
        """Exécute la création effective via MCP APRÈS clic humain explicite de confirmation."""
        token = f"HUMAN-OK-{secrets.token_hex(6)}"
        return self.mcp_client.create_ticket_confirmed(
            equipment_id=draft["equipment_id"],
            title=draft["title"],
            description=draft["description"],
            priority=draft["priority"],
            evidence_ids=draft.get("evidence_ids") or [],
            human_confirmed=True,
            confirmation_token=token,
            idempotency_key=draft.get("idempotency_key") or "",
        )

    def close(self) -> None:
        self.store.close()
