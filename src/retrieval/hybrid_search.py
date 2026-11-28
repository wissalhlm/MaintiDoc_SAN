"""Recherche hybride texte + visuel, fusion RRF et construction du contexte."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from config.logging_config import get_logger

logger = get_logger(__name__)


def fuse_rrf(text_hits: list[dict], visual_hits: list[dict], k: int = 60) -> list[dict]:
    """Fusion Reciprocal Rank au niveau des pages.

    Regroupe texte et figures proches : une page citée par les deux
    modalités remonte dans le classement. Retourne les pages triées.
    """
    totals: dict[int, float] = {}
    contributors: dict[int, set] = {}
    for source, hits in (("texte", text_hits), ("visuel", visual_hits)):
        seen_pages: set[int] = set()
        for rank, h in enumerate(hits, 1):
            page = int(h["payload"].get("page", 0))
            if page in seen_pages:
                continue
            seen_pages.add(page)
            totals[page] = totals.get(page, 0.0) + 1.0 / (k + rank)
            contributors.setdefault(page, set()).add(source)
    return [
        {"page": p, "rrf": s, "sources": sorted(contributors[p])}
        for p, s in sorted(totals.items(), key=lambda x: -x[1])
    ]


def build_context(pages: list[dict], elements: list, max_images: int = 1,
                  max_chars: int = 8500) -> tuple[list[dict], list]:
    """Sélectionne les preuves (chunks, tableaux, images) des pages retenues."""
    page_ids = [p["page"] for p in pages]
    evidence: list[dict] = []
    used = 0
    # Priorité : tableaux puis chunks texte (plus denses en faits)
    ordered = sorted(elements, key=lambda e: (0 if e.modality == "table" else 1, e.element_id))
    for p in page_ids:
        for el in ordered:
            if el.page != p or el.modality == "image" or used >= max_chars:
                continue
            excerpt = el.text[: min(2700, max_chars - used)]
            if not excerpt.strip():
                continue
            evidence.append({
                "id": el.element_id, "page": p, "type": el.modality,
                "content": excerpt, "figure_id": el.figure_id,
            })
            used += len(excerpt)
    chosen_images: list = []
    for p in page_ids:
        for el in elements:
            if el.page == p and el.modality == "image" and len(chosen_images) < max_images:
                chosen_images.append(el)
                evidence.append({
                    "id": el.element_id, "page": p, "type": "image",
                    "content": f"Image originale ({el.width}x{el.height})"
                               + (f" {el.figure_id}" if el.figure_id else ""),
                    "figure_id": el.figure_id,
                    "image_path": el.image_path,
                })
    return evidence, chosen_images


class HybridSearcher:
    def __init__(self, store, text_embedder, visual_embedder,
                 top_k_text: int = 8, top_k_visual: int = 6, rrf_k: int = 60):
        self.store = store
        self.text_embedder = text_embedder
        self.visual_embedder = visual_embedder
        self.top_k_text = top_k_text
        self.top_k_visual = top_k_visual
        self.rrf_k = rrf_k

    def search(self, query: str, visual_query: str | None = None) -> dict:
        """Exécute les deux recherches et fusionne. Retourne hits + pages RRF."""
        tq = self.text_embedder.encode([query])[0]
        text_hits = self.store.search_text(tq, self.top_k_text)
        vq_text = visual_query or query
        try:
            vq = self.visual_embedder.encode_text([vq_text])[0]
            visual_hits = self.store.search_visual(vq, self.top_k_visual)
        except Exception as exc:
            logger.warning("Recherche visuelle échouée : %s", exc)
            visual_hits = []
        pages = fuse_rrf(text_hits, visual_hits, self.rrf_k)
        logger.info("Recherche '%s' : %s hits texte, %s visuels, pages=%s",
                    query[:60], len(text_hits), len(visual_hits), [p["page"] for p in pages[:5]])
        return {"text_hits": text_hits, "visual_hits": visual_hits, "pages": pages}
