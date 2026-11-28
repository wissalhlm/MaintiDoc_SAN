"""Service d'indexation persistante et incrémentale des manuels PDF.

- Vérifie le SHA-256 du fichier pour éviter toute réindexation inutile.
- Permet la mise à jour forcée (suppression propre des anciens points puis upsert).
- Séquentiel pour préserver la RAM (16 Go sans GPU) : extraction -> OCR éventuel
  -> embeddings texte -> embeddings visuels -> persistance Qdrant + manifestes.
"""
from __future__ import annotations

import json
from pathlib import Path

from config.logging_config import get_logger
from src.ingestion.ocr_helper import is_ocr_available, ocr_image_file
from src.ingestion.pdf_extractor import ExtractedElement, ExtractionResult, extract_pdf, sha256_bytes

logger = get_logger(__name__)


class IndexingService:
    def __init__(self, settings, store, text_embedder, visual_embedder):
        self.settings = settings
        self.store = store
        self.text_embedder = text_embedder
        self.visual_embedder = visual_embedder

    def load_all_cached_elements(self) -> list[ExtractedElement]:
        """Reconstruit la liste d'éléments depuis les manifestes persistés (survit au redémarrage)."""
        elements: list[ExtractedElement] = []
        if not self.settings.processed_dir.exists():
            return elements
        for mf in sorted(self.settings.processed_dir.glob("*_manifest.json")):
            try:
                data = json.loads(mf.read_text(encoding="utf-8"))
                for raw in data.get("elements", []):
                    elements.append(ExtractedElement(
                        element_id=raw["element_id"],
                        document_id=raw["document_id"],
                        document_name=raw["document_name"],
                        document_sha256=raw["document_sha256"],
                        page=int(raw["page"]),
                        modality=raw["modality"],
                        text=raw.get("text", ""),
                        figure_id=raw.get("figure_id", ""),
                        image_path=raw.get("image_path", ""),
                        width=int(raw.get("width", 0)),
                        height=int(raw.get("height", 0)),
                        rows=raw.get("rows", []),
                    ))
            except Exception as exc:
                logger.warning("Manifest ignoré (%s) : %s", mf.name, exc)
        return elements

    def inventory(self) -> dict:
        """Inventaire complet persisté (documents, compteurs par modalité, état Qdrant)."""
        elements = self.load_all_cached_elements()
        self.store.ensure_collections(self.text_embedder.dim, self.visual_embedder.dim)
        counts = self.store.count()
        docs = self.store.indexed_documents()
        return {
            "indexed_documents": docs,
            "qdrant_points": counts,
            "text_embedder": self.text_embedder.name,
            "visual_embedder": self.visual_embedder.name,
            "ocr_available": is_ocr_available(),
            "elements": elements,
            "totals": {
                "texts": sum(1 for e in elements if e.modality == "text"),
                "tables": sum(1 for e in elements if e.modality == "table"),
                "images": sum(1 for e in elements if e.modality == "image"),
            },
        }

    def index_pdf(self, pdf_path: Path, document_id: str = "SAN-MAN-001",
                  force_reindex: bool = False) -> dict:
        """Indexe un PDF dans Qdrant. Évite la réindexation si le SHA-256 est déjà présent."""
        pdf_path = Path(pdf_path)
        digest = sha256_bytes(pdf_path.read_bytes())
        self.store.ensure_collections(self.text_embedder.dim, self.visual_embedder.dim)

        if not force_reindex and self.store.is_indexed(digest):
            # S'assurer que le manifest local existe aussi
            manifest_path = self.settings.processed_dir / f"{pdf_path.stem}_manifest.json"
            if manifest_path.exists():
                logger.info("Document déjà indexé (SHA-256=%s) : réindexation ignorée.", digest[:16])
                return {
                    "status": "skipped_already_indexed",
                    "document_id": document_id,
                    "document_name": pdf_path.name,
                    "document_sha256": digest,
                    "qdrant_points": self.store.count(),
                }

        if force_reindex and self.store.is_indexed(digest):
            self.store.delete_by_document(digest)

        # Supprimer d'anciennes versions portant le même document_id mais un SHA différent
        for doc_meta in self.store.indexed_documents():
            if doc_meta.get("document_id") == document_id and doc_meta.get("document_sha256") != digest:
                logger.info("Mise à jour détectée pour %s : suppression ancienne version.", document_id)
                self.store.delete_by_document(doc_meta["document_sha256"])

        images_dir = self.settings.processed_dir / f"{pdf_path.stem}_images"
        extraction: ExtractionResult = extract_pdf(pdf_path, images_dir, document_id=document_id)

        # Enrichissement OCR optionnel sur les images si Tesseract est présent
        ocr_enriched = 0
        if is_ocr_available():
            for img_el in extraction.images():
                ocr_txt = ocr_image_file(Path(img_el.image_path))
                if ocr_txt:
                    img_el.text = f"{img_el.text} | OCR: {ocr_txt[:500]}"
                    ocr_enriched += 1

        # Étape séquentielle 1 : embeddings textuels (textes + tableaux + éventuel texte OCR d'image)
        text_like = extraction.texts() + extraction.tables()
        n_text = 0
        if text_like:
            t_vecs = self.text_embedder.encode([e.text for e in text_like])
            n_text = self.store.upsert_text(text_like, t_vecs, self.text_embedder.name)

        # Étape séquentielle 2 : embeddings visuels (images extraites)
        image_els = extraction.images()
        n_vis = 0
        if image_els:
            raw_imgs = [Path(e.image_path).read_bytes() for e in image_els]
            v_vecs = self.visual_embedder.encode_images(raw_imgs)
            n_vis = self.store.upsert_visual(image_els, v_vecs, self.visual_embedder.name)

        return {
            "status": "indexed",
            "document_id": document_id,
            "document_name": pdf_path.name,
            "document_sha256": digest,
            "summary": extraction.summary(),
            "upserted": {"text": n_text, "visual": n_vis, "ocr_enriched": ocr_enriched},
            "qdrant_points": self.store.count(),
        }
