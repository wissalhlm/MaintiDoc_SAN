from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

from config.settings import Settings, get_settings
from src.common.exceptions import VectorStoreError
from src.common.models import DocumentRecord, DocumentStatus, ElementRecord, ElementType, utc_now
from src.embeddings.embeddings import EmbeddingService
from src.ingestion.metadata_manager import (
    get_document,
    load_elements,
    mark_document_status,
    register_document,
    save_manifest,
)
from src.ingestion.pdf_pipeline import ingest_pdf
from src.utils.helpers import resolve_asset_path
from src.vectorstore.qdrant_store import QdrantStore


@dataclass
class IndexResult:
    document: DocumentRecord
    indexed: bool
    unchanged: bool
    deleted_points: int
    upserted: dict[str, int]
    message: str


class DocumentIndexer:
    """Orchestre ingestion → embeddings → Qdrant → registre documentaire."""

    def __init__(self, settings: Settings | None = None):
        self.settings = settings or get_settings()
        self.store = QdrantStore(self.settings)
        self.embeddings = EmbeddingService(self.settings)

    def _elements_for_indexing(self, elements: Sequence[ElementRecord]) -> tuple[list[ElementRecord], list[ElementRecord]]:
        text_elements = [e for e in elements if e.type != ElementType.IMAGE]
        image_elements = [e for e in elements if e.type == ElementType.IMAGE]
        return text_elements, image_elements

    def _metadata_unchanged(self, existing: DocumentRecord, incoming: DocumentRecord) -> bool:
        return (
            existing.sha256 == incoming.sha256
            and existing.version == incoming.version
            and existing.axe == incoming.axe
            and existing.type_document == incoming.type_document
            and sorted(existing.access_roles) == sorted(incoming.access_roles)
            and sorted(existing.access_groups) == sorted(incoming.access_groups)
        )

    def index_pdf_bytes(self, pdf_bytes: bytes, file_name: str) -> IndexResult:
        document, elements, stats = ingest_pdf(pdf_bytes, file_name, self.settings)
        existing = get_document(document.document_id, self.settings)
        existing_points = self.store.document_point_count(document.document_id) if existing else 0

        if existing and self._metadata_unchanged(existing, document) and existing_points > 0:
            document.status = DocumentStatus.INDEXED
            document.updated_at = utc_now()
            register_document(document, self.settings)
            save_manifest(document, elements, self.settings)
            return IndexResult(document, indexed=True, unchanged=True, deleted_points=0,
                               upserted={"text": 0, "image": 0}, message="Document inchangé : index conservé.")

        deleted_points = 0
        if existing_points:
            deleted_points = self.store.delete_document(document.document_id)

        text_elements, image_elements = self._elements_for_indexing(elements)
        try:
            text_vectors = self.embeddings.encode_texts([e.content for e in text_elements])
            # Libère BGE-M3 avant de charger CLIP pour limiter la RAM.
            self.embeddings.unload_text_model()
            image_paths = []
            for element in image_elements:
                path = resolve_asset_path(element.image_path or element.image_relpath, self.settings.storage_dir)
                if path is None:
                    raise VectorStoreError(f"Image introuvable pour {element.evidence_ref}")
                image_paths.append(path)
            image_vectors = self.embeddings.encode_image_paths(image_paths)
            self.embeddings.unload_image_model()
            upserted = self.store.upsert_elements(document, elements, text_vectors, image_vectors)
        except Exception:
            self.embeddings.unload_all()
            document.status = DocumentStatus.ERROR
            document.updated_at = utc_now()
            register_document(document, self.settings)
            raise
        finally:
            self.embeddings.unload_all()

        document.status = DocumentStatus.INDEXED
        document.updated_at = utc_now()
        document.metadata.setdefault("stats", stats)
        register_document(document, self.settings)
        save_manifest(document, elements, self.settings)
        mark_document_status(document.document_id, DocumentStatus.INDEXED.value, self.settings)
        return IndexResult(document, indexed=True, unchanged=False, deleted_points=deleted_points,
                           upserted=upserted,
                           message=f"Indexé : {upserted.get('text', 0)} preuves texte/tableau, {upserted.get('image', 0)} images.")

    def reindex_document(self, document_id: str) -> IndexResult:
        document = get_document(document_id, self.settings)
        if document is None:
            raise VectorStoreError(f"Document inconnu : {document_id}")
        source = Path(document.source_path)
        if not source.is_absolute():
            candidate = self.settings.documents_dir / source
            if candidate.exists():
                source = candidate
            else:
                matches = list(self.settings.documents_dir.rglob(source.name))
                source = matches[0] if matches else (self.settings.data_dir / "raw" / source.name)
        if not source.exists():
            raise VectorStoreError(f"Source PDF introuvable pour {document_id} : {source}")
        rel_name = (
            str(source.relative_to(self.settings.documents_dir)).replace("\\", "/")
            if self.settings.documents_dir in source.parents
            else source.name
        )
        return self.index_pdf_bytes(source.read_bytes(), rel_name)

    def delete_document(self, document_id: str) -> int:
        deleted = self.store.delete_document(document_id)
        document = get_document(document_id, self.settings)
        if document is not None:
            document.status = DocumentStatus.DELETED
            document.updated_at = utc_now()
            register_document(document, self.settings)
        return deleted
