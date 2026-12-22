"""Stockage vectoriel Qdrant persistant.

Supporte deux API :
- l'API historique (path/url + upsert_text/upsert_visual/search_text/search_visual)
  utilisée par app.py / services.runtime ;
- l'API active (Settings + upsert_elements/search/delete_document ACL) utilisée
  par src/retrieval, src/vectorstore.indexer et streamlit_app.py.
"""
from __future__ import annotations

import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

import numpy as np
from qdrant_client import QdrantClient
from qdrant_client.http.models import (
    Distance,
    FieldCondition,
    Filter,
    MatchAny,
    MatchValue,
    PointStruct,
    VectorParams,
)

from config.logging_config import get_logger
from src.utils.helpers import resolve_asset_path

logger = get_logger(__name__)


def point_id(element_id: str, document_sha256: str) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"{document_sha256}:{element_id}"))


def _is_settings_like(value: Any) -> bool:
    return hasattr(value, "qdrant_path") and hasattr(value, "text_collection")


# ---------------------------------------------------------------------------
# Registre de clients Qdrant partagés par processus.
#
# Le mode local (QdrantClient(path=...)) verrouille le dossier de stockage :
# une seconde instance sur le même chemin lève RuntimeError. Plusieurs
# composants (runtime UI, évaluations, indexeur, scripts) instancient leur
# propre QdrantStore ; on partage donc un seul client par (url|path) avec un
# compteur de références pour close().
# ---------------------------------------------------------------------------
_CLIENT_REGISTRY: dict[tuple[str, str], list[Any]] = {}
_REGISTRY_LOCK = threading.Lock()


def _acquire_client(key: tuple[str, str], factory: Callable[[], Any]) -> Any:
    with _REGISTRY_LOCK:
        entry = _CLIENT_REGISTRY.get(key)
        if entry is None:
            entry = [factory(), 0]
            _CLIENT_REGISTRY[key] = entry
        entry[1] += 1
        return entry[0]


def _release_client(key: tuple[str, str], client: Any) -> None:
    with _REGISTRY_LOCK:
        entry = _CLIENT_REGISTRY.get(key)
        if entry is None or entry[0] is not client:
            return
        entry[1] -= 1
        if entry[1] <= 0:
            _CLIENT_REGISTRY.pop(key, None)
            try:
                client.close()
            except Exception:
                pass


class QdrantStore:
    def __init__(self, settings: Any = None, path: Path | str | None = None, url: str = "",
                 text_collection: str | None = None, visual_collection: str | None = None,
                 image_collection: str | None = None):
        self.settings = settings if _is_settings_like(settings) else None
        if self.settings is not None:
            self._local_path = Path(getattr(self.settings, "qdrant_path"))
            self._url = str(getattr(self.settings, "qdrant_url", "") or "")
            self.text_collection = str(getattr(self.settings, "text_collection", "maintidoc_text"))
            self.image_collection = str(getattr(self.settings, "image_collection", "") or getattr(self.settings, "visual_collection", "maintidoc_images"))
        else:
            self._local_path = Path(path) if path is not None else Path("data") / "qdrant"
            self._url = url
            self.text_collection = text_collection or "maintidoc_text"
            self.image_collection = image_collection or visual_collection or "maintidoc_visual"
        self.visual_collection = self.image_collection
        self._local_path.mkdir(parents=True, exist_ok=True)
        if self._url:
            self._client_key = ("url", self._url)
            logger.info("Qdrant distant : %s", self._url)
        else:
            self._client_key = ("path", str(self._local_path.resolve()))
            logger.info("Qdrant local persistant : %s", self._local_path)
        self.client = _acquire_client(
            self._client_key,
            lambda: QdrantClient(url=self._url) if self._url else QdrantClient(path=str(self._local_path)),
        )

    # ------------------------------------------------------------------ util
    def _collection_exists(self, name: str) -> bool:
        try:
            return name in {c.name for c in self.client.get_collections().collections}
        except Exception:
            return False

    def _ensure_collection(self, name: str, dim: int) -> None:
        existing = {c.name for c in self.client.get_collections().collections}
        if name not in existing:
            self.client.create_collection(
                collection_name=name,
                vectors_config=VectorParams(size=int(dim), distance=Distance.COSINE),
            )
            logger.info("Collection créée : %s (dim=%s)", name, dim)
            return
        info = self.client.get_collection(name)
        current = info.config.params.vectors.size
        if current != int(dim):
            raise RuntimeError(
                f"Collection '{name}' existante avec dim={current}, embedder actuel dim={dim}. "
                "Réindexation complète requise."
            )

    def ensure_collections(self, text_dim: int, visual_dim: int) -> None:
        self._ensure_collection(self.text_collection, text_dim)
        self._ensure_collection(self.visual_collection, visual_dim)

    def _document_filter(self, document_id: str) -> Filter:
        return Filter(must=[FieldCondition(key="document_id", match=MatchValue(value=document_id))])

    def _document_sha_filter(self, document_sha256: str) -> Filter:
        return Filter(must=[FieldCondition(key="document_sha256", match=MatchValue(value=document_sha256))])

    def _access_filter(
        self,
        roles: Sequence[str] | None,
        axes: Sequence[str] | None = None,
        type_documents: Sequence[str] | None = None,
    ) -> Filter | None:
        must: list[FieldCondition] = []
        # None = administrateur (pas de filtre). Liste vide = refus total (fail-closed).
        if roles is not None:
            if not roles:
                must.append(FieldCondition(key="access_roles", match=MatchValue(value="__maintidoc_no_access__")))
            else:
                must.append(FieldCondition(key="access_roles", match=MatchAny(any=[str(r).lower() for r in roles])))
        if axes:
            must.append(FieldCondition(key="axe", match=MatchAny(any=[str(a).lower() for a in axes])))
        if type_documents:
            must.append(FieldCondition(key="type_document", match=MatchAny(any=[str(t).lower() for t in type_documents])))
        return Filter(must=must) if must else None

    @staticmethod
    def _element_is_image(element: Any) -> bool:
        etype = getattr(element, "type", None)
        etype_value = getattr(etype, "value", etype)
        modality = getattr(element, "modality", "")
        return str(etype_value).lower() == "image" or str(modality).lower() == "image"

    @staticmethod
    def _element_type_value(element: Any) -> str:
        etype = getattr(element, "type", None)
        etype_value = getattr(etype, "value", etype)
        modality = getattr(element, "modality", None)
        if modality:
            return str(modality).lower()
        return str(etype_value).lower() if etype_value else "text"

    def _new_payload(self, document: Any, element: Any) -> dict[str, Any]:
        try:
            payload = element.model_dump(mode="json")
        except Exception:
            payload = dict(getattr(element, "__dict__", {}))
        page = int(getattr(element, "page", 0) or 0)
        element_id = str(getattr(element, "element_id", "") or "")
        document_id = str(getattr(document, "document_id", getattr(element, "document_id", "")) or "")
        payload.update({
            "document_id": document_id,
            "file_name": getattr(document, "file_name", payload.get("file_name", "")),
            "page": page,
            "evidence_id": element_id,
            "type": self._element_type_value(element),
            "content": str(getattr(element, "content", payload.get("content", "")) or "")[:4000],
            "document_sha256": str(getattr(document, "sha256", getattr(element, "document_sha256", "")) or ""),
            "version": str(getattr(document, "version", getattr(element, "version", "")) or ""),
            "axe": str(getattr(document, "axe", getattr(element, "axe", "autre")) or "autre"),
            "type_document": str(getattr(document, "type_document", getattr(element, "type_document", "guide_technique")) or "guide_technique"),
            "marque": str(getattr(document, "marque", payload.get("marque", "")) or ""),
            "langue": str(getattr(document, "langue", payload.get("langue", "fr")) or "fr"),
            "access_groups": list(getattr(document, "access_groups", getattr(element, "access_groups", [])) or []),
            "access_roles": list(getattr(document, "access_roles", []) or []),
            "provenance": getattr(element, "provenance", {}) or {},
            "indexed_at": datetime.now(timezone.utc).isoformat(),
        })
        payload["ref"] = f"{document_id}:p{page}:{element_id}"
        return payload

    # ------------------------------------------------------- API historique
    def upsert_text(self, elements: list, vectors: np.ndarray, embedder_name: str) -> int:
        now = datetime.now(timezone.utc).isoformat()
        dim = int(np.asarray(vectors).shape[-1]) if len(vectors) else 0
        if dim:
            self._ensure_collection(self.text_collection, dim)
        points = []
        for el, vec in zip(elements, vectors):
            payload = el.to_payload()
            payload.update({"modality": el.modality, "text": el.text[:4000], "embedder": embedder_name, "indexed_at": now})
            points.append(PointStruct(id=point_id(el.element_id, el.document_sha256), vector=[float(x) for x in vec], payload=payload))
        if points:
            self.client.upsert(collection_name=self.text_collection, points=points)
        logger.info("Upsert texte : %s points", len(points))
        return len(points)

    def upsert_visual(self, elements: list, vectors: np.ndarray, embedder_name: str) -> int:
        now = datetime.now(timezone.utc).isoformat()
        dim = int(np.asarray(vectors).shape[-1]) if len(vectors) else 0
        if dim:
            self._ensure_collection(self.visual_collection, dim)
        points = []
        for el, vec in zip(elements, vectors):
            payload = el.to_payload()
            payload.update({"modality": "image", "text": el.text, "embedder": embedder_name, "indexed_at": now})
            points.append(PointStruct(id=point_id(el.element_id, el.document_sha256), vector=[float(x) for x in vec], payload=payload))
        if points:
            self.client.upsert(collection_name=self.visual_collection, points=points)
        logger.info("Upsert visuel : %s points", len(points))
        return len(points)

    def search_text(self, query_vector: np.ndarray, top_k: int = 8) -> list[dict]:
        if not self._collection_exists(self.text_collection):
            return []
        res = self.client.query_points(collection_name=self.text_collection, query=[float(x) for x in query_vector], limit=top_k, with_payload=True).points
        return [{"payload": p.payload, "score": float(p.score)} for p in res]

    def search_visual(self, query_vector: np.ndarray, top_k: int = 6) -> list[dict]:
        if not self._collection_exists(self.visual_collection):
            return []
        res = self.client.query_points(collection_name=self.visual_collection, query=[float(x) for x in query_vector], limit=top_k, with_payload=True).points
        return [{"payload": p.payload, "score": float(p.score)} for p in res]

    def count(self) -> dict:
        return {
            "text": int(self.client.count(collection_name=self.text_collection, exact=True).count) if self._collection_exists(self.text_collection) else 0,
            "visual": int(self.client.count(collection_name=self.visual_collection, exact=True).count) if self._collection_exists(self.visual_collection) else 0,
        }

    def indexed_documents(self) -> list[dict]:
        if not self._collection_exists(self.text_collection):
            return []
        docs: dict[str, dict] = {}
        offset = None
        while True:
            points, offset = self.client.scroll(collection_name=self.text_collection, limit=256, offset=offset, with_payload=True)
            for p in points:
                pl = p.payload or {}
                sha = pl.get("document_sha256", "")
                if sha not in docs:
                    docs[sha] = {"document_sha256": sha, "document_name": pl.get("document_name", ""), "document_id": pl.get("document_id", ""), "elements": 0}
                docs[sha]["elements"] += 1
            if offset is None:
                break
        return list(docs.values())

    def is_indexed(self, document_sha256: str) -> bool:
        return any(d["document_sha256"] == document_sha256 for d in self.indexed_documents())

    def delete_by_document(self, document_sha256: str) -> None:
        for coll in (self.text_collection, self.visual_collection):
            if self._collection_exists(coll):
                self.client.delete(collection_name=coll, points_selector=self._document_sha_filter(document_sha256))
        logger.info("Document supprimé de Qdrant : %s", document_sha256[:16])

    # --------------------------------------------------------- API active
    def upsert_elements(self, document: Any, elements: Iterable[Any], text_vectors: Sequence[Sequence[float]],
                        image_vectors: Sequence[Sequence[float]]) -> dict[str, int]:
        text_elements = [e for e in elements if not self._element_is_image(e)]
        image_elements = [e for e in elements if self._element_is_image(e)]
        counts = {"text": 0, "image": 0}
        for collection, elems, vectors, kind in (
            (self.text_collection, text_elements, text_vectors, "text"),
            (self.image_collection, image_elements, image_vectors, "image"),
        ):
            points: list[PointStruct] = []
            for element, vector in zip(elems, vectors):
                vec = [float(x) for x in vector]
                if vec:
                    self._ensure_collection(collection, len(vec))
                pid = getattr(element, "point_id", None) or point_id(str(getattr(element, "element_id", "")), str(getattr(document, "sha256", "")))
                points.append(PointStruct(id=str(pid), vector=vec, payload=self._new_payload(document, element)))
            if points:
                self.client.upsert(collection_name=collection, points=points)
            counts[kind] = len(points)
        logger.info("Upsert éléments : %s", counts)
        return counts

    def search(self, collection: str, vector: Sequence[float], limit: int,
               roles: Sequence[str] | None = None,
               axes: Sequence[str] | None = None,
               type_documents: Sequence[str] | None = None) -> list[dict[str, Any]]:
        # Fail-closed : une liste de rôles explicitement vide ne doit rien retourner.
        if roles is not None and not roles:
            return []
        if not self._collection_exists(collection):
            return []
        query_filter = self._access_filter(roles, axes=axes, type_documents=type_documents)
        res = self.client.query_points(
            collection_name=collection,
            query=[float(x) for x in vector],
            limit=int(limit),
            query_filter=query_filter,
            with_payload=True,
        ).points
        results = []
        for rank, point in enumerate(res, start=1):
            payload = point.payload or {}
            results.append({"id": str(point.id), "score": float(getattr(point, "score", 0.0) or 0.0), "rank": rank, "payload": payload})
        return results

    def _count_with_filter(self, collection: str, query_filter: Filter | None = None) -> int:
        if not self._collection_exists(collection):
            return 0
        try:
            return int(self.client.count(collection_name=collection, count_filter=query_filter, exact=True).count)
        except TypeError:
            return int(self.client.count(collection_name=collection, exact=True).count)

    def document_point_count(self, document_id: str) -> int:
        flt = self._document_filter(document_id)
        return self._count_with_filter(self.text_collection, flt) + self._count_with_filter(self.image_collection, flt)

    def delete_document(self, document_id: str) -> int:
        deleted = self.document_point_count(document_id)
        flt = self._document_filter(document_id)
        for collection in (self.text_collection, self.image_collection):
            if self._collection_exists(collection):
                self.client.delete(collection_name=collection, points_selector=flt)
        logger.info("Document supprimé : %s (%s points)", document_id, deleted)
        return deleted

    def set_access_roles(self, document_id: str, roles: Sequence[str]) -> int:
        allowed = {"admin", "technician", "technicien", "chef_atelier", "reader", "lecteur"}
        clean_roles = sorted({str(r).lower() for r in roles if str(r).lower() in allowed})
        updated = 0
        for collection in (self.text_collection, self.image_collection):
            if not self._collection_exists(collection):
                continue
            offset = None
            while True:
                points, offset = self.client.scroll(
                    collection_name=collection,
                    scroll_filter=self._document_filter(document_id),
                    limit=512,
                    offset=offset,
                    with_payload=False,
                )
                ids = [str(p.id) for p in points]
                if ids:
                    self.client.set_payload(collection_name=collection, payload={"access_roles": clean_roles}, points=ids, wait=True)
                    updated += len(ids)
                if offset is None:
                    break
        return updated

    def collection_stats(self) -> dict[str, int]:
        stats = {}
        for name in (self.text_collection, self.image_collection):
            try:
                stats[name] = int(self.client.count(collection_name=name, exact=True).count)
            except Exception:
                stats[name] = -1
        return stats

    def resolve_image_path(self, payload: dict[str, Any]) -> Path | None:
        storage_dir = getattr(self.settings, "storage_dir", None) if self.settings is not None else None
        return resolve_asset_path(payload.get("image_path") or payload.get("image_relpath"), storage_dir)

    def close(self) -> None:
        # Libère la référence partagée ; le client sous-jacent n'est fermé
        # que lorsque le dernier QdrantStore utilisateur se ferme.
        _release_client(self._client_key, self.client)
