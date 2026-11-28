from __future__ import annotations

from pathlib import Path
from typing import Iterable

from config.settings import Settings, get_settings
from src.common.exceptions import MaintiDocError
from src.common.models import DocumentRecord, ElementRecord, utc_now
from src.utils.helpers import read_json, write_json


REGISTRY_NAME = "document_registry.json"


def registry_path(settings: Settings | None = None) -> Path:
    settings = settings or get_settings()
    return settings.processed_dir / REGISTRY_NAME


def load_registry(settings: Settings | None = None) -> dict[str, dict]:
    path = registry_path(settings)
    if not path.exists():
        return {}
    data = read_json(path)
    return data if isinstance(data, dict) else {}


def save_registry(registry: dict[str, dict], settings: Settings | None = None) -> None:
    write_json(registry_path(settings), registry)


def register_document(document: DocumentRecord, settings: Settings | None = None) -> None:
    registry = load_registry(settings)
    registry[document.document_id] = document.model_dump(mode="json")
    save_registry(registry, settings)


def get_document(document_id: str, settings: Settings | None = None) -> DocumentRecord | None:
    registry = load_registry(settings)
    data = registry.get(document_id)
    return DocumentRecord.model_validate(data) if data else None


def list_documents(settings: Settings | None = None) -> list[DocumentRecord]:
    registry = load_registry(settings)
    return [DocumentRecord.model_validate(v) for v in registry.values()]


def mark_document_status(document_id: str, status: str, settings: Settings | None = None) -> None:
    document = get_document(document_id, settings)
    if document is None:
        raise MaintiDocError(f"Document inconnu : {document_id}")
    document.status = status  # type: ignore[assignment]
    document.updated_at = utc_now()
    register_document(document, settings)


def document_manifest_path(document_id: str, settings: Settings | None = None) -> Path:
    settings = settings or get_settings()
    return settings.processed_dir / document_id / "manifest.json"


def load_manifest(document_id: str, settings: Settings | None = None) -> dict:
    path = document_manifest_path(document_id, settings)
    if not path.exists():
        raise MaintiDocError(f"Manifeste introuvable pour {document_id}")
    return read_json(path)


def save_manifest(document: DocumentRecord, elements: Iterable[ElementRecord], settings: Settings | None = None) -> None:
    settings = settings or get_settings()
    path = document_manifest_path(document.document_id, settings)
    write_json(path, {
        "document": document.model_dump(mode="json"),
        "elements": [e.model_dump(mode="json") for e in elements],
    })


def load_elements(document_id: str, settings: Settings | None = None) -> list[ElementRecord]:
    manifest = load_manifest(document_id, settings)
    return [ElementRecord.model_validate(e) for e in manifest.get("elements", [])]
