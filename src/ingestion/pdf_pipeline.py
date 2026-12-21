from __future__ import annotations

import io
import re
from pathlib import Path
from typing import Any

import pymupdf
from PIL import Image

from config.settings import Settings, get_settings
from src.common.exceptions import IngestionError
from src.common.models import DocumentRecord, DocumentStatus, ElementRecord, ElementType, utc_now
from src.common.models import sha256_bytes
from src.utils.helpers import safe_filename


MIN_IMAGE_WIDTH = 120
MIN_IMAGE_HEIGHT = 85
FIGURE_RE = re.compile(r"FIG-\d+", re.IGNORECASE)
FIGURE_CAPTION_RE = re.compile(r"(FIG-\d+)\s*:", re.IGNORECASE)


def _page_text(page: pymupdf.Page) -> str:
    return (page.get_text("text", sort=True) or "").strip()


def _figure_ids_for_page(text: str) -> list[str]:
    captions = list(dict.fromkeys(m.group(1).upper() for m in FIGURE_CAPTION_RE.finditer(text)))
    if captions:
        return captions
    return list(dict.fromkeys(m.group(0).upper() for m in FIGURE_RE.finditer(text)))


def _normalize_table_rows(rows: list[list[Any]]) -> list[list[str]]:
    if not rows:
        return []
    width = max(len(row or []) for row in rows)
    normalized: list[list[str]] = []
    for row in rows:
        cells = [("" if cell is None else str(cell)).strip() for cell in (row or [])]
        cells += [""] * (width - len(cells))
        normalized.append(cells[:width])
    return normalized


def _table_text(rows: list[list[str]]) -> str:
    if not rows:
        return ""
    return "\n".join(" | ".join(row) for row in rows)


def _ocr_page(page: pymupdf.Page, settings: Settings) -> tuple[str, float | None]:
    """OCR d'une page via RapidOCR, uniquement si le texte extractible est insuffisant."""
    try:
        import numpy as np
        from rapidocr_onnxruntime import RapidOCR
    except Exception as exc:  # pragma: no cover - dépendance optionnelle
        raise IngestionError(f"OCR requis mais RapidOCR indisponible : {exc}") from exc

    pixmap = page.get_pixmap(matrix=pymupdf.Matrix(settings.ocr_scale, settings.ocr_scale), alpha=False)
    image = Image.frombytes("RGB", (pixmap.width, pixmap.height), pixmap.samples)
    # RapidOCR/OpenCV attend généralement du BGR.
    array = np.array(image)[:, :, ::-1]
    engine = RapidOCR()
    result, _ = engine(array)
    if not result:
        return "", None
    texts = [str(item[1]) for item in result if len(item) > 1]
    scores = [float(item[2]) for item in result if len(item) > 2]
    confidence = sum(scores) / len(scores) if scores else None
    return "\n".join(texts).strip(), confidence


def ingest_pdf(pdf_bytes: bytes, file_name: str, settings: Settings | None = None) -> tuple[DocumentRecord, list[ElementRecord], dict[str, Any]]:
    """Extrait texte, tableaux et images d'un PDF et écrit les assets dans storage/processed."""
    settings = settings or get_settings()
    if not pdf_bytes:
        raise IngestionError("Le PDF fourni est vide.")

    digest = sha256_bytes(pdf_bytes)
    logical_name = file_name.replace("\\", "/").rsplit("/", 1)[-1].lower()
    document_id = f"DOC-{sha256_bytes(logical_name.encode('utf-8'))[:12]}"
    doc_dir = settings.processed_dir / document_id
    images_dir = doc_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)

    elements: list[ElementRecord] = []
    stats = {"pages": 0, "text_elements": 0, "table_elements": 0, "image_elements": 0, "ocr_elements": 0}

    try:
        pdf = pymupdf.open(stream=pdf_bytes, filetype="pdf")
    except Exception as exc:
        raise IngestionError(f"PDF illisible : {exc}") from exc

    figure_ids_by_page: dict[int, list[str]] = {}
    page_texts: dict[int, str] = {}

    try:
        stats["pages"] = len(pdf)
        for page_index, page in enumerate(pdf, start=1):
            text = _page_text(page)
            page_texts[page_index] = text
            figure_ids_by_page[page_index] = _figure_ids_for_page(text)

            needs_ocr = settings.ocr_enabled and len(text) < settings.ocr_min_text_chars
            if text:
                elements.append(ElementRecord(
                    document_id=document_id,
                    element_id=f"p{page_index:02d}-text",
                    page=page_index,
                    type=ElementType.TEXT,
                    content=text,
                    document_sha256=digest,
                    provenance={"extractor": "pymupdf", "sort": True},
                ))
                stats["text_elements"] += 1

            if needs_ocr:
                try:
                    ocr_text, confidence = _ocr_page(page, settings)
                except IngestionError:
                    ocr_text, confidence = "", None
                if ocr_text:
                    elements.append(ElementRecord(
                        document_id=document_id,
                        element_id=f"p{page_index:02d}-ocr",
                        page=page_index,
                        type=ElementType.OCR,
                        content=ocr_text,
                        document_sha256=digest,
                        ocr_engine="rapidocr-onnxruntime",
                        ocr_confidence=confidence,
                        provenance={"reason": "low_embedded_text"},
                    ))
                    stats["ocr_elements"] += 1

            try:
                tables = page.find_tables().tables
            except Exception:
                tables = []
            for table_index, table in enumerate(tables, start=1):
                try:
                    rows = _normalize_table_rows(table.extract() or [])
                except Exception:
                    rows = []
                if not rows:
                    continue
                elements.append(ElementRecord(
                    document_id=document_id,
                    element_id=f"p{page_index:02d}-table-{table_index:02d}",
                    page=page_index,
                    type=ElementType.TABLE,
                    content=_table_text(rows),
                    rows=rows,
                    bbox=[float(v) for v in table.bbox],
                    document_sha256=digest,
                    provenance={"extractor": "pymupdf.find_tables"},
                ))
                stats["table_elements"] += 1

            seen_xrefs: set[int] = set()
            image_index = 0
            for info in page.get_images(full=True):
                xref = int(info[0])
                if xref in seen_xrefs:
                    continue
                seen_xrefs.add(xref)
                try:
                    payload = pdf.extract_image(xref)
                    raw = payload.get("image")
                    if not raw:
                        continue
                    with Image.open(io.BytesIO(raw)) as probe:
                        probe = probe.convert("RGB")
                        if probe.width < MIN_IMAGE_WIDTH or probe.height < MIN_IMAGE_HEIGHT:
                            continue
                        buffer = io.BytesIO()
                        probe.save(buffer, format="PNG")
                        png_bytes = buffer.getvalue()
                        width, height = probe.size
                except Exception:
                    continue

                image_index += 1
                element_id = f"p{page_index:02d}-image-{image_index:02d}"
                rel_name = f"{element_id}.png"
                rel_path = f"processed/{document_id}/images/{rel_name}"
                (images_dir / rel_name).write_bytes(png_bytes)

                figure_ids = figure_ids_by_page.get(page_index, [])
                figure_id = figure_ids[image_index - 1] if len(figure_ids) == image_index else (figure_ids[0] if len(figure_ids) == 1 else None)
                try:
                    rects = [list(map(float, r)) for r in page.get_image_rects(xref)]
                except Exception:
                    rects = []

                elements.append(ElementRecord(
                    document_id=document_id,
                    element_id=element_id,
                    page=page_index,
                    type=ElementType.IMAGE,
                    content=f"Image extraite de la page {page_index} ({width}x{height}).",
                    image_path=str(images_dir / rel_name),
                    image_relpath=rel_path,
                    image_sha256=sha256_bytes(png_bytes),
                    width=width,
                    height=height,
                    figure_id=figure_id,
                    bbox=rects[0] if rects else [],
                    document_sha256=digest,
                    provenance={"extractor": "pymupdf.extract_image", "xref": xref},
                ))
                stats["image_elements"] += 1
    finally:
        pdf.close()

    document = DocumentRecord(
        document_id=document_id,
        file_name=safe_filename(file_name),
        sha256=digest,
        source_path=str(file_name),
        page_count=stats["pages"],
        status=DocumentStatus.PENDING,
        access_roles=list(settings.default_document_access_roles),
        metadata={
            "extractor": "pymupdf",
            "ocr_enabled": settings.ocr_enabled,
            "stats": stats,
        },
        created_at=utc_now(),
        updated_at=utc_now(),
    )
    return document, elements, stats
