from __future__ import annotations

import io
import math
import re
from pathlib import Path
from typing import Any

import pymupdf
from PIL import Image

from config.domain import get_ingestion_config, get_tiling_config
from config.settings import Settings, get_settings
from src.common.exceptions import IngestionError
from src.common.models import DocumentRecord, DocumentStatus, ElementRecord, ElementType, utc_now
from src.common.models import sha256_bytes
from src.ingestion.corpus_catalog import CorpusEntry, lookup_corpus_entry
from src.utils.helpers import safe_filename


MIN_IMAGE_WIDTH = 120
MIN_IMAGE_HEIGHT = 85
FIGURE_RE = re.compile(r"FIG-\d+", re.IGNORECASE)
FIGURE_CAPTION_RE = re.compile(r"(FIG-\d+)\s*:", re.IGNORECASE)


def clean_extracted_text(text: str, settings: Settings | None = None) -> tuple[str, int]:
    """Supprime les textes parasites web (ex. articles HELLA) selon config/domain.yaml."""
    if not text:
        return "", 0
    domain_cfg_path = getattr(settings, "domain_config_path", None) if settings is not None else None
    ing_cfg = get_ingestion_config(domain_cfg_path)
    exact_lines = {str(x).strip().lower() for x in (ing_cfg.get("boilerplate_exact_lines") or []) if str(x).strip()}
    regexes = [re.compile(pat) for pat in (ing_cfg.get("boilerplate_regexes") or [])]
    block_patterns = [re.compile(pat) for pat in (ing_cfg.get("boilerplate_block_patterns") or [])]
    inline_patterns = [re.compile(pat) for pat in (ing_cfg.get("boilerplate_inline_patterns") or [])]

    removed = 0
    cleaned = text
    for bpat in block_patterns:
        cleaned, count = bpat.subn("", cleaned)
        removed += count
    for ipat in inline_patterns:
        cleaned, count = ipat.subn("", cleaned)
        removed += count

    kept_lines: list[str] = []
    for raw_line in cleaned.splitlines():
        stripped = raw_line.strip()
        if not stripped:
            kept_lines.append("")
            continue
        if stripped.lower() in exact_lines or any(rx.search(stripped) for rx in regexes):
            removed += 1
            continue
        kept_lines.append(raw_line)

    result = "\n".join(kept_lines)
    result = re.sub(r"\n{3,}", "\n\n", result).strip()
    return result, removed


def _should_tile_page(page: pymupdf.Page, text: str, type_document: str, tiling_cfg: dict[str, Any]) -> bool:
    """Détecte les schémas grand format avec peu de texte (ex. faisceau moteur HDI)."""
    if not tiling_cfg.get("enabled", True):
        return False
    min_side = float(tiling_cfg.get("min_page_side_pt", 1200))
    width_pt = float(page.rect.width)
    height_pt = float(page.rect.height)
    max_side = max(width_pt, height_pt)
    if max_side < min_side:
        return False
    if type_document == "schema":
        return True
    ratio = len(text or "") / max(max_side, 1.0)
    return ratio <= float(tiling_cfg.get("max_text_chars_per_pt_ratio", 5.0))


def _image_location(images_dir: Path, rel_name: str, storage_dir: Path | None) -> tuple[str | None, str | None]:
    """Retourne (image_path absolu, image_relpath) : relatif à storage_dir si possible."""
    dest = images_dir / rel_name
    if storage_dir is not None:
        try:
            rel = dest.resolve().relative_to(Path(storage_dir).resolve())
            return None, str(rel).replace("\\", "/")
        except (ValueError, OSError):
            pass
    return str(dest), None


def _render_tiled_page(
    page: pymupdf.Page,
    page_index: int,
    document_id: str,
    digest: str,
    images_dir: Path,
    storage_dir: Path | None,
    tiling_cfg: dict[str, Any],
    meta_kwargs: dict[str, Any],
) -> list[ElementRecord]:
    """Rend une page de schéma grand format en vue d'ensemble + tuiles haute résolution."""
    dpi = int(tiling_cfg.get("render_dpi", 150))
    tile_max_px = int(tiling_cfg.get("tile_max_px", 1280))
    overlap_px = int(tiling_cfg.get("tile_overlap_px", 96))
    max_tiles = int(tiling_cfg.get("max_tiles_per_page", 12))
    save_overview = bool(tiling_cfg.get("save_overview_image", True))
    overview_max_px = int(tiling_cfg.get("overview_max_px", 1400))

    scale = dpi / 72.0
    # Plafonne la taille rendue pour éviter une explosion mémoire sur CPU.
    max_render_dim = 5600
    est_max = max(page.rect.width, page.rect.height) * scale
    if est_max > max_render_dim:
        scale = max_render_dim / max(page.rect.width, page.rect.height)

    pixmap = page.get_pixmap(matrix=pymupdf.Matrix(scale, scale), alpha=False)
    full_img = Image.frombytes("RGB", (pixmap.width, pixmap.height), pixmap.samples)
    full_w, full_h = full_img.size

    records: list[ElementRecord] = []

    if save_overview:
        overview = full_img.copy()
        overview.thumbnail((overview_max_px, overview_max_px), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        overview.save(buf, format="PNG")
        png_bytes = buf.getvalue()
        element_id = f"p{page_index:02d}-schema-overview"
        rel_name = f"{element_id}.png"
        (images_dir / rel_name).write_bytes(png_bytes)
        img_path, img_relpath = _image_location(images_dir, rel_name, storage_dir)
        records.append(ElementRecord(
            document_id=document_id,
            element_id=element_id,
            page=page_index,
            type=ElementType.IMAGE,
            content=f"Schéma grand format — vue d'ensemble page {page_index} ({full_w}x{full_h} px rendu).",
            image_path=img_path,
            image_relpath=img_relpath,
            image_sha256=sha256_bytes(png_bytes),
            width=overview.width,
            height=overview.height,
            figure_id=f"SCHEMA-P{page_index:02d}-OVERVIEW",
            bbox=[0.0, 0.0, float(page.rect.width), float(page.rect.height)],
            document_sha256=digest,
            provenance={"extractor": "pymupdf.schema_overview", "render_dpi": round(scale * 72)},
            **meta_kwargs,
        ))

    cols = max(1, math.ceil(full_w / max(tile_max_px - overlap_px, 1)))
    rows = max(1, math.ceil(full_h / max(tile_max_px - overlap_px, 1)))
    while cols * rows > max_tiles:
        if cols >= rows and cols > 1:
            cols -= 1
        elif rows > 1:
            rows -= 1
        else:
            break

    tile_w = math.ceil(full_w / cols)
    tile_h = math.ceil(full_h / rows)
    tile_idx = 0
    for r in range(rows):
        for c in range(cols):
            tile_idx += 1
            x0 = max(0, c * tile_w - (overlap_px if c > 0 else 0))
            y0 = max(0, r * tile_h - (overlap_px if r > 0 else 0))
            x1 = min(full_w, (c + 1) * tile_w + (overlap_px if c < cols - 1 else 0))
            y1 = min(full_h, (r + 1) * tile_h + (overlap_px if r < rows - 1 else 0))
            crop = full_img.crop((x0, y0, x1, y1))
            if crop.width > tile_max_px or crop.height > tile_max_px:
                crop.thumbnail((tile_max_px, tile_max_px), Image.Resampling.LANCZOS)
            buf = io.BytesIO()
            crop.save(buf, format="PNG")
            png_bytes = buf.getvalue()
            element_id = f"p{page_index:02d}-tile-{r + 1}x{c + 1}"
            rel_name = f"{element_id}.png"
            (images_dir / rel_name).write_bytes(png_bytes)
            img_path, img_relpath = _image_location(images_dir, rel_name, storage_dir)
            records.append(ElementRecord(
                document_id=document_id,
                element_id=element_id,
                page=page_index,
                type=ElementType.IMAGE,
                content=(
                    f"Schéma grand format — tuile {tile_idx}/{rows * cols} "
                    f"(ligne {r + 1}/{rows}, colonne {c + 1}/{cols}, page {page_index})."
                ),
                image_path=img_path,
                image_relpath=img_relpath,
                image_sha256=sha256_bytes(png_bytes),
                width=crop.width,
                height=crop.height,
                figure_id=f"SCHEMA-P{page_index:02d}-R{r + 1}C{c + 1}",
                bbox=[x0 / scale, y0 / scale, x1 / scale, y1 / scale],
                document_sha256=digest,
                provenance={
                    "extractor": "pymupdf.tile_render",
                    "render_dpi": round(scale * 72),
                    "grid": [rows, cols],
                    "tile_row": r + 1,
                    "tile_col": c + 1,
                    "tile_index": tile_idx,
                },
                **meta_kwargs,
            ))

    return records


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


def ingest_pdf(
    pdf_bytes: bytes,
    file_name: str,
    settings: Settings | None = None,
    corpus_entry: CorpusEntry | None = None,
) -> tuple[DocumentRecord, list[ElementRecord], dict[str, Any]]:
    """Extrait texte, tableaux et images d'un PDF et écrit les assets dans storage/processed."""
    settings = settings or get_settings()
    if not pdf_bytes:
        raise IngestionError("Le PDF fourni est vide.")

    digest = sha256_bytes(pdf_bytes)
    entry = corpus_entry or lookup_corpus_entry(file_name, getattr(settings, "corpus_csv_path", None))
    logical_name = file_name.replace("\\", "/").rsplit("/", 1)[-1].lower()
    document_id = entry.document_id if entry else f"DOC-{sha256_bytes(logical_name.encode('utf-8'))[:12]}"
    axe = entry.axe if entry else "autre"
    type_document = entry.type_document if entry else "guide_technique"
    marque = entry.marque if entry else ""
    langue = entry.langue if entry else "fr"
    version = entry.version if entry else ""
    access_groups = list(entry.groupe_acces) if (entry and entry.groupe_acces) else []
    domain_cfg_path = getattr(settings, "domain_config_path", None)
    if entry and entry.groupe_acces:
        access_roles = entry.access_roles(domain_cfg_path)
    else:
        access_roles = list(settings.default_document_access_roles)

    meta_kwargs: dict[str, Any] = {
        "version": version,
        "axe": axe,
        "type_document": type_document,
        "access_groups": access_groups,
    }
    tiling_cfg = get_tiling_config(domain_cfg_path)

    doc_dir = settings.processed_dir / document_id
    images_dir = doc_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)

    elements: list[ElementRecord] = []
    stats = {
        "pages": 0,
        "text_elements": 0,
        "table_elements": 0,
        "image_elements": 0,
        "ocr_elements": 0,
        "tile_elements": 0,
        "boilerplate_removed": 0,
    }

    try:
        pdf = pymupdf.open(stream=pdf_bytes, filetype="pdf")
    except Exception as exc:
        raise IngestionError(f"PDF illisible : {exc}") from exc

    figure_ids_by_page: dict[int, list[str]] = {}
    page_texts: dict[int, str] = {}

    try:
        stats["pages"] = len(pdf)
        for page_index, page in enumerate(pdf, start=1):
            raw_text = _page_text(page)
            text, removed_lines = clean_extracted_text(raw_text, settings)
            stats["boilerplate_removed"] += removed_lines
            page_texts[page_index] = text
            figure_ids_by_page[page_index] = _figure_ids_for_page(text)

            is_tiled_schema = _should_tile_page(page, text, type_document, tiling_cfg)
            needs_ocr = (not is_tiled_schema) and settings.ocr_enabled and len(text) < settings.ocr_min_text_chars
            if text:
                elements.append(ElementRecord(
                    document_id=document_id,
                    element_id=f"p{page_index:02d}-text",
                    page=page_index,
                    type=ElementType.TEXT,
                    content=text,
                    document_sha256=digest,
                    provenance={"extractor": "pymupdf", "sort": True, "boilerplate_removed": removed_lines},
                    **meta_kwargs,
                ))
                stats["text_elements"] += 1

            if needs_ocr:
                try:
                    ocr_text, confidence = _ocr_page(page, settings)
                except IngestionError:
                    ocr_text, confidence = "", None
                if ocr_text:
                    ocr_text, ocr_removed = clean_extracted_text(ocr_text, settings)
                    stats["boilerplate_removed"] += ocr_removed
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
                        **meta_kwargs,
                    ))
                    stats["ocr_elements"] += 1

            try:
                tables = page.find_tables().tables if not is_tiled_schema else []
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
                    **meta_kwargs,
                ))
                stats["table_elements"] += 1

            if is_tiled_schema:
                tiled_records = _render_tiled_page(
                    page=page,
                    page_index=page_index,
                    document_id=document_id,
                    digest=digest,
                    images_dir=images_dir,
                    storage_dir=settings.storage_dir,
                    tiling_cfg=tiling_cfg,
                    meta_kwargs=meta_kwargs,
                )
                elements.extend(tiled_records)
                stats["image_elements"] += len(tiled_records)
                stats["tile_elements"] += len(tiled_records)
                continue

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
                (images_dir / rel_name).write_bytes(png_bytes)
                img_path, img_relpath = _image_location(images_dir, rel_name, settings.storage_dir)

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
                    image_path=img_path,
                    image_relpath=img_relpath,
                    image_sha256=sha256_bytes(png_bytes),
                    width=width,
                    height=height,
                    figure_id=figure_id,
                    bbox=rects[0] if rects else [],
                    document_sha256=digest,
                    provenance={"extractor": "pymupdf.extract_image", "xref": xref},
                    **meta_kwargs,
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
        access_roles=access_roles,
        access_groups=access_groups,
        axe=axe,
        type_document=type_document,
        marque=marque,
        langue=langue,
        version=version,
        metadata={
            "extractor": "pymupdf",
            "ocr_enabled": settings.ocr_enabled,
            "stats": stats,
            "corpus_matched": entry is not None,
            "titre": entry.titre if entry else safe_filename(file_name),
            "droits": entry.droits if entry else "",
        },
        created_at=utc_now(),
        updated_at=utc_now(),
    )
    return document, elements, stats
