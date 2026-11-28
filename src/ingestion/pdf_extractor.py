"""Extraction PDF : textes (découpés en chunks), tableaux et images.

Chaque élément conserve sa provenance : document, SHA-256 du fichier,
page, identifiant d'élément et modalité. Les images sont sauvegardées
sur disque (octets d'origine, sans recompression destructive).
"""
from __future__ import annotations

import hashlib
import io
import json
import re
from dataclasses import dataclass, field, asdict
from pathlib import Path

import pymupdf
from PIL import Image

from config.logging_config import get_logger

logger = get_logger(__name__)

CHUNK_CHARS = 1100
CHUNK_OVERLAP = 150


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _split_text(text: str, chunk_chars: int = CHUNK_CHARS, overlap: int = CHUNK_OVERLAP) -> list[str]:
    """Découpe un texte de page en chunks alignés sur les phrases."""
    text = re.sub(r"[ \t]+", " ", text).strip()
    if len(text) <= chunk_chars:
        return [text] if text else []
    sentences = re.split(r"(?<=[.!?])\s+", text)
    chunks: list[str] = []
    current = ""
    for sent in sentences:
        candidate = (current + " " + sent).strip() if current else sent
        if len(candidate) <= chunk_chars:
            current = candidate
        else:
            if current:
                chunks.append(current)
            if len(sent) > chunk_chars:
                # Phrase très longue : découpe dure avec chevauchement
                start = 0
                while start < len(sent):
                    chunks.append(sent[start:start + chunk_chars])
                    start += chunk_chars - overlap
                current = ""
            else:
                current = sent
    if current:
        chunks.append(current)
    return [c for c in chunks if c.strip()]


@dataclass
class ExtractedElement:
    element_id: str
    document_id: str
    document_name: str
    document_sha256: str
    page: int
    modality: str  # text | table | image
    text: str = ""
    figure_id: str = ""
    image_path: str = ""
    width: int = 0
    height: int = 0
    rows: list = field(default_factory=list)

    def to_payload(self) -> dict:
        return {
            "element_id": self.element_id,
            "document_id": self.document_id,
            "document_name": self.document_name,
            "document_sha256": self.document_sha256,
            "page": self.page,
            "modality": self.modality,
            "figure_id": self.figure_id,
            "image_path": self.image_path,
            "width": self.width,
            "height": self.height,
        }


@dataclass
class ExtractionResult:
    document_id: str
    document_name: str
    document_sha256: str
    page_count: int
    elements: list[ExtractedElement] = field(default_factory=list)

    def texts(self) -> list[ExtractedElement]:
        return [e for e in self.elements if e.modality == "text"]

    def tables(self) -> list[ExtractedElement]:
        return [e for e in self.elements if e.modality == "table"]

    def images(self) -> list[ExtractedElement]:
        return [e for e in self.elements if e.modality == "image"]

    def summary(self) -> dict:
        return {
            "document_id": self.document_id,
            "document_name": self.document_name,
            "document_sha256": self.document_sha256[:16],
            "pages": self.page_count,
            "text_chunks": len(self.texts()),
            "tables": len(self.tables()),
            "images": len(self.images()),
        }


def extract_pdf(pdf_path: Path, images_dir: Path, document_id: str = "SAN-MAN-001") -> ExtractionResult:
    """Extrait textes, tableaux et images d'un PDF."""
    pdf_path = Path(pdf_path)
    images_dir = Path(images_dir)
    images_dir.mkdir(parents=True, exist_ok=True)
    data = pdf_path.read_bytes()
    digest = sha256_bytes(data)
    doc = pymupdf.open(stream=data, filetype="pdf")
    elements: list[ExtractedElement] = []

    for page_index, page in enumerate(doc):
        p = page_index + 1
        raw_text = page.get_text("text", sort=True).strip()
        for j, chunk in enumerate(_split_text(raw_text), 1):
            elements.append(ExtractedElement(
                element_id=f"P{p:02d}-TEXT-{j:02d}",
                document_id=document_id,
                document_name=pdf_path.name,
                document_sha256=digest,
                page=p,
                modality="text",
                text=chunk,
            ))
        # Tableaux
        try:
            found = page.find_tables()
            for j, table in enumerate(found.tables, 1):
                rows = table.extract()
                clean = [[str(v or "").strip() for v in (row or [])] for row in rows]
                clean = [r for r in clean if any(r)]
                if not clean:
                    continue
                text = "\n".join(" | ".join(r) for r in clean)
                elements.append(ExtractedElement(
                    element_id=f"P{p:02d}-TAB{j:02d}",
                    document_id=document_id,
                    document_name=pdf_path.name,
                    document_sha256=digest,
                    page=p,
                    modality="table",
                    text=text,
                    rows=clean,
                ))
        except Exception as exc:  # certains PDF n'ont pas de tableaux détectables
            logger.debug("Tableaux page %s : %s", p, exc)
        # Images (octets d'origine)
        seen_xref: set[int] = set()
        img_counter = 0
        for info in page.get_images(full=True):
            xref = info[0]
            if xref in seen_xref:
                continue
            seen_xref.add(xref)
            try:
                item = doc.extract_image(xref)
                im = Image.open(io.BytesIO(item["image"])).convert("RGB")
                if im.width < 120 or im.height < 85:
                    continue
                img_counter += 1
                fname = f"P{p:02d}-IMG{img_counter:02d}.png"
                fpath = images_dir / fname
                im.save(fpath, format="PNG")
                # Détection d'un libellé FIG-xx dans le texte de la page
                m = re.search(r"FIG-\d{2}", raw_text)
                figure_id = m.group(0) if m else ""
                elements.append(ExtractedElement(
                    element_id=f"P{p:02d}-IMG{img_counter:02d}",
                    document_id=document_id,
                    document_name=pdf_path.name,
                    document_sha256=digest,
                    page=p,
                    modality="image",
                    text=f"Schéma/image de la page {p}" + (f" ({figure_id})" if figure_id else ""),
                    figure_id=figure_id,
                    image_path=str(fpath),
                    width=im.width,
                    height=im.height,
                ))
            except Exception as exc:
                logger.debug("Image page %s ignorée : %s", p, exc)
    page_count = len(doc)
    doc.close()
    result = ExtractionResult(document_id, pdf_path.name, digest, page_count, elements)
    logger.info("Extraction %s : %s", pdf_path.name, result.summary())
    # Manifest de traçabilité
    manifest = {
        "document_id": document_id,
        "document_name": pdf_path.name,
        "document_sha256": digest,
        "page_count": page_count,
        "elements": [asdict(e) for e in elements if e.modality != "image"] + [
            {k: v for k, v in asdict(e).items() if k != "rows"} for e in elements if e.modality == "image"
        ],
    }
    (images_dir.parent / f"{pdf_path.stem}_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return result
