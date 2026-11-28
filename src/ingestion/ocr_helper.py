"""OCR léger optionnel pour pages scannées ou images contenant du texte.

Tente pytesseract si installé sur le poste Windows (Tesseract OCR) ; sinon
signale proprement l'absence de moteur OCR sans bloquer l'indexation.
"""
from __future__ import annotations

from pathlib import Path
from PIL import Image

from config.logging_config import get_logger

logger = get_logger(__name__)


def is_ocr_available() -> bool:
    try:
        import pytesseract  # noqa: F401

        pytesseract.get_tesseract_version()
        return True
    except Exception:
        return False


def ocr_image_file(image_path: Path, lang: str = "fra+eng") -> str:
    """Extrait le texte d'une image si Tesseract est disponible, sinon chaîne vide."""
    if not is_ocr_available():
        return ""
    try:
        import pytesseract

        im = Image.open(image_path)
        txt = pytesseract.image_to_string(im, lang=lang, timeout=15)
        return (txt or "").strip()
    except Exception as exc:
        logger.debug("OCR ignoré sur %s : %s", image_path, exc)
        return ""
