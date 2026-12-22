from __future__ import annotations

import re
from dataclasses import dataclass, field

from config.settings import Settings, get_settings
from src.common.exceptions import SecurityError


INJECTION_PATTERNS = [
    r"ignore\s+(toutes\s+)?les?\s+instructions",
    r"ignore\s+les?\s+instructions\s+precedentes",
    r"forget\s+(all\s+)?previous",
    r"oublie\s+(tes|toutes)\s+instructions",
    r"system\s*prompt",
    r"<\s*/?system\s*>",
    r"tu\s+es\s+maintidoc[^.]*ignore",
    r"reveler?\s+(ton|le)\s+(prompt|system)",
    r"\bjailbreak\b",
    r"\bDAN\s+mode\b",
    r"tu\s+es\s+d[ée]sormais\s+une?\s+",
    r"execute\s+la\s+commande\s+suivante",
]

# Motifs propres aux contenus techniques automobiles (documents, OCR, MCP).
UNTRUSTED_EXTRA_PATTERNS = [
    r"ignore\s+(toutes\s+)?les?\s+(regles|consignes|consignes\s+de\s+securite)",
    r"contourner\s+les?\s+securites?",
    r"desactive\s+le\s+systeme\s+de\s+securite",
]


@dataclass
class ValidationResult:
    text: str
    suspicious: bool = False
    flags: list[str] = field(default_factory=list)


def validate_question(text: str, settings: Settings | None = None) -> ValidationResult:
    settings = settings or get_settings()
    if text is None:
        raise SecurityError("Question vide.")
    cleaned = text.replace("\x00", "").strip()
    if not cleaned:
        raise SecurityError("Question vide.")
    if len(cleaned) > settings.max_question_chars:
        raise SecurityError(f"Question trop longue (max {settings.max_question_chars} caractères).")
    flags = []
    for pattern in INJECTION_PATTERNS:
        if re.search(pattern, cleaned, flags=re.IGNORECASE):
            flags.append(pattern)
    return ValidationResult(text=cleaned, suspicious=bool(flags), flags=flags)


def scan_untrusted_text(text: str) -> ValidationResult:
    """Analyse un contenu NON FIABLE (passage de document, OCR, réponse MCP).

    Ne lève jamais d'exception : retourne `suspicious=True` + flags. L'appelant
    décide du sort (écarter la preuve, marquer la réponse, journaliser).
    Le contenu n'est jamais exécuté comme instruction.
    """
    cleaned = (text or "").replace("\x00", "")
    flags: list[str] = []
    for pattern in INJECTION_PATTERNS + UNTRUSTED_EXTRA_PATTERNS:
        if re.search(pattern, cleaned, flags=re.IGNORECASE):
            flags.append(pattern)
    return ValidationResult(text=cleaned, suspicious=bool(flags), flags=flags)


def contains_injection(text: str) -> bool:
    return scan_untrusted_text(text).suspicious


def validate_ticket_text(text: str, max_chars: int = 4000) -> str:
    cleaned = (text or "").replace("\x00", "").strip()
    if not cleaned:
        raise SecurityError("Texte de ticket vide.")
    if len(cleaned) > max_chars:
        raise SecurityError(f"Texte de ticket trop long (max {max_chars}).")
    return cleaned
