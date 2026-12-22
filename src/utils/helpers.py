from __future__ import annotations

import json
import re
import unicodedata
from pathlib import Path
from typing import Any

from src.common.exceptions import MaintiDocError


def read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise MaintiDocError(f"Fichier JSON introuvable : {path}") from exc
    except json.JSONDecodeError as exc:
        raise MaintiDocError(f"JSON invalide dans {path} : {exc}") from exc


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, default=str), encoding="utf-8")


def append_jsonl(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")


def safe_filename(name: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", name).strip("._")
    return cleaned or "document"


def normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip()


def normalize_unicode(text: str) -> str:
    text = unicodedata.normalize("NFKD", (text or "").lower())
    return "".join(c for c in text if not unicodedata.combining(c))


STOPWORDS_FR = {
    "le", "la", "les", "un", "une", "des", "du", "de", "d", "et", "ou", "a", "au", "aux",
    "en", "dans", "sur", "pour", "par", "avec", "sans", "ce", "cet", "cette", "ces",
    "que", "qui", "quoi", "quel", "quelle", "quels", "quelles", "est", "sont", "il", "elle",
    "se", "son", "sa", "ses", "leur", "leurs", "nous", "vous", "je", "tu", "on", "ne", "pas",
    "plus", "peut", "faire", "comment", "signifie", "concerne",
}


def tokenize(text: str, drop_stopwords: bool = True) -> list[str]:
    norm = normalize_unicode(text)
    # Conserver les codes techniques avec tirets (ex: p0420, auto-cap-002, inc-117)
    tech_codes = re.findall(r"\b[a-z]{2,6}-\d{2,4}(?:-\d{2})?\b|\bvol-[a-z0-9]+\b", norm)
    words = re.findall(r"[a-z0-9]+", norm)
    if drop_stopwords:
        words = [w for w in words if w not in STOPWORDS_FR and len(w) > 1]
    # Donner un poids fort aux codes techniques exacts
    return words + tech_codes * 2


def truncate_text(text: str, max_chars: int) -> str:
    text = normalize_text(text)
    if len(text) <= max_chars:
        return text
    return text[: max_chars - 1].rstrip() + "…"


def resolve_asset_path(path_value: str | None, storage_dir: Path) -> Path | None:
    if not path_value:
        return None
    path = Path(path_value)
    if path.is_absolute():
        return path if path.exists() else None
    candidate = storage_dir / path_value
    if candidate.exists():
        return candidate
    candidate = Path(path_value)
    return candidate if candidate.exists() else None
