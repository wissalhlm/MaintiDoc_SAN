"""Lecture du catalogue data/corpus.csv pour enrichir l'ingestion documentaire."""
from __future__ import annotations

import csv
import re
from dataclasses import dataclass, field
from pathlib import Path

from config.domain import map_groups_to_roles

_WS_RE = re.compile(r"[\s\u00a0]+")


def _norm_key(value: str) -> str:
    clean = value.replace("\\", "/").strip()
    clean = _WS_RE.sub(" ", clean)
    return clean.lower()


@dataclass(frozen=True)
class CorpusEntry:
    document_id: str
    titre: str
    source: str
    axe: str = "autre"
    type_document: str = "guide_technique"
    marque: str = ""
    langue: str = "fr"
    version: str = ""
    droits: str = ""
    groupe_acces: list[str] = field(default_factory=list)

    def access_roles(self, domain_config_path: Path | None = None) -> list[str]:
        if not self.groupe_acces:
            return []
        return map_groups_to_roles(self.groupe_acces, domain_config_path)


def _split_groups(raw: str) -> list[str]:
    if not raw:
        return []
    parts = re.split(r"[;,|]+", raw)
    return [p.strip().lower() for p in parts if p.strip()]


def load_corpus_catalog(csv_path: Path | str | None) -> dict[str, CorpusEntry]:
    """Charge data/corpus.csv en indexant par chemin relatif normalisé et par nom de fichier."""
    if not csv_path:
        return {}
    path = Path(csv_path)
    if not path.exists():
        return {}
    catalog: dict[str, CorpusEntry] = {}
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            doc_id = (row.get("document_id") or "").strip()
            source = (row.get("source") or "").strip()
            if not doc_id or not source:
                continue
            entry = CorpusEntry(
                document_id=doc_id,
                titre=(row.get("titre") or "").strip(),
                source=source.replace("\\", "/"),
                axe=(row.get("axe") or "autre").strip().lower(),
                type_document=(row.get("type_document") or "guide_technique").strip().lower(),
                marque=(row.get("marque") or "").strip(),
                langue=(row.get("langue") or "fr").strip().lower(),
                version=(row.get("version") or "").strip(),
                droits=(row.get("droits") or "").strip(),
                groupe_acces=_split_groups(row.get("groupe_acces") or ""),
            )
            rel_key = _norm_key(entry.source)
            name_key = _norm_key(entry.source.rsplit("/", 1)[-1])
            catalog[rel_key] = entry
            catalog.setdefault(name_key, entry)
    return catalog


def lookup_corpus_entry(
    file_name_or_relpath: str,
    csv_path: Path | str | None = None,
    catalog: dict[str, CorpusEntry] | None = None,
) -> CorpusEntry | None:
    """Retrouve une entrée corpus.csv par chemin relatif ou nom de fichier."""
    cat = catalog if catalog is not None else load_corpus_catalog(csv_path)
    if not cat:
        return None
    full_key = _norm_key(file_name_or_relpath)
    if full_key in cat:
        return cat[full_key]
    name_key = _norm_key(file_name_or_relpath.replace("\\", "/").rsplit("/", 1)[-1])
    return cat.get(name_key)
