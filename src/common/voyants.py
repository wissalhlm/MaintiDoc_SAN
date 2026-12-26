"""Symbole d'un voyant demandé dans une question (interface web et Telegram)."""
from __future__ import annotations

import re
import unicodedata
from pathlib import Path

ICONS_DIR = Path(__file__).resolve().parents[2] / "data" / "voyants"

_VOYANTS = [  # ordre important : « ABS » avant « frein »
    ("abs", r"\babs\b", "Voyant ABS"),
    ("freinage", r"fr[ea]in", "Voyant du système de freinage"),
    ("huile", r"huile", "Voyant de pression d’huile"),
    ("batterie", r"batterie", "Voyant de batterie"),
    ("temperature", r"temperature|refroidissement|surchauffe", "Voyant de température moteur"),
    ("airbag", r"airbag", "Voyant airbag"),
    ("esp", r"\besp\b|antipatinage", "Voyant ESP"),
    ("pneus", r"pneu", "Voyant de pression des pneus"),
    ("direction", r"direction|volant", "Voyant de direction assistée"),
    ("moteur", r"moteur", "Voyant moteur"),
]


def find_voyant(question: str) -> tuple[Path, str] | None:
    text = unicodedata.normalize("NFKD", question.lower()).encode("ascii", "ignore").decode()
    # Schéma dessiné dans un PDF : la recherche textuelle ne peut pas le renvoyer.
    schema = ICONS_DIR.parent / "schemas" / "abs-arborescence.png"
    if (re.search(r"arborescence|logigramme|organigramme", text)
            and re.search(r"vitesse de( la)? roue|\babs\b", text) and schema.exists()):
        return schema, "Arborescence de recherche des défauts - capteurs de vitesse de roue (HELLA)"

    if not re.search(r"voyant|temoin|symbole", text):
        return None
    for key, pattern, label in _VOYANTS:
        path = ICONS_DIR / f"{key}.png"
        if re.search(pattern, text) and path.exists():
            return path, label
    return None
