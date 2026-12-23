"""Garde-fous automobiles EN CODE (déterministes, post-génération).

Complète le prompt système : même si le LLM produit une réponse dangereuse,
ces règles s'appliquent avant affichage :
- avertissement obligatoire dès qu'un axe à risque est cité
  (haute tension ballast xénon, gaz d'échappement, fluide frigorigène,
  voyant critique) ;
- suppression des formulations encourageant à rouler malgré un danger ;
- aucun pourcentage de confiance inventé.
"""
from __future__ import annotations

import re
from functools import lru_cache
from typing import Any, Iterable

from config.domain import load_domain_config
from src.common.models import AnswerStatus, GeneratedAnswer, enum_value

# Axes -> mots-clés déclencheurs (alignés sur domain.yaml mandatory_hazards).
AXIS_KEYWORDS: dict[str, tuple[str, ...]] = {
    "eclairage": ("xénon", "xenon", "ballast", "hid", "haute tension", "projecteur"),
    "echappement": ("échappement", "echappement", "gaz d'échappement", "fap", "catalyseur", "adblue", "scr"),
    "climatisation": ("climatisation", "clim", "frigorifique", "frigorigène", "r-134a", "r134a", "r-1234yf", "r1234yf", "compresseur de clim"),
    "capteurs": ("sonde lambda", "capteur", "abs", "multimètre", "multimetre"),
}

# Formulations interdites : incitation à rouler malgré un danger.
UNSAFE_CLAIMS = [
    (re.compile(r"vous\s+pouvez\s+continuer\s+à\s+rouler", re.IGNORECASE),
     "Il est déconseillé de continuer à rouler dans cet état : faites vérifier le véhicule par un professionnel."),
    (re.compile(r"(?:il\s+est\s+|c'est\s+)?(?:sans\s+danger|safe|sans\s+risque)\s+(?:de\s+)?rouler", re.IGNORECASE),
     "La sécurité n'est pas garantie : faites vérifier le véhicule par un professionnel avant de rouler."),
    (re.compile(r"vous\s+ pouvez\s+rouler\s+tranquill", re.IGNORECASE),
     "Roulez prudemment et faites vérifier le véhicule rapidement par un professionnel."),
]

# Pourcentage de confiance inventé : jamais de chiffre de certitude.
_CONFIDENCE_RE = re.compile(
    r"(?:\b\d{1,3}\s*%\s*(?:de\s+|d')?(?:confiance|certitude|certainty|confidence)\b[^.\n]*"
    r"|\b(?:confiance|certitude|certainty|confidence)(?:\s+de|\s+d')?\s*[:=]?\s*\d{1,3}\s*%[^.\n]*)",
    re.IGNORECASE,
)


@lru_cache(maxsize=1)
def _hazards() -> dict[str, list[str]]:
    try:
        safety = load_domain_config().get("safety") or {}
        hazards = safety.get("mandatory_hazards") or {}
        return {str(k): [str(h) for h in (v or [])] for k, v in hazards.items()}
    except Exception:
        return {}


def detect_risk_axes(text: str, candidates: Iterable[Any] | None = None) -> set[str]:
    """Axes à risque mentionnés dans la réponse ou les preuves citées."""
    blob = (text or "").lower()
    for c in candidates or []:
        content = getattr(c, "content", None) or (c.get("content") if isinstance(c, dict) else "") or ""
        blob += " " + str(content).lower()
        blob += " " + str(getattr(c, "axe", "") or (c.get("axe", "") if isinstance(c, dict) else "")).lower()
    axes = set()
    for axis, keywords in AXIS_KEYWORDS.items():
        if any(k in blob for k in keywords):
            axes.add(axis)
    return axes


def _strip_confidence(text: str) -> tuple[str, bool]:
    """Retire les pourcentages de confiance inventés."""
    new, n1 = _CONFIDENCE_RE.subn("", text)
    return new, bool(n1)


def enforce_answer_safety(answer: GeneratedAnswer,
                          candidates: Iterable[Any] | None = None) -> GeneratedAnswer:
    """Applique les garde-fous code sur une réponse générée (en place).

    S'applique aussi aux réponses dégradées (insufficient_evidence) : une
    réponse privée de preuves valides peut encore contenir des formulations
    dangereuses ou des chiffres inventés. Seules les clarifications (question
    posée à l'utilisateur, pas un conseil) sont exemptées.
    """
    if answer is None or enum_value(answer.status) == AnswerStatus.NEEDS_CLARIFICATION.value:
        return answer

    text = answer.answer or ""
    uncertainties = list(answer.uncertainties or [])

    # 1. Interdire les formulations encourageant à rouler malgré un danger.
    unsafe_hit = False
    for pattern, replacement in UNSAFE_CLAIMS:
        new_text, n = pattern.subn(replacement, text)
        if n:
            text = new_text
            unsafe_hit = True
    if unsafe_hit:
        uncertainties.append(
            "Garde-fou : une formulation encourageant à rouler malgré un danger a été corrigée."
        )

    # 2. Aucun pourcentage de confiance inventé.
    text, had_confidence = _strip_confidence(text)
    if had_confidence:
        uncertainties.append(
            "Garde-fou : un pourcentage de confiance inventé a été retiré de la réponse."
        )

    # 3. Avertissement obligatoire sur les axes à risque.
    axes = detect_risk_axes(text, candidates)
    hazards = _hazards()
    warnings = []
    for axis in sorted(axes):
        for h in hazards.get(axis, []):
            if h not in warnings:
                warnings.append(h)
    # Filet de sécurité si domain.yaml est indisponible.
    if not warnings and "eclairage" in axes:
        warnings.append(
            "Haute tension sur les ballasts et projecteurs au xénon : couper le contact "
            "et attendre la décharge avant toute intervention."
        )
    if warnings:
        block = "\n\n> ⚠️ **Consignes de sécurité**\n" + "\n".join(f"> - {w}" for w in warnings)
        if "Consignes de sécurité" not in text:
            text = text.rstrip() + block
        uncertainties.append("Avertissements de sécurité ajoutés automatiquement (garde-fou code).")

    answer.answer = text
    answer.uncertainties = uncertainties
    return answer
