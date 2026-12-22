"""Validation sémantique des citations (Étape 2).

Pour chaque citation retenue structurellement (verify_answer), on vérifie que
le passage cité soutient réellement l'affirmation : score combinant le
rerank_score du candidat (cross-encoder + signaux domaine) et le recouvrement
lexical entre la réponse et le passage. Sous le seuil configurable, la
citation est retirée et l'incertitude est signalée.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Sequence

from config.settings import Settings
from src.common.models import Citation
from src.utils.helpers import tokenize

_STOP = {
    "le", "la", "les", "un", "une", "des", "de", "du", "et", "ou", "en", "au",
    "aux", "ce", "cet", "cette", "ces", "son", "sa", "ses", "sur", "dans",
    "pour", "par", "avec", "est", "sont", "être", "avoir", "que", "qui",
    "ne", "pas", "plus", "vous", "votre", "vos", "nous", "il", "elle",
    "the", "and", "for", "with", "is", "are", "of", "to", "in", "on",
}


def _terms(text: str) -> set[str]:
    return {t for t in tokenize(text or "", drop_stopwords=False) if t not in _STOP and len(t) > 2}


def lexical_overlap(answer_text: str, passage: str) -> float:
    """Part des termes de la réponse présents dans le passage (0..1)."""
    ans = _terms(answer_text)
    if not ans:
        return 0.0
    pas = _terms(passage)
    return len(ans & pas) / len(ans)


def _normalized_rerank(candidate: Any, selected: Sequence[Any]) -> float:
    """rerank_score normalisé min-max sur les preuves sélectionnées (0..1)."""
    score = getattr(candidate, "rerank_score", None)
    if score is None:
        return 0.0
    scores = [getattr(c, "rerank_score", None) for c in selected]
    scores = [float(s) for s in scores if s is not None]
    if not scores:
        return 0.5
    lo, hi = min(scores), max(scores)
    if hi - lo < 1e-9:
        return 0.5
    return max(0.0, min(1.0, (float(score) - lo) / (hi - lo)))


def support_score(question: str, answer_text: str, candidate: Any,
                  selected: Sequence[Any]) -> float:
    """Score de soutien 0..1 : rerank normalisé + recouvrement réponse/passage."""
    passage = (getattr(candidate, "content", "") or "")[:2000]
    rerank_part = _normalized_rerank(candidate, selected)
    lex = lexical_overlap(f"{question} {answer_text}", passage)
    return round(0.6 * rerank_part + 0.4 * lex, 4)


@dataclass
class CitationValidationReport:
    kept: list[Citation] = field(default_factory=list)
    dropped: list[dict] = field(default_factory=list)
    threshold: float = 0.0
    checked: int = 0


def validate_citation_support(question: str, answer_text: str,
                              citations: Sequence[Citation],
                              selected: Sequence[Any],
                              settings: Settings) -> CitationValidationReport:
    """Filtre sémantique des citations : ne garde que les passages qui soutiennent."""
    threshold = float(getattr(settings, "citation_support_threshold", 0.35) or 0.35)
    by_ref = {}
    for c in selected or []:
        ref = getattr(c, "ref", None) or (
            f"{getattr(c, 'document_id', '')}:p{getattr(c, 'page', 0)}:{getattr(c, 'evidence_id', '')}"
        )
        by_ref[ref] = c

    report = CitationValidationReport(threshold=threshold)
    for cit in citations or []:
        report.checked += 1
        cand = by_ref.get(cit.ref)
        if cand is None:
            report.dropped.append({"ref": cit.ref, "reason": "passage_absent", "score": None})
            continue
        score = support_score(question or "", answer_text or "", cand, selected)
        if score >= threshold:
            report.kept.append(cit)
        else:
            report.dropped.append({"ref": cit.ref, "reason": "support_insuffisant",
                                   "score": score})
    return report
