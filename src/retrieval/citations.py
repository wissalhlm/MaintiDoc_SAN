"""Validation structurelle des citations avant affichage.

Vérifie que chaque citation (id, page) correspond à une preuve réellement
fournie au modèle. Ne garantit PAS que la citation soutient sémantiquement
l'affirmation : le contrôle humain reste requis (signalé dans l'UI).
"""
from __future__ import annotations


def validate_citations(citations: list, evidence: list[dict]) -> list[dict]:
    """Retourne [{citation, valid}] pour chaque citation du modèle."""
    valid_set = {(e["id"], int(e["page"])) for e in evidence}
    results = []
    for c in citations or []:
        if not isinstance(c, dict):
            results.append({"citation": c, "valid": False, "reason": "format invalide"})
            continue
        key = (c.get("id"), c.get("page"))
        try:
            key = (key[0], int(key[1]))
        except (TypeError, ValueError):
            pass
        ok = key in valid_set
        results.append({
            "citation": c, "valid": ok,
            "reason": "" if ok else "citation absente des preuves fournies",
        })
    return results


def filter_valid_citations(citations: list, evidence: list[dict]) -> list[dict]:
    return [r["citation"] for r in validate_citations(citations, evidence) if r["valid"]]
