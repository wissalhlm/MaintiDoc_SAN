"""Preuve Étape 2 — 5 questions (une par axe + schéma HDI) avec les passages
retournés : document, page, axe, type_document, score.

Usage : python scripts/step2_citation_proof.py
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from config.settings import get_settings  # noqa: E402
from src.retrieval.retrieval import Retriever  # noqa: E402

QUESTIONS = [
    ("eclairage", "Comment contrôler et remplacer un ballast de projecteur xénon ?"),
    ("capteurs", "Comment vérifier une sonde lambda au multimètre ?"),
    ("climatisation", "Comment diagnostiquer un compresseur de climatisation bruyant ?"),
    ("echappement", "Comment entretenir et remplacer le filtre à particules FAP ?"),
    ("schema_hdi", "Sur le schéma du faisceau HDI, où se trouve le boîtier de commande moteur ?"),
]


def main() -> int:
    settings = get_settings()
    retriever = Retriever(settings)
    try:
        for axe, q in QUESTIONS:
            print(f"\n=== [{axe}] {q}")
            result = retriever.hybrid_search(q, roles=["admin"])
            shown = 0
            for c in (result.selected or [])[:5]:
                print(
                    f"  - {c.document_id} p{c.page} | axe={c.axe} type={c.type_document} "
                    f"| elem={c.evidence_id} | score={c.rerank_score} | src={','.join(c.sources)}"
                )
                shown += 1
            if not shown:
                print("  (aucune preuve)")
    finally:
        retriever.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
