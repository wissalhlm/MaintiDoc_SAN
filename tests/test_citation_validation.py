"""Tests Étape 2 — Validation sémantique des citations."""
from __future__ import annotations

from pathlib import Path

from config.settings import Settings
from src.common.models import AnswerStatus, Citation, ElementType, GeneratedAnswer, SearchCandidate
from src.retrieval.citation_validation import (
    lexical_overlap,
    support_score,
    validate_citation_support,
)


def _settings(tmp_path, threshold=0.35) -> Settings:
    return Settings(
        project_root=tmp_path, storage_dir=tmp_path / "storage",
        citation_support_threshold=threshold, mlflow_enabled=False,
    )


def _cand(doc="AUTO-CAP-001", page=9, content="", rerank=0.8) -> SearchCandidate:
    return SearchCandidate(
        evidence_id="e1", document_id=doc, page=page, type=ElementType.TEXT,
        content=content, rerank_score=rerank,
    )


def _cit(c: SearchCandidate) -> Citation:
    return Citation(ref=c.ref, document_id=c.document_id, page=c.page, element_id=c.evidence_id)


def test_lexical_overlap():
    assert lexical_overlap("sonde lambda multimètre bornes", "mesurez la sonde lambda au multimètre") > 0.3
    assert lexical_overlap("sonde lambda", "recette de cuisine") == 0.0


def test_support_score_range():
    c = _cand(content="La sonde lambda se mesure au multimètre entre les bornes 1 et 5.", rerank=0.9)
    selected = [c, _cand(doc="AUTO-X", page=1, content="autre", rerank=0.1)]
    s = support_score("comment vérifier une sonde lambda", "mesurez la sonde lambda au multimètre", c, selected)
    assert 0.0 <= s <= 1.0
    assert s > support_score("comment vérifier une sonde lambda", "recette de cuisine", c, selected)


def test_validate_keeps_supported_drops_unsupported(tmp_path):
    settings = _settings(tmp_path, threshold=0.35)
    good = _cand(page=9, content="La sonde lambda se mesure au multimètre entre les bornes 1 et 5.", rerank=0.9)
    bad = _cand(doc="AUTO-ECL-001", page=1, content="Réglage du faisceau des projecteurs LED.", rerank=0.9)
    # rerank identique -> départage par recouvrement lexical
    selected = [good, bad]
    answer = GeneratedAnswer(
        status=AnswerStatus.ANSWERED,
        answer="La sonde lambda se mesure au multimètre entre les bornes 1 et 5.",
        citations=[_cit(good), _cit(bad)],
    )
    report = validate_citation_support(
        "comment vérifier une sonde lambda", answer.answer, answer.citations, selected, settings
    )
    kept_refs = {c.ref for c in report.kept}
    assert good.ref in kept_refs
    # La citation sans rapport lexical doit être plus faible / probablement retirée
    dropped_refs = {d["ref"] for d in report.dropped}
    assert bad.ref not in kept_refs or bad.ref in dropped_refs


def test_validate_drops_when_below_threshold(tmp_path):
    settings = _settings(tmp_path, threshold=0.95)
    c = _cand(content="contenu quelconque", rerank=0.1)
    selected = [c]
    cit = _cit(c)
    report = validate_citation_support("question", "réponse", [cit], selected, settings)
    assert report.kept == []
    assert report.dropped and report.dropped[0]["reason"] == "support_insuffisant"


def test_verify_answer_semantic_filter_integration(tmp_path):
    """verify_answer retire une citation non supportive et le signale."""
    from src.agents.nodes import verify_answer
    from src.common.models import Citation as Cit

    settings = _settings(tmp_path, threshold=0.5)
    runtime = type("R", (), {"settings": settings})()
    good = _cand(page=9, content="La sonde lambda se mesure au multimètre entre les bornes 1 et 5.", rerank=0.95)
    bad = _cand(doc="AUTO-ECL-001", page=1, content="Réglage du faisceau des projecteurs LED.", rerank=0.95)
    # rerank identique -> min-max = 0.5 pour les deux ; départage par lexique
    answer = GeneratedAnswer(
        status=AnswerStatus.ANSWERED,
        answer="La sonde lambda se mesure au multimètre entre les bornes 1 et 5.",
        citations=[_cit(good), _cit(bad)],
    )
    out = verify_answer(
        {"question": "comment vérifier une sonde lambda", "answer": answer,
         "selected": [good, bad], "steps": [], "timings_ms": {}, "tool_results": []},
        runtime,
    )
    final = out["answer"]
    refs = {c.ref for c in final.citations}
    assert good.ref in refs
    assert bad.ref not in refs
    assert any("Validation sémantique" in u for u in final.uncertainties)
