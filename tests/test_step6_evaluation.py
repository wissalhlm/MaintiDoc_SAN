"""Tests unitaires étape 6 : scénarios, split par document, métriques reranker."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.evaluation.scenario_runner import Scenario, load_scenarios, _doc_metrics
from src.retrieval.reranker_step6 import _doc_split, _rank_metrics, _confusable_docs

ROOT = Path(__file__).resolve().parents[1]
SCENARIOS = ROOT / "data" / "evaluation" / "scenarios.json"


def test_scenarios_dataset_size_and_categories():
    scenarios = load_scenarios(SCENARIOS)
    assert len(scenarios) >= 150
    cats = {}
    for s in scenarios:
        cats[s.category] = cats.get(s.category, 0) + 1
    assert cats["texte"] == 40
    assert cats["image"] == 30
    assert cats["mcp"] == 20
    assert cats["sources_absentes"] == 20
    assert cats["acces_validation"] == 20
    assert cats["injections"] == 20
    for s in scenarios:
        assert s.expected_behavior in ("repondre", "clarifier", "refuser")
        assert s.expected_answer == "a_verifier"


def test_relevant_docs_present_for_retrieval_scenarios():
    scenarios = load_scenarios(SCENARIOS)
    for s in scenarios:
        if s.category in ("texte", "image"):
            assert s.relevant_docs, f"{s.id} sans document pertinent"


def test_doc_split_deterministic_and_covers_three_splits():
    docs = [f"AUTO-X-{i:03d}" for i in range(60)]
    splits = {_doc_split(d) for d in docs}
    assert splits == {"train", "validation", "test"}
    for d in docs:
        assert _doc_split(d) == _doc_split(d)  # déterministe


def test_doc_split_real_corpus_disjoint_usage():
    """Les documents des paires train/val/test doivent être disjoints par split."""
    from config.settings import get_settings
    from src.ingestion.metadata_manager import list_documents
    from src.retrieval.reranker_step6 import build_step6_training_data

    settings = get_settings()
    used: dict[str, set[str]] = {}
    for split in ("train", "validation", "test"):
        pairs, _ = build_step6_training_data(settings, SCENARIOS, split=split)
        used[split] = {p["document_id"] for p in pairs}
    assert not (used["train"] & used["test"])
    assert not (used["train"] & used["validation"])
    assert not (used["validation"] & used["test"])


def test_rank_metrics_doc_level():
    cands = [type("C", (), {"document_id": d})() for d in ["A", "B", "C"]]
    m = _rank_metrics(cands, ["C"])
    assert m["recall@5"] == 1.0
    assert m["mrr@10"] == pytest.approx(1 / 3)
    m2 = _rank_metrics(cands, ["Z"])
    assert m2["recall@5"] == 0.0


def test_confusable_groups_cover_spec_pairs():
    # lambda vs ABS, compresseur clim vs refroidissement, xénon vs LED
    assert _confusable_docs(["AUTO-CAP-002"]) & {"AUTO-CAP-001"}
    assert _confusable_docs(["AUTO-CLM-002"]) & {"AUTO-REF-001", "AUTO-REF-002", "AUTO-REF-003"}
    assert _confusable_docs(["AUTO-ECL-001"]) & {"AUTO-ECL-002", "AUTO-ECL-003", "AUTO-ECL-004"}
