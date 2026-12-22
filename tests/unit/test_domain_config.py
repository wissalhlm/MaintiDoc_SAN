"""Tests de migration domaine : configuration automobile, prompts et corpus.

Vérifie que la configuration active ne contient plus de références au
domaine juridique marocain et que les prompts système sont bien ceux
du domaine automobile.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from config.domain import (
    get_allowed_axes,
    get_core_axes,
    get_system_prompt,
    load_domain_config,
)
from src.llm.prompt_templates import SYSTEM_PROMPT
from src.llm.response_generator import ResponseGenerator
from src.retrieval.retrieval import _domain_id_regex, is_diagnostic_query

PROJECT_ROOT = Path(__file__).resolve().parents[2]
LEGAL_TERMS = re.compile(
    r"droit marocain|juridique|juridiction|code p[eé]nal|notariat|tribunal|"
    r"loi n[o°]|SAN-LAB|Alarme AL-|san_|maintidoc_legal",
    re.IGNORECASE,
)


def test_domain_yaml_loads_and_is_automotive():
    cfg = load_domain_config()
    assert cfg, "config/domain.yaml introuvable ou vide"
    name = str(cfg.get("domain", {}).get("name", ""))
    assert "automobile" in name.lower() or "auto" in name.lower()


def test_system_prompt_comes_from_domain_yaml_and_is_automotive():
    prompt = get_system_prompt()
    assert prompt.strip()
    assert "automobile" in prompt.lower() or "véhicule" in prompt.lower()
    assert not LEGAL_TERMS.search(prompt)


def test_system_prompt_wired_into_response_generator(tmp_settings):
    gen = ResponseGenerator(tmp_settings)
    assert "automobile" in gen.system_prompt.lower() or "véhicule" in gen.system_prompt.lower()
    assert not LEGAL_TERMS.search(gen.system_prompt)


def test_fallback_system_prompt_is_automotive():
    assert "automobile" in SYSTEM_PROMPT.lower() or "véhicule" in SYSTEM_PROMPT.lower()
    assert not LEGAL_TERMS.search(SYSTEM_PROMPT)


def test_axes_are_automotive():
    axes = get_allowed_axes()
    assert axes
    assert set(axes) >= {"eclairage", "capteurs", "climatisation", "echappement"}
    core = set(get_core_axes())
    assert core <= set(axes)


def test_domain_id_regex_matches_automotive_identifiers():
    id_re = _domain_id_regex()
    for ident in ["AUTO-CAP-002", "P0420", "DTC P0135", "R-134a", "5DV 07B 400 AA"]:
        assert id_re.search(ident), ident
    assert not id_re.search("AL-04")


def test_diagnostic_keywords_detect_symptoms_plural():
    assert is_diagnostic_query("Quels sont les symptômes d'un compresseur de climatisation HS ?")
    assert is_diagnostic_query("Contrôle de la sonde lambda au multimètre")


def test_corpus_csv_contains_only_automotive_documents():
    import csv

    corpus = PROJECT_ROOT / "data" / "corpus.csv"
    assert corpus.exists()
    with corpus.open(encoding="utf-8-sig", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert rows, "corpus.csv vide"
    for row in rows:
        doc_id = str(row.get("document_id") or row.get("id") or "")
        assert doc_id.startswith("AUTO-"), f"document_id non automobile : {doc_id}"
        path = str(row.get("source") or "")
        assert "jurid" not in path.lower()


def test_evaluation_questions_are_automotive():
    questions_path = PROJECT_ROOT / "data" / "evaluation" / "questions.json"
    data = json.loads(questions_path.read_text(encoding="utf-8"))
    questions = data if isinstance(data, list) else data.get("questions", [])
    assert len(questions) >= 5
    for q in questions:
        text = str(q.get("question") or q.get("q") or "")
        assert not LEGAL_TERMS.search(text), f"question juridique résiduelle : {text[:80]}"
