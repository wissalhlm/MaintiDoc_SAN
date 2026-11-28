from __future__ import annotations

import json
from pathlib import Path

from src.agents.workflow import run_agent
from src.common.models import (
    AnswerStatus,
    DocumentRecord,
    DocumentStatus,
    ElementRecord,
    ElementType,
    GeneratedAnswer,
    SearchCandidate,
)
from src.ingestion.metadata_manager import register_document, save_manifest
from src.retrieval.reranker_adapter import build_reranker_training_pairs
from src.retrieval.retrieval import Reranker, RetrievalResult
from src.utils.helpers import write_json


class CountingRetriever:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def hybrid_search(self, question, visual_query=None, roles=None, top_pages=None):
        self.calls.append(question)
        cands = self.responses.pop(0) if self.responses else []
        return RetrievalResult(
            query=question,
            visual_query=visual_query or question,
            text_candidates=cands,
            image_candidates=[],
            selected=cands,
            images=[],
            page_ranking=[
                {"document_id": c.document_id, "page": c.page, "rrf": 1.0, "sources": ["text"]}
                for c in cands
            ],
        )


class DummyGenerator:
    def __init__(self, answer):
        self.answer = answer
        self.calls = 0

    def generate(self, question, selected, operational_context=None, prefer_vision=False, user_images=None):
        self.calls += 1
        return self.answer


class DummyRuntime:
    def __init__(self, settings, retriever, generator):
        self.settings = settings
        self.retriever = retriever
        self.generator = generator


def test_controlled_rewrite_loop_retries_once_on_empty_retrieval(tmp_settings):
    cand = SearchCandidate(
        evidence_id="p05-table-01",
        document_id="DOC-test",
        page=5,
        type=ElementType.TABLE,
        content="AL-02 voyant orange",
    )
    retriever = CountingRetriever([[], [cand]])
    gen = DummyGenerator(GeneratedAnswer(status=AnswerStatus.INSUFFICIENT_EVIDENCE, answer="ok", citations=[]))
    out = run_agent(DummyRuntime(tmp_settings, retriever, gen), "Voyant orange sur le contrôleur ?")

    assert len(retriever.calls) == 2
    assert "AL-02" in retriever.calls[1]
    assert out["attempts"] == 2
    assert any("réécriture contrôlée" in s for s in out["steps"])
    assert "total_ms" in out["timings_ms"]


def test_fast_mcp_direct_answer_skips_retriever_and_llm(tmp_settings):
    retriever = CountingRetriever([])
    gen = DummyGenerator(GeneratedAnswer(status=AnswerStatus.ANSWERED, answer="unused"))
    out = run_agent(
        DummyRuntime(tmp_settings, retriever, gen),
        "Quels sont les tickets ouverts ?",
        user_roles=["technician"],
    )

    assert out["status"] == "answered"
    assert out["mcp_only"] is True
    assert retriever.calls == []
    assert gen.calls == 0
    assert "TKT-1001" in out["answer"].answer


def test_calibrated_reranker_boosts_domain_identifiers(tmp_settings, monkeypatch):
    write_json(tmp_settings.reranker_calibration_path, {
        "weights": {"w_ce": 0.5, "w_vec": 0.1, "w_lex": 0.4, "w_domain_id": 1.2, "w_table": 0.3},
    })

    class FakeCE:
        def predict(self, pairs, show_progress_bar=False):
            # Donne un score légèrement meilleur au candidat non pertinent pour vérifier l'effet de calibration.
            return [0.9, 0.85]

    reranker = Reranker(tmp_settings)
    monkeypatch.setattr(reranker, "_load", lambda: FakeCE())

    c_wrong = SearchCandidate(
        evidence_id="p01-text",
        document_id="DOC-test",
        page=1,
        type=ElementType.TEXT,
        content="Introduction générale au matériel.",
        text_score=0.7,
    )
    c_right = SearchCandidate(
        evidence_id="p05-table-01",
        document_id="DOC-test",
        page=5,
        type=ElementType.TABLE,
        content="Tableau des alarmes : AL-02 voyant orange disque en pré-alerte.",
        text_score=0.72,
    )
    ranked = reranker.rerank("Que signifie le voyant AL-02 ?", [c_wrong, c_right])
    assert ranked[0].evidence_id == "p05-table-01"


def test_build_reranker_training_pairs(tmp_settings):
    doc = DocumentRecord(
        document_id="DOC-test",
        file_name="manuel.pdf",
        sha256="abc123",
        source_path="manuel.pdf",
        page_count=2,
        status=DocumentStatus.INDEXED,
        access_roles=["admin", "technician"],
    )
    register_document(doc, tmp_settings)
    save_manifest(
        doc,
        [
            ElementRecord(document_id="DOC-test", element_id="p01-text", page=1, type=ElementType.TEXT, content="Page 1 intro SAN."),
            ElementRecord(document_id="DOC-test", element_id="p02-table-01", page=2, type=ElementType.TABLE, content="AL-02 voyant orange disque."),
        ],
        tmp_settings,
    )
    tmp_settings.eval_dataset_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_settings.eval_dataset_path.write_text(
        json.dumps({
            "questions": [
                {
                    "question": "Que signifie AL-02 ?",
                    "relevant_refs": ["DOC-test:p2:p02-table-01"],
                    "relevant_pages": [2],
                    "expected_status": "answered",
                }
            ]
        }),
        encoding="utf-8",
    )
    pairs, stats = build_reranker_training_pairs(tmp_settings)
    assert stats["positives"] == 1
    assert stats["negatives"] == 1
    assert any(p["label"] == 1.0 and "AL-02" in p["text"] for p in pairs)
