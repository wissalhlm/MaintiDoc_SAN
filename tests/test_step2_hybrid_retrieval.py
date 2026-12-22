"""Tests Étape 2 : Recherche hybride texte + visuel, RRF, filtrage axe, pénalité catalogue et citations."""
from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

from src.common.models import ElementType, SearchCandidate
from src.llm.response_generator import normalize_citations
from src.retrieval.retrieval import (
    Reranker,
    Retriever,
    detect_axes,
    is_diagnostic_query,
    rrf_pages,
)
from src.vectorstore.indexer import DocumentIndexer

AUTO_DIR = Path(__file__).resolve().parent.parent / "data" / "documents" / "automobile"
LAMBDA_PDF = AUTO_DIR / "Sonde lambda - Contrôle, dépannage et remplacement _ HELLA.pdf"
XENON_PDF = AUTO_DIR / "Phares au xénon - Fonctionnement et post-équipement _ HELLA.pdf"


class _TinyTextImageEmbeddings:
    def encode_texts(self, texts):
        vecs = []
        for t in texts:
            low = (t or "").lower()
            vecs.append([
                float(any(w in low for w in ("lambda", "sonde", "oxygène", "oxygene"))) + 0.05,
                float(any(w in low for w in ("xénon", "xenon", "ballast", "phare"))) + 0.05,
                float(any(w in low for w in ("compresseur", "climatisation", "clim"))) + 0.05,
                float(any(w in low for w in ("échappement", "echappement", "catalyseur", "fap"))) + 0.05,
            ])
        return vecs

    def encode_image_paths(self, paths):
        return [[0.2, 0.7, 0.1] for _ in paths]

    def encode_visual_query(self, query):
        return [0.2, 0.7, 0.1]

    def unload_text_model(self):
        pass

    def unload_image_model(self):
        pass

    def unload_all(self):
        pass


def test_detect_axes_and_diagnostic_query():
    assert "capteurs" in detect_axes("Comment tester une sonde lambda défectueuse ?")
    assert "eclairage" in detect_axes("Précautions sur un ballast de phare au xénon")
    assert "climatisation" in detect_axes("Symptômes d'un compresseur de climatisation HS")
    assert "echappement" in detect_axes("Rôle du FAP et du post-traitement des gaz d'échappement")
    assert "electricite" in detect_axes("Où est le connecteur calculateur sur le faisceau HDI ?")
    assert is_diagnostic_query("Diagnostic panne sonde lambda")
    assert not is_diagnostic_query("Bonjour")


def test_rrf_pages_prioritizes_multimodal_pages():
    text_cands = [
        SearchCandidate(evidence_id="p04-text", document_id="AUTO-ECL-001", page=4, type=ElementType.TEXT, content="a", text_rank=1),
        SearchCandidate(evidence_id="p03-text", document_id="AUTO-ECL-001", page=3, type=ElementType.TEXT, content="b", text_rank=2),
    ]
    img_cands = [
        SearchCandidate(evidence_id="p03-img-01", document_id="AUTO-ECL-001", page=3, type=ElementType.IMAGE, content="img", image_rank=1),
        SearchCandidate(evidence_id="p02-img-01", document_id="AUTO-ECL-001", page=2, type=ElementType.IMAGE, content="img", image_rank=2),
    ]
    fused = rrf_pages(text_cands, img_cands, k=60)
    assert fused[0]["page"] == 3
    assert set(fused[0]["sources"]) == {"text", "image"}


def test_reranker_penalizes_catalogue_commercial_for_diagnostic(tmp_settings, monkeypatch):
    class FakeCE:
        def predict(self, pairs, show_progress_bar=False):
            # La brochure commerciale reçoit volontairement un score brut légèrement supérieur.
            return [2.2, 2.0]

    reranker = Reranker(tmp_settings)
    monkeypatch.setattr(reranker, "_load", lambda: FakeCE())

    catalogue = SearchCandidate(
        evidence_id="p01-text",
        document_id="AUTO-HS-002",
        page=1,
        type=ElementType.TEXT,
        content="Catalogue commercial capteurs et sondes Bosch.",
        axe="capteurs",
        type_document="catalogue_commercial",
        text_score=0.75,
    )
    guide = SearchCandidate(
        evidence_id="p04-text",
        document_id="AUTO-CAP-002",
        page=4,
        type=ElementType.TEXT,
        content="Contrôle et diagnostic de la sonde lambda à l'oscilloscope.",
        axe="capteurs",
        type_document="guide_technique",
        text_score=0.74,
    )
    ranked = reranker.rerank("Diagnostic panne sonde lambda", [catalogue, guide])
    assert ranked[0].document_id == "AUTO-CAP-002"
    assert ranked[0].rerank_score > ranked[1].rerank_score


def test_active_hybrid_search_axis_filter_and_citations(tmp_settings):
    emb = _TinyTextImageEmbeddings()
    with patch("src.vectorstore.indexer.EmbeddingService", return_value=emb), \
         patch("src.retrieval.retrieval.EmbeddingService", return_value=emb):
        indexer = DocumentIndexer(tmp_settings)
        indexer.index_pdf_bytes(LAMBDA_PDF.read_bytes(), f"automobile/{LAMBDA_PDF.name}")
        indexer.index_pdf_bytes(XENON_PDF.read_bytes(), f"automobile/{XENON_PDF.name}")
        indexer.store.close()

        retriever = Retriever(tmp_settings)
        retriever.reranker._model = None
        tmp_settings.rerank_enabled = False
        res = retriever.hybrid_search("Contrôle et panne de la sonde lambda", roles=["technician"])
        assert "capteurs" in res.detected_axes
        assert res.is_diagnostic is True
        assert res.selected
        assert all(c.document_id == "AUTO-CAP-002" and c.axe == "capteurs" for c in res.selected)

        # Validation stricte des citations (vraie ref + ref inventée)
        first = res.selected[0]
        real_ref = f"{first.document_id}:p{first.page}:{first.evidence_id}"
        valid, invalid = normalize_citations([real_ref, "AUTO-FAKE-999:p99:p99-text"], res.selected)
        assert len(valid) == 1 and valid[0].ref == real_ref
        assert invalid == ["AUTO-FAKE-999:p99:p99-text"]
        retriever.store.close()
