"""Tests Étape 2 : Recherche hybride texte + visuel, fusion RRF, reranking et citations."""
from __future__ import annotations

from pathlib import Path

from config.settings import Settings
from src.embeddings.text_embedder import HashingTextEmbedder
from src.embeddings.visual_embedder import FallbackVisualEmbedder
from src.retrieval.citations import filter_valid_citations, validate_citations
from src.retrieval.hybrid_search import HybridSearcher, build_context, fuse_rrf
from src.retrieval.reranker import LexicalReranker
from src.services.indexing_service import IndexingService
from src.vectorstore.qdrant_store import QdrantStore

LEGAL_PDF = (
    Path(__file__).resolve().parent.parent / "data" / "documents" / "juridique_marocain"
    / "02_notariat" / "loi-32-09-BO-6062-Fr.pdf"
)


def test_rrf_fusion_prioritizes_multimodal_pages():
    text_hits = [
        {"payload": {"page": 4, "element_id": "P04-TAB01"}, "score": 0.8},
        {"payload": {"page": 3, "element_id": "P03-TEXT-01"}, "score": 0.7},
    ]
    visual_hits = [
        {"payload": {"page": 3, "element_id": "P03-IMG01"}, "score": 0.6},
        {"payload": {"page": 2, "element_id": "P02-IMG01"}, "score": 0.5},
    ]
    fused = fuse_rrf(text_hits, visual_hits, k=60)
    # Page 3 est présente dans texte ET visuel -> doit arriver en tête
    assert fused[0]["page"] == 3
    assert set(fused[0]["sources"]) == {"texte", "visuel"}


def test_hybrid_search_reranking_and_citation_validation(tmp_path: Path):
    settings = Settings(
        project_root=tmp_path,
        documents_dir=tmp_path / "documents",
        processed_dir=tmp_path / "processed",
        qdrant_path=tmp_path / "qdrant",
        demo_db_dir=tmp_path / "demo_maintenance",
    )
    settings.ensure_dirs()
    t_emb = HashingTextEmbedder(dim=384)
    v_emb = FallbackVisualEmbedder()
    store = QdrantStore(path=settings.qdrant_path)
    svc = IndexingService(settings, store, t_emb, v_emb)
    svc.index_pdf(LEGAL_PDF, document_id="JUR-LOI-3209")

    elements = svc.load_all_cached_elements()
    searcher = HybridSearcher(store, t_emb, v_emb, top_k_text=8, top_k_visual=6, rrf_k=60)
    res = searcher.search("Quelle est la durée du stage pour devenir notaire selon la loi 32-09 ?")
    assert len(res["text_hits"]) > 0
    assert len(res["visual_hits"]) > 0
    assert len(res["pages"]) > 0

    evidence, imgs = build_context(res["pages"][:3], elements, max_images=1)
    reranked = LexicalReranker().rerank("durée du stage notaire loi 32-09", evidence)
    assert len(reranked) > 0
    # Le premier élément textuel après rerank doit concerner le stage/la profession de notaire
    assert any("stage" in ev["content"].lower() or "notaire" in ev["content"].lower() for ev in reranked[:3])

    # Validation des citations : 1 vraie citation + 1 citation inventée
    real_ev = reranked[0]
    candidate_citations = [
        {"id": real_ev["id"], "page": real_ev["page"]},
        {"id": "P99-FAKE-01", "page": 99},
    ]
    checks = validate_citations(candidate_citations, reranked)
    assert checks[0]["valid"] is True
    assert checks[1]["valid"] is False
    filtered = filter_valid_citations(candidate_citations, reranked)
    assert len(filtered) == 1
    assert filtered[0]["id"] == real_ev["id"]

    store.close()
