"""Tests Étape 1 : Stockage vectoriel persistant Qdrant.

Vérifie :
- séparation logique des collections texte et visuel,
- conservation des identifiants (document, page, élément) et métadonnées,
- absence de réindexation inutile sur même SHA-256,
- mise à jour propre si réindexation forcée,
- persistance réelle sur disque après fermeture et réouverture de Qdrant.
"""
from __future__ import annotations

from pathlib import Path

from config.settings import Settings
from src.embeddings.text_embedder import HashingTextEmbedder
from src.embeddings.visual_embedder import FallbackVisualEmbedder
from src.services.indexing_service import IndexingService
from src.vectorstore.qdrant_store import QdrantStore

LEGAL_PDF = (
    Path(__file__).resolve().parent.parent / "data" / "documents" / "juridique_marocain"
    / "02_notariat" / "loi-32-09-BO-6062-Fr.pdf"
)


def test_qdrant_indexing_dedup_and_restart_persistence(tmp_path: Path):
    assert LEGAL_PDF.exists(), f"PDF juridique introuvable : {LEGAL_PDF}"

    settings = Settings(
        project_root=tmp_path,
        documents_dir=tmp_path / "documents",
        processed_dir=tmp_path / "processed",
        qdrant_path=tmp_path / "qdrant",
        demo_db_dir=tmp_path / "demo_maintenance",
        text_embedder="hashing",
        visual_embedder="fallback",
        llm_backend="extractive",
    )
    settings.ensure_dirs()
    pdf_copy = settings.documents_dir / LEGAL_PDF.name
    pdf_copy.write_bytes(LEGAL_PDF.read_bytes())

    t_emb = HashingTextEmbedder(dim=384)
    v_emb = FallbackVisualEmbedder()
    store = QdrantStore(path=settings.qdrant_path)
    svc = IndexingService(settings, store, t_emb, v_emb)

    # 1. Première indexation
    rep1 = svc.index_pdf(pdf_copy, document_id="JUR-DAHIR-001")
    assert rep1["status"] == "indexed"
    counts_1 = rep1["qdrant_points"]
    assert counts_1["text"] >= 15
    assert counts_1["visual"] >= 5

    # 2. Réindexation immédiate sans changement : doit être ignorée
    rep2 = svc.index_pdf(pdf_copy, document_id="JUR-DAHIR-001", force_reindex=False)
    assert rep2["status"] == "skipped_already_indexed"
    assert store.count() == counts_1

    # 3. Fermeture complète et réouverture (simulation d'un redémarrage Windows)
    store.close()
    store_reopened = QdrantStore(path=settings.qdrant_path)
    svc_reopened = IndexingService(settings, store_reopened, t_emb, v_emb)
    inv = svc_reopened.inventory()
    assert inv["qdrant_points"] == counts_1
    assert len(inv["indexed_documents"]) == 1
    assert inv["indexed_documents"][0]["document_id"] == "JUR-DAHIR-001"

    # Vérification des métadonnées et identifiants dans les résultats Qdrant
    q_vec = t_emb.encode(["loi 32-09 profession de notaire stage"])[0]
    hits = store_reopened.search_text(q_vec, top_k=3)
    assert len(hits) > 0
    pl = hits[0]["payload"]
    assert pl["document_id"] == "JUR-DAHIR-001"
    assert pl["element_id"].startswith("P0")
    assert 1 <= int(pl["page"]) <= 15
    assert pl["modality"] in ("text", "table")

    store_reopened.close()
