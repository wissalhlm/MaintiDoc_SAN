"""Tests Étape 1 : Stockage vectoriel persistant Qdrant (architecture active automobile).

Vérifie :
- séparation logique des collections texte et visuel,
- métadonnées et provenance (document_id, version, page, element_id, axe, type_document, access_groups),
- ré-ingestion incrémentale (ignorée si SHA-256 et métadonnées inchangés),
- persistance réelle sur disque après fermeture et réouverture de Qdrant,
- filtrage par axe et type_document,
- exclusion de _hors_sujet/ par défaut dans scripts/index_documents.py.
"""
from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

from config.domain import get_excluded_dirs
from scripts.index_documents import _discover_pdfs
from src.vectorstore.indexer import DocumentIndexer
from src.vectorstore.qdrant_store import QdrantStore

AUTO_PDF = (
    Path(__file__).resolve().parent.parent
    / "data"
    / "documents"
    / "automobile"
    / "Sonde lambda - Contrôle, dépannage et remplacement _ HELLA.pdf"
)


class _DummyEmbeddings:
    """Embedder déterministe léger pour tester Qdrant sans charger BGE-M3/CLIP."""

    def encode_texts(self, texts):
        out = []
        for t in texts:
            low = (t or "").lower()
            out.append([
                float("lambda" in low or "sonde" in low) + 0.1,
                float("abs" in low or "roue" in low) + 0.1,
                float("climatisation" in low or "compresseur" in low) + 0.1,
                float(len(low) % 7 + 1) / 10.0,
            ])
        return out

    def encode_image_paths(self, paths):
        return [[0.2, 0.5, 0.8] for _ in paths]

    def unload_text_model(self):
        pass

    def unload_image_model(self):
        pass

    def unload_all(self):
        pass


def test_discover_pdfs_excludes_hors_sujet():
    docs_root = Path(__file__).resolve().parent.parent / "data" / "documents"
    excluded = get_excluded_dirs(Path(__file__).resolve().parent.parent / "config" / "domain.yaml")
    assert "_hors_sujet" in excluded
    pdfs = _discover_pdfs(docs_root, excluded, include_excluded=False)
    assert pdfs, "Aucun PDF trouvé dans data/documents/automobile/"
    assert all("_hors_sujet" not in p.parts for p in pdfs)
    pdfs_all = _discover_pdfs(docs_root, excluded, include_excluded=True)
    assert len(pdfs_all) > len(pdfs)


def test_qdrant_indexing_incremental_metadata_and_persistence(tmp_settings, tmp_path: Path):
    assert AUTO_PDF.exists(), f"PDF automobile introuvable : {AUTO_PDF}"
    pdf_bytes = AUTO_PDF.read_bytes()
    logical_name = f"automobile/{AUTO_PDF.name}"

    with patch("src.vectorstore.indexer.EmbeddingService", return_value=_DummyEmbeddings()):
        indexer = DocumentIndexer(tmp_settings)

        # 1. Première indexation avec métadonnées corpus.csv
        res1 = indexer.index_pdf_bytes(pdf_bytes, logical_name)
        assert res1.indexed is True
        assert res1.unchanged is False
        assert res1.document.document_id == "AUTO-CAP-002"
        assert res1.document.axe == "capteurs"
        assert res1.document.type_document == "guide_technique"
        assert res1.upserted["text"] >= 10
        counts_1 = indexer.store.collection_stats()

        # 2. Ré-ingestion immédiate sans changement : doit être ignorée
        res2 = indexer.index_pdf_bytes(pdf_bytes, logical_name)
        assert res2.unchanged is True
        assert res2.upserted == {"text": 0, "image": 0}
        assert indexer.store.collection_stats() == counts_1

        # 3. Fermeture et réouverture de Qdrant (persistance disque)
        indexer.store.close()
        reopened = QdrantStore(tmp_settings)
        assert reopened.collection_stats() == counts_1

        hits = reopened.search(
            tmp_settings.text_collection,
            [1.1, 0.1, 0.1, 0.3],
            limit=5,
            roles=["technician"],
            axes=["capteurs"],
            type_documents=["guide_technique"],
        )
        assert hits
        pl = hits[0]["payload"]
        assert pl["document_id"] == "AUTO-CAP-002"
        assert pl["axe"] == "capteurs"
        assert pl["type_document"] == "guide_technique"
        assert pl["page"] >= 1
        assert pl["evidence_id"]
        assert "technicien" in pl["access_groups"]

        # Filtre axe différent -> aucun résultat
        empty_hits = reopened.search(
            tmp_settings.text_collection,
            [1.1, 0.1, 0.1, 0.3],
            limit=5,
            roles=["technician"],
            axes=["eclairage"],
        )
        assert empty_hits == []

        # 4. Changement de version dans corpus.csv -> ré-ingestion incrémentale déclenchée
        custom_csv = tmp_path / "corpus_v2.csv"
        src_csv = Path(__file__).resolve().parent.parent / "data" / "corpus.csv"
        lines = []
        for line in src_csv.read_text(encoding="utf-8").splitlines():
            if line.startswith("AUTO-CAP-002,"):
                line = line.replace(",fr,,,technicien;chef_atelier", ",fr,2026-v2,,technicien;chef_atelier")
            lines.append(line)
        custom_csv.write_text("\n".join(lines) + "\n", encoding="utf-8")
        reopened.close()

        tmp_settings.corpus_csv_path = custom_csv
        indexer_v2 = DocumentIndexer(tmp_settings)
        res3 = indexer_v2.index_pdf_bytes(pdf_bytes, logical_name)
        assert res3.unchanged is False
        assert res3.document.version == "2026-v2"
        assert res3.deleted_points > 0
        hits_v2 = indexer_v2.store.search(
            tmp_settings.text_collection,
            [1.1, 0.1, 0.1, 0.3],
            limit=3,
            roles=["technician"],
            axes=["capteurs"],
        )
        assert hits_v2 and hits_v2[0]["payload"]["version"] == "2026-v2"
        indexer_v2.store.close()
