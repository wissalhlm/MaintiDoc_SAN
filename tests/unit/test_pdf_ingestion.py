from pathlib import Path

from src.common.models import ElementType
from src.ingestion.corpus_catalog import lookup_corpus_entry
from src.ingestion.pdf_pipeline import clean_extracted_text, ingest_pdf
from src.utils.helpers import resolve_asset_path

AUTO_DIR = Path("data/documents/automobile")
HELLA_LAMBDA_PDF = AUTO_DIR / "Sonde lambda - Contrôle, dépannage et remplacement _ HELLA.pdf"
HDI_SCHEMA_PDF = (
    AUTO_DIR
    / "moteur HDI avec gestion clim 00.40.028-00.17.006 2eme Version (boite a fusibles integree sur le faisceau moteur).pdf"
)
CLIM_NBSP_NAME = "Climatisation de véhicule\u00a0_ fonctionnement, contrôle, réparation _ HELLA.pdf"


def test_clean_hella_boilerplate(tmp_settings):
    raw = (
        "Titre technique\n"
        "Écouter l’article\n"
        "Changer la taille de police\n"
        "La sonde lambda mesure la teneur en oxygène.\n"
        "loading assets ...\n"
        "Vous pourriez également être intéressé par\n"
    )
    cleaned, removed = clean_extracted_text(raw, tmp_settings)
    assert removed >= 4
    assert "Écouter l’article" not in cleaned
    assert "Changer la taille de police" not in cleaned
    assert "loading assets" not in cleaned
    assert "Vous pourriez également être intéressé par" not in cleaned
    assert "sonde lambda" in cleaned.lower()


def test_corpus_lookup_handles_nbsp(tmp_settings):
    entry = lookup_corpus_entry(f"automobile/{CLIM_NBSP_NAME}", tmp_settings.corpus_csv_path)
    assert entry is not None
    assert entry.document_id == "AUTO-CLM-001"
    assert entry.axe == "climatisation"
    # Même si l'espace insécable est remplacé par un espace normal
    entry_norm = lookup_corpus_entry(
        "automobile/Climatisation de véhicule _ fonctionnement, contrôle, réparation _ HELLA.pdf",
        tmp_settings.corpus_csv_path,
    )
    assert entry_norm is not None
    assert entry_norm.document_id == "AUTO-CLM-001"


def test_ingest_hella_pdf_with_corpus_metadata(tmp_settings):
    assert HELLA_LAMBDA_PDF.exists()
    logical_name = f"automobile/{HELLA_LAMBDA_PDF.name}"
    document, elements, stats = ingest_pdf(HELLA_LAMBDA_PDF.read_bytes(), logical_name, tmp_settings)
    assert document.document_id == "AUTO-CAP-002"
    assert document.axe == "capteurs"
    assert document.type_document == "guide_technique"
    assert document.page_count >= 15
    assert "technicien" in document.access_groups
    assert "technician" in document.access_roles
    assert stats["text_elements"] >= 10
    assert stats["boilerplate_removed"] >= 1
    assert all(e.axe == "capteurs" for e in elements)
    assert all(e.type_document == "guide_technique" for e in elements)
    all_text = "\n".join(e.content for e in elements if e.type == ElementType.TEXT)
    assert "Changer la taille de police" not in all_text
    assert "Écouter l’article" not in all_text


def test_ingest_hdi_large_schema_is_tiled(tmp_settings):
    assert HDI_SCHEMA_PDF.exists()
    logical_name = f"automobile/{HDI_SCHEMA_PDF.name}"
    document, elements, stats = ingest_pdf(HDI_SCHEMA_PDF.read_bytes(), logical_name, tmp_settings)
    assert document.document_id == "AUTO-SCH-HDI-001"
    assert document.type_document == "schema"
    assert document.page_count == 1
    assert stats["tile_elements"] >= 2
    tile_elements = [e for e in elements if e.provenance.get("extractor") == "pymupdf.tile_render"]
    assert len(tile_elements) >= 1
    for tile in tile_elements:
        assert tile.type == ElementType.IMAGE
        tile_path = resolve_asset_path(tile.image_path or tile.image_relpath, tmp_settings.storage_dir)
        assert tile_path is not None and tile_path.exists()
        assert tile.width and tile.height
