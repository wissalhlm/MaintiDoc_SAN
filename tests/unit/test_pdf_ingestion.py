from pathlib import Path

from src.common.models import ElementType
from src.ingestion.pdf_pipeline import ingest_pdf

PDF = Path("data/raw/Manuel_Maintenance_SAN_Projet_Integrateur.pdf")


def test_ingest_reference_pdf(tmp_settings):
    document, elements, stats = ingest_pdf(PDF.read_bytes(), PDF.name, tmp_settings)
    assert document.page_count == 9
    assert stats["text_elements"] >= 8
    assert stats["table_elements"] == 9
    assert stats["image_elements"] == 6
    assert any(e.type == ElementType.IMAGE and e.figure_id for e in elements)
    assert all(e.document_id == document.document_id for e in elements)
    image_elements = [e for e in elements if e.type == ElementType.IMAGE]
    for e in image_elements:
        assert e.image_path and Path(e.image_path).exists()
