from src.common.models import DocumentRecord, DocumentStatus, ElementRecord, ElementType
from src.vectorstore.qdrant_store import QdrantStore


def _document():
    return DocumentRecord(document_id="DOC-qtest", file_name="q.pdf", sha256="q" * 64,
                          source_path="q.pdf", page_count=1, status=DocumentStatus.INDEXED,
                          access_roles=["admin", "technician", "reader"],
                          axe="capteurs", type_document="guide_technique", version="1.0")


def _element(eid, page=1, etype=ElementType.TEXT, content="contenu"):
    return ElementRecord(document_id="DOC-qtest", element_id=eid, page=page, type=etype,
                         content=content, document_sha256="q" * 64)


def test_qdrant_upsert_search_delete(tmp_settings):
    store = QdrantStore(tmp_settings)
    doc = _document()
    text_el = _element("p01-text", content="voyant orange SAN")
    image_el = _element("p01-image-01", etype=ElementType.IMAGE, content="image")
    image_el.image_path = "processed/DOC-qtest/images/p01-image-01.png"
    image_el.image_relpath = "processed/DOC-qtest/images/p01-image-01.png"
    counts = store.upsert_elements(doc, [text_el, image_el], [[1.0, 0.0, 0.0, 0.0]], [[0.0, 1.0, 0.0]])
    assert counts == {"text": 1, "image": 1}
    assert store.document_point_count("DOC-qtest") == 2

    hits = store.search(tmp_settings.text_collection, [1.0, 0.0, 0.0, 0.0], limit=3, roles=["technician"])
    assert hits and hits[0]["payload"]["evidence_id"] == "p01-text"
    assert hits[0]["payload"]["axe"] == "capteurs"
    assert hits[0]["payload"]["type_document"] == "guide_technique"
    assert hits[0]["payload"]["version"] == "1.0"
    assert store.search(tmp_settings.text_collection, [1.0, 0.0, 0.0, 0.0], limit=3, roles=["technician"], axes=["capteurs"])
    assert store.search(tmp_settings.text_collection, [1.0, 0.0, 0.0, 0.0], limit=3, roles=["technician"], axes=["eclairage"]) == []
    img_hits = store.search(tmp_settings.image_collection, [0.0, 1.0, 0.0], limit=3, roles=["reader"])
    assert img_hits and img_hits[0]["payload"]["type"] == "image"

    # Fail-closed : une liste de rôles vide ne doit rien retourner.
    assert store.search(tmp_settings.text_collection, [1.0, 0.0, 0.0, 0.0], limit=3, roles=[]) == []
    admin_hits = store.search(tmp_settings.text_collection, [1.0, 0.0, 0.0, 0.0], limit=3, roles=None)
    assert admin_hits and admin_hits[0]["payload"]["evidence_id"] == "p01-text"

    store.set_access_roles("DOC-qtest", ["admin"])
    assert store.search(tmp_settings.text_collection, [1.0, 0.0, 0.0, 0.0], limit=3, roles=["technician"]) == []
    assert store.search(tmp_settings.text_collection, [1.0, 0.0, 0.0, 0.0], limit=3, roles=["admin"])

    deleted = store.delete_document("DOC-qtest")
    assert deleted == 2
    assert store.document_point_count("DOC-qtest") == 0
