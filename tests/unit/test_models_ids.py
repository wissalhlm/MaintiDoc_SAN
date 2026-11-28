from src.common.models import DocumentRecord, ElementRecord, ElementType, stable_uuid


def test_element_ref_and_point_id_stable():
    doc = DocumentRecord(document_id="DOC-test", file_name="a.pdf", sha256="x" * 64, source_path="a.pdf")
    element = ElementRecord(document_id=doc.document_id, element_id="p02-text", page=2,
                            type=ElementType.TEXT, content="bonjour", document_sha256=doc.sha256)
    assert element.evidence_ref == "DOC-test:p2:p02-text"
    assert element.point_id == stable_uuid("point", doc.document_id, element.element_id)
    assert element.point_id == stable_uuid("point", doc.document_id, element.element_id)


def test_document_access_roles_lowercased():
    doc = DocumentRecord(document_id="DOC-x", file_name="x.pdf", sha256="y" * 64,
                         source_path="x.pdf", access_roles=["Admin", "TECHNICIAN"])
    assert doc.access_roles == ["admin", "technician"]
