from src.common.models import ElementType, SearchCandidate
from src.llm.response_generator import normalize_citations


def _cand(doc="DOC-abc", page=5, eid="p05-table-01", fig=None):
    return SearchCandidate(evidence_id=eid, document_id=doc, page=page, type=ElementType.TABLE,
                           content="table", figure_id=fig)


def test_normalize_citations_accepts_source_prefix_and_element_id():
    cand = _cand()
    citations, invalid = normalize_citations(
        ["[SOURCE DOC-abc:p5:p05-table-01]", "p05-table-01", "DOC-abc:p5:inconnu"], [cand])
    assert len(citations) == 1
    assert citations[0].ref == "DOC-abc:p5:p05-table-01"
    assert invalid == ["DOC-abc:p5:inconnu"]


def test_normalize_citations_maps_figure_id():
    cand = SearchCandidate(evidence_id="p05-image-01", document_id="DOC-abc", page=5,
                           type=ElementType.IMAGE, content="img", figure_id="FIG-04")
    citations, invalid = normalize_citations(["FIG-04"], [cand])
    assert len(citations) == 1
    assert citations[0].ref == "DOC-abc:p5:p05-image-01"
    assert invalid == []


def test_normalize_citations_accepts_multi_hyphen_auto_document_ids():
    cand = SearchCandidate(
        evidence_id="p01-tile-1x1",
        document_id="AUTO-SCH-HDI-001",
        page=1,
        type=ElementType.IMAGE,
        content="Schéma faisceau HDI",
        figure_id="SCHEMA-P01-R1C1",
    )
    citations, invalid = normalize_citations(
        ["[SOURCE AUTO-SCH-HDI-001:p1:p01-tile-1x1]", "AUTO-SCH-HDI-001:p99:fake"],
        [cand],
    )
    assert len(citations) == 1
    assert citations[0].ref == "AUTO-SCH-HDI-001:p1:p01-tile-1x1"
    assert invalid == ["AUTO-SCH-HDI-001:p99:fake"]
