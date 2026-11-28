from src.common.models import ElementType, SearchCandidate
from src.retrieval.retrieval import rrf_pages


def _cand(doc, page, eid, kind, rank):
    return SearchCandidate(evidence_id=eid, document_id=doc, page=page, type=ElementType.TEXT,
                           content="x", text_rank=rank if kind == "text" else None,
                           image_rank=rank if kind == "image" else None,
                           sources=[kind])


def test_rrf_pages_combines_modalities_without_score_mixing():
    texts = [_cand("D1", 5, "p05-text", "text", 1), _cand("D1", 2, "p02-text", "text", 2)]
    images = [_cand("D1", 5, "p05-image", "image", 1), _cand("D1", 3, "p03-image", "image", 1)]
    ranking = rrf_pages(texts, images, k=60)
    assert ranking[0]["page"] == 5
    assert set(ranking[0]["sources"]) == {"text", "image"}
    assert ranking[0]["rrf"] > ranking[1]["rrf"]
