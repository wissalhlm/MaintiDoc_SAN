from __future__ import annotations

from src.retrieval.retrieval import Retriever, question_needs_visual


def test_question_needs_visual_detects_visual_requests():
    assert not question_needs_visual("Que signifie le voyant AL-02 ?")
    assert not question_needs_visual("Quel est le rôle des deux fabrics ?")
    assert question_needs_visual("Décris l'image du panneau frontal")
    assert question_needs_visual("Fais un OCR de cette capture")


def test_hybrid_search_skips_image_branch_for_text_questions(tmp_settings, monkeypatch):
    retriever = Retriever.__new__(Retriever)
    retriever.settings = tmp_settings
    image_calls = []

    def fake_search_text(query, roles=None, top_k=None):
        return []

    def fake_search_images(query, visual_query=None, roles=None, top_k=None):
        image_calls.append((query, visual_query))
        return []

    monkeypatch.setattr(retriever, "search_text", fake_search_text)
    monkeypatch.setattr(retriever, "search_images", fake_search_images)

    result = retriever.hybrid_search("Que signifie AL-02 ?", roles=["technician"])

    assert image_calls == []
    assert result.image_candidates == []


def test_hybrid_search_runs_image_branch_on_demand(tmp_settings, monkeypatch):
    retriever = Retriever.__new__(Retriever)
    retriever.settings = tmp_settings
    image_calls = []

    def fake_search_text(query, roles=None, top_k=None):
        return []

    def fake_search_images(query, visual_query=None, roles=None, top_k=None):
        image_calls.append((query, visual_query))
        return []

    monkeypatch.setattr(retriever, "search_text", fake_search_text)
    monkeypatch.setattr(retriever, "search_images", fake_search_images)

    result = retriever.hybrid_search("Décris le schéma du zoning", roles=["technician"])

    assert len(image_calls) == 1
    assert result.image_candidates == []
