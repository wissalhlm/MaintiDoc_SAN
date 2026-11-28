from src.common.models import AnswerStatus, ElementType, SearchCandidate
from src.llm.response_generator import ResponseGenerator


class FakeOllama:
    def __init__(self, parsed):
        self.parsed = parsed
        self.calls = 0
        self.images = []

    def is_available(self):
        return True

    def chat_json(self, messages, schema=None, images=None):
        self.calls += 1
        self.images = list(images or [])
        return self.parsed, '{"ok":true}'


def test_generate_normalizes_string_citations(tmp_settings):
    gen = ResponseGenerator(tmp_settings)
    cand = SearchCandidate(evidence_id="p05-table-01", document_id="DOC-test", page=5,
                           type=ElementType.TABLE, content="AL-02 Orange Disque en pre-alerte")
    gen.llm = FakeOllama({
        "status": "answered",
        "answer": "AL-02 signifie disque en pré-alerte.",
        "citations": [cand.ref, "DOC-test:p5:inconnu"],
        "uncertainties": [],
        "clarification_question": None,
    })
    answer = gen.generate("Que signifie AL-02 ?", [cand])
    assert answer.status == AnswerStatus.ANSWERED
    assert [c.ref for c in answer.citations] == [cand.ref]
    assert any("citation" in u.lower() for u in answer.uncertainties)


def test_generate_downgrades_answer_without_valid_citation(tmp_settings):
    gen = ResponseGenerator(tmp_settings)
    cand = SearchCandidate(evidence_id="p05-table-01", document_id="DOC-test", page=5,
                           type=ElementType.TABLE, content="contenu")
    gen.llm = FakeOllama({
        "status": "answered",
        "answer": "Réponse sans source.",
        "citations": ["DOC-test:p9:inconnu"],
        "uncertainties": [],
        "clarification_question": None,
    })
    answer = gen.generate("Question ?", [cand])
    assert answer.status == AnswerStatus.INSUFFICIENT_EVIDENCE
    assert answer.citations == []


def _image_candidate(tmp_settings):
    img_dir = tmp_settings.storage_dir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    image_path = img_dir / "p02-image-01.png"
    image_path.write_bytes(b"fake-png")
    return SearchCandidate(
        evidence_id="p02-image-01",
        document_id="DOC-test",
        page=2,
        type=ElementType.IMAGE,
        image_path=str(image_path),
        figure_id="FIG-01",
    )


def test_generate_text_question_does_not_use_vision_model(tmp_settings):
    gen = ResponseGenerator(tmp_settings)
    cand = _image_candidate(tmp_settings)
    parsed = {
        "status": "answered",
        "answer": "Réponse texte.",
        "citations": [cand.ref],
        "uncertainties": [],
        "clarification_question": None,
    }
    text_llm = FakeOllama(parsed)
    vision_llm = FakeOllama(parsed)
    gen.llm = text_llm
    gen.vision_llm = vision_llm

    answer = gen.generate("Que signifie AL-02 ?", [cand])

    assert answer.status == AnswerStatus.ANSWERED
    assert text_llm.calls == 1
    assert vision_llm.calls == 0
    assert text_llm.images == []


def test_generate_prefer_vision_uses_vision_model_with_images(tmp_settings):
    gen = ResponseGenerator(tmp_settings)
    cand = _image_candidate(tmp_settings)
    parsed = {
        "status": "answered",
        "answer": "La figure montre le zoning.",
        "citations": [cand.ref],
        "uncertainties": [],
        "clarification_question": None,
    }
    text_llm = FakeOllama(parsed)
    vision_llm = FakeOllama(parsed)
    gen.llm = text_llm
    gen.vision_llm = vision_llm

    answer = gen.generate("Décris l'image du zoning", [cand], prefer_vision=True)

    assert answer.status == AnswerStatus.ANSWERED
    assert text_llm.calls == 0
    assert vision_llm.calls == 1
    assert len(vision_llm.images) == 1


def test_generate_user_image_forces_vision_without_document_citation(tmp_settings):
    gen = ResponseGenerator(tmp_settings)
    parsed = {
        "status": "answered",
        "answer": "Le voyant semble orange, mais la lecture reste incertaine.",
        "citations": [],
        "uncertainties": [],
        "clarification_question": None,
    }
    text_llm = FakeOllama(parsed)
    vision_llm = FakeOllama(parsed)
    gen.llm = text_llm
    gen.vision_llm = vision_llm

    answer = gen.generate("Que vois-tu sur cette image ?", [], user_images=[b"user-image"])

    assert answer.status == AnswerStatus.ANSWERED
    assert answer.citations == []
    assert text_llm.calls == 0
    assert vision_llm.calls == 1
    assert len(vision_llm.images) == 1
    assert any("image" in u.lower() for u in answer.uncertainties)
