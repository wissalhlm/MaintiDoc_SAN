from src.agents.workflow import run_agent
from src.common.models import AnswerStatus, Citation, ElementType, GeneratedAnswer, SearchCandidate
from src.retrieval.retrieval import RetrievalResult


class FakeRetriever:
    def __init__(self, candidates):
        self.candidates = candidates

    def hybrid_search(self, question, visual_query=None, roles=None, top_pages=None):
        return RetrievalResult(query=question, visual_query=visual_query or question,
                               text_candidates=self.candidates, image_candidates=[],
                               selected=self.candidates, images=[c for c in self.candidates if c.modality == "image"],
                               page_ranking=[{"document_id": c.document_id, "page": c.page, "rrf": 1.0, "sources": ["text"]}
                                             for c in self.candidates])


class FakeGenerator:
    def __init__(self, answer):
        self.answer = answer

    def generate(self, question, selected, operational_context=None, prefer_vision=False, user_images=None):
        return self.answer


class FakeRuntime:
    def __init__(self, settings, candidates, answer):
        self.settings = settings
        self.retriever = FakeRetriever(candidates)
        self.generator = FakeGenerator(answer)


def _candidate():
    return SearchCandidate(evidence_id="p05-table-01", document_id="DOC-test", page=5,
                           type=ElementType.TABLE, content="AL-02 Orange Disque en pre-alerte")


def test_workflow_needs_clarification(tmp_settings):
    runtime = FakeRuntime(tmp_settings, [_candidate()], None)
    out = run_agent(runtime, "ça va ?")
    assert out["status"] == "needs_clarification"
    assert out["answer"].status == AnswerStatus.NEEDS_CLARIFICATION


def test_workflow_answered_with_valid_citation(tmp_settings):
    cand = SearchCandidate(
        evidence_id="p05-text-lambda",
        document_id="DOC-lambda",
        page=5,
        type=ElementType.TEXT,
        content="La sonde lambda mesure l'oxygène des gaz d'échappement.",
    )
    answer = GeneratedAnswer(status=AnswerStatus.ANSWERED,
                             answer="La sonde lambda mesure l'oxygène des gaz d'échappement.",
                             citations=[Citation(ref=cand.ref, document_id=cand.document_id, page=cand.page,
                                                 element_id=cand.evidence_id, type="text")])
    runtime = FakeRuntime(tmp_settings, [cand], answer)
    out = run_agent(runtime, "Que mesure la sonde lambda ?")
    assert out["status"] == "answered"
    assert out["answer"].citations[0].ref == cand.ref
    assert any("vérification" in step for step in out["steps"])


def test_workflow_insufficient_evidence(tmp_settings):
    runtime = FakeRuntime(tmp_settings, [], None)
    out = run_agent(runtime, "Question sans preuve ?")
    assert out["status"] == "insufficient_evidence"


def test_workflow_upgrades_insufficient_with_valid_citations(tmp_settings):
    cand = _candidate()
    answer = GeneratedAnswer(status=AnswerStatus.INSUFFICIENT_EVIDENCE,
                             answer="AL-02 signifie disque en pré-alerte selon le tableau.",
                             citations=[Citation(ref=cand.ref, document_id=cand.document_id, page=cand.page,
                                                 element_id=cand.evidence_id, type="table")],
                             clarification_question="Vérifier le modèle ?")
    runtime = FakeRuntime(tmp_settings, [cand], answer)
    out = run_agent(runtime, "Que signifie AL-02 ?")
    assert out["status"] == "answered"
    assert out["answer"].clarification_question is None
