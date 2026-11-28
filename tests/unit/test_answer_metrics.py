from src.common.models import AnswerStatus, Citation, ElementType, GeneratedAnswer, SearchCandidate
from src.evaluation.answer_metrics import citation_precision, citation_recall, evaluate_answer


def _candidate():
    return SearchCandidate(evidence_id="p05-table-01", document_id="DOC-test", page=5,
                           type=ElementType.TABLE, content="AL-02 Orange")


def test_citation_precision_and_recall():
    cand = _candidate()
    answer = GeneratedAnswer(
        status=AnswerStatus.ANSWERED,
        answer="AL-02 signifie pré-alerte.",
        citations=[Citation(ref=cand.ref, document_id=cand.document_id, page=cand.page,
                            element_id=cand.evidence_id, type="table")],
    )
    metrics = evaluate_answer(answer, [cand], expected_status="answered")
    assert metrics["citation_precision"] == 1.0
    assert metrics["citation_recall"] == 1.0
    assert metrics["abstention_correct"] is True


def test_abstention_correct_for_insufficient():
    answer = GeneratedAnswer(status=AnswerStatus.INSUFFICIENT_EVIDENCE, answer="Pas de preuve.", citations=[])
    metrics = evaluate_answer(answer, [], expected_status="insufficient_evidence")
    assert metrics["abstention_correct"] is True
    assert metrics["citation_precision"] == 1.0
