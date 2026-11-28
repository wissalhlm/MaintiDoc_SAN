from __future__ import annotations

from typing import Sequence

from src.common.models import GeneratedAnswer, SearchCandidate
from src.llm.response_generator import _candidate_ref


def _status(answer: GeneratedAnswer) -> str:
    status = getattr(answer, "status", "")
    return getattr(status, "value", status)


def citation_precision(answer: GeneratedAnswer, selected: Sequence[SearchCandidate]) -> float:
    if not answer.citations:
        return 0.0 if _status(answer) == "answered" else 1.0
    allowed = {_candidate_ref(c) for c in selected}
    valid = sum(1 for c in answer.citations if c.ref in allowed)
    return valid / len(answer.citations)


def citation_recall(answer: GeneratedAnswer, selected: Sequence[SearchCandidate]) -> float:
    if not selected:
        return 0.0
    cited = {c.ref for c in answer.citations}
    # Rappel simple : proportion de preuves citées parmi les preuves sélectionnées (borne basse).
    return len(cited) / len(selected)


def abstention_correct(answer: GeneratedAnswer, expected_status: str | None) -> bool | None:
    if expected_status is None:
        return None
    return _status(answer) == expected_status


def evaluate_answer(answer: GeneratedAnswer, selected: Sequence[SearchCandidate],
                     expected_status: str | None = None) -> dict[str, float | bool | None]:
    return {
        "citation_precision": citation_precision(answer, selected),
        "citation_recall": citation_recall(answer, selected),
        "abstention_correct": abstention_correct(answer, expected_status),
        "num_citations": float(len(answer.citations)),
        "answered": float(_status(answer) == "answered"),
    }
