from __future__ import annotations

from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from config.settings import Settings, get_settings
from src.common.exceptions import MaintiDocError
from src.utils.helpers import read_json


class EvalQuestion(BaseModel):
    question: str
    category: str = "general"
    relevant_refs: list[str] = Field(default_factory=list)
    relevant_pages: list[int] = Field(default_factory=list)
    expected_status: str | None = None  # answered | needs_clarification | insufficient_evidence
    visual_query: str | None = None
    requires_image: bool = False
    requires_table: bool = False
    notes: str | None = None


def load_dataset(path: Path | None = None, settings: Settings | None = None) -> list[EvalQuestion]:
    settings = settings or get_settings()
    path = path or settings.eval_dataset_path
    if not path.exists():
        raise MaintiDocError(f"Jeu d'évaluation introuvable : {path}")
    data: Any = read_json(path)
    if isinstance(data, dict):
        data = data.get("questions", [])
    if not isinstance(data, list):
        raise MaintiDocError("Le jeu d'évaluation doit être une liste ou un objet avec 'questions'.")
    return [EvalQuestion.model_validate(item) for item in data]
