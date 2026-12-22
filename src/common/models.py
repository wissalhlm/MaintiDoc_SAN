from __future__ import annotations

import hashlib
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Literal, Optional
from uuid import NAMESPACE_URL, uuid5

from pydantic import BaseModel, ConfigDict, Field, field_validator


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def stable_uuid(*parts: object) -> str:
    return str(uuid5(NAMESPACE_URL, "maintidoc:" + ":".join(str(p) for p in parts)))


def enum_value(value: object) -> str:
    return str(getattr(value, "value", value))


class ElementType(str, Enum):
    TEXT = "text"
    TABLE = "table"
    IMAGE = "image"
    OCR = "ocr"


class DocumentStatus(str, Enum):
    INDEXED = "indexed"
    PENDING = "pending"
    ERROR = "error"
    DELETED = "deleted"


class AnswerStatus(str, Enum):
    ANSWERED = "answered"
    NEEDS_CLARIFICATION = "needs_clarification"
    INSUFFICIENT_EVIDENCE = "insufficient_evidence"
    ERROR = "error"


class TicketStatus(str, Enum):
    PENDING_APPROVAL = "pending_approval"
    APPROVED = "approved"
    REJECTED = "rejected"
    CREATED_SIMULATED = "created_simulated"


class UserRole(str, Enum):
    ADMIN = "admin"
    TECHNICIAN = "technician"
    READER = "reader"


class DocumentRecord(BaseModel):
    model_config = ConfigDict(use_enum_values=True)

    document_id: str
    file_name: str
    sha256: str
    source_path: str
    page_count: int = 0
    status: DocumentStatus = DocumentStatus.PENDING
    access_roles: list[str] = Field(default_factory=list)
    access_groups: list[str] = Field(default_factory=list)
    axe: str = "autre"
    type_document: str = "guide_technique"
    marque: str = ""
    langue: str = "fr"
    version: str = ""
    metadata: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime = Field(default_factory=utc_now)
    updated_at: datetime = Field(default_factory=utc_now)

    @field_validator("access_roles", "access_groups", mode="before")
    @classmethod
    def _lower_roles(cls, value):
        if value is None:
            return []
        return [str(v).lower() for v in value]


class ElementRecord(BaseModel):
    """Un élément extractible d'un PDF : texte, tableau, image ou OCR."""

    model_config = ConfigDict(use_enum_values=True)

    document_id: str
    element_id: str
    page: int = Field(ge=1)
    type: ElementType
    content: str = ""
    rows: list[list[str]] = Field(default_factory=list)
    bbox: list[float] = Field(default_factory=list)
    image_path: Optional[str] = None
    image_relpath: Optional[str] = None
    image_sha256: Optional[str] = None
    width: Optional[int] = None
    height: Optional[int] = None
    figure_id: Optional[str] = None
    ocr_engine: Optional[str] = None
    ocr_confidence: Optional[float] = None
    document_sha256: str = ""
    version: str = ""
    axe: str = "autre"
    type_document: str = "guide_technique"
    access_groups: list[str] = Field(default_factory=list)
    provenance: dict[str, Any] = Field(default_factory=dict)

    @property
    def evidence_ref(self) -> str:
        return f"{self.document_id}:p{self.page}:{self.element_id}"

    @property
    def point_id(self) -> str:
        return stable_uuid("point", self.document_id, self.element_id)


class Citation(BaseModel):
    ref: str
    document_id: str
    page: int
    element_id: str
    type: str = "text"
    valid: bool = True


class GeneratedAnswer(BaseModel):
    model_config = ConfigDict(use_enum_values=True)

    status: AnswerStatus
    answer: str
    citations: list[Citation] = Field(default_factory=list)
    uncertainties: list[str] = Field(default_factory=list)
    clarification_question: Optional[str] = None
    proposed_action: Optional[str] = None
    raw_response: Optional[str] = None


class SearchCandidate(BaseModel):
    model_config = ConfigDict(use_enum_values=True)

    evidence_id: str
    document_id: str
    page: int
    type: ElementType
    content: str = ""
    image_path: Optional[str] = None
    image_relpath: Optional[str] = None
    figure_id: Optional[str] = None
    document_sha256: str = ""
    version: str = ""
    axe: str = "autre"
    type_document: str = "guide_technique"
    access_groups: list[str] = Field(default_factory=list)
    access_roles: list[str] = Field(default_factory=list)
    text_rank: Optional[int] = None
    image_rank: Optional[int] = None
    text_score: Optional[float] = None
    image_score: Optional[float] = None
    rrf_score: float = 0.0
    rerank_score: Optional[float] = None
    sources: list[str] = Field(default_factory=list)

    @property
    def ref(self) -> str:
        return f"{self.document_id}:p{self.page}:{self.evidence_id}"

    @property
    def modality(self) -> str:
        return "image" if enum_value(self.type) == ElementType.IMAGE.value else "text"


class TicketDraft(BaseModel):
    model_config = ConfigDict(use_enum_values=True)

    ticket_id: str
    equipment_id: str
    title: str
    description: str
    priority: Literal["low", "medium", "high", "critical"] = "medium"
    evidence_refs: list[str] = Field(default_factory=list)
    status: TicketStatus = TicketStatus.PENDING_APPROVAL
    created_by: str = "agent"
    approved_by: Optional[str] = None
    created_at: datetime = Field(default_factory=utc_now)
    updated_at: datetime = Field(default_factory=utc_now)
    idempotency_key: Optional[str] = None


class EquipmentHistoryEvent(BaseModel):
    event_id: str
    equipment_id: str
    occurred_at: str
    kind: str
    summary: str
    severity: str = "info"


class MaintenanceTicket(BaseModel):
    ticket_id: str
    equipment_id: str
    title: str
    description: str
    priority: str
    status: str
    created_at: str
    updated_at: str
