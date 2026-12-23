from __future__ import annotations

from typing import Any, Optional, TypedDict

from src.common.models import GeneratedAnswer, SearchCandidate
from src.retrieval.retrieval import RetrievalResult


class AgentState(TypedDict, total=False):
    question: str
    rewritten_question: Optional[str]
    visual_query: Optional[str]
    user_images: Optional[list[bytes]]
    user_roles: list[str]
    conversation_id: str
    history: list[dict[str, Any]]
    attempts: int
    status: str
    needs_clarification: bool
    clarification_question: Optional[str]
    mcp_only: bool
    retrieval: Optional[RetrievalResult]
    selected: list[SearchCandidate]
    images: list[SearchCandidate]
    answer: Optional[GeneratedAnswer]
    error: Optional[str]
    actor: Optional[str]
    planned_tools: list[dict[str, Any]]
    tool_results: list[dict[str, Any]]
    selected_agents: list[str]
    routing_reason: str
    maintenance_trace_redaction: bool
    agent_index: int
    vision_mode: bool
    llm_calls: int
    mcp_calls: int
    injection_suspected: bool
    injection_filtered: int
    started_at: float
    timings_ms: dict[str, float]
    steps: list[str]
