"""Orchestration agentique de l'assistant RAG automobile.

- `classify_intent`, `extract_equipment_id`, `parse_ticket_draft_from_query` :
  helpers déterministes (intention, entités, brouillon de ticket).
- `build_workflow` / `run_agent` : graphe LangGraph actif (voir src/agents/nodes.py).
"""
from __future__ import annotations

import os
import re
from typing import Literal, TypedDict
from uuid import uuid4

from langchain_core.runnables import RunnableLambda
from langgraph.graph import END, START, StateGraph

from config.logging_config import get_logger
from src.mcp.store import compute_idempotency_key
from src.utils.helpers import normalize_unicode as normalize_text, tokenize

logger = get_logger(__name__)

IntentType = Literal[
    "manual_question",
    "equipment_history",
    "open_tickets",
    "ticket_preparation",
    "ambiguous",
]


class MaintiDocState(TypedDict, total=False):
    query: str
    rewritten_query: str
    intent: IntentType
    equipment_id: str
    tool_calls_count: int
    max_tool_calls: int
    retrieval_attempts: int
    evidence: list[dict]
    chosen_images: list[str]
    rrf_pages: list[dict]
    mcp_payload: dict
    ticket_draft: dict
    raw_llm_output: dict
    answer: str
    status: str  # answered | needs_clarification | abstained | awaiting_human_validation | error
    citations: list[dict]
    citation_checks: list[dict]
    uncertainties: list[str]
    steps_trace: list[str]
    messages: list
    error: str


# -- Détection d'intention déterministe + extraction d'entités ----------------
EQUIPMENT_REGEX = re.compile(
    r"\b(VEH[-_ ]?\d{3,4}|VEHICULE[-_ ]?\d{3,4}|SAN[-_ ]?LAB[-_ ]?\d{4})\b",
    re.IGNORECASE,
)
ALARM_REGEX = re.compile(r"\b(DTC[- ]?P?\d{4}|P0\d{3}|P2\d{3}|U\d{4}|B\d{4}|C\d{4}|AL-0[0-4]|PROC-[A-Z]+-\d+|DIAG-[A-Z]+-\d+|DISC-\d+|INC-\d+|EVT-\d+|FIG-0[1-5])\b", re.IGNORECASE)


def extract_equipment_id(query: str, default: str = "") -> str:
    m = EQUIPMENT_REGEX.search(query or "")
    if not m:
        return default
    raw = re.sub(r"[\s_]+", "-", m.group(1).upper())
    raw = raw.replace("VEHICULE", "VEH")
    if raw.startswith("SANLAB"):
        raw = raw.replace("SANLAB", "SAN-LAB")
    return raw


def classify_intent(query: str) -> tuple[IntentType, str]:
    """Classifie la demande parmi les 4 intentions métier + cas ambigu."""
    q_raw = (query or "").strip()
    q = normalize_text(q_raw)
    tokens = tokenize(q_raw, drop_stopwords=False)

    if len(tokens) < 2 and not ALARM_REGEX.search(q_raw):
        return "ambiguous", "Demande trop courte ou imprécise."

    # 1. Préparation / ouverture / création d'un ticket
    ticket_create_patterns = [
        r"\b(creer|cree|ouvrir|ouvre|preparer|prepare|soumettre|declarer|nouveau)\b.*\bticket\b",
        r"\bticket\b.*\b(creer|ouvrir|preparer|pour|sur|alerte|incident|panne)\b",
        r"\bdeclarer un incident\b",
    ]
    if any(re.search(p, q) for p in ticket_create_patterns):
        return "ticket_preparation", "Demande de préparation/création de ticket détectée."

    # 2. Consultation des tickets ouverts
    open_ticket_patterns = [
        r"\btickets?\s+(ouverts?|en cours|actifs?|existants?)\b",
        r"\b(liste|lister|voir|consulter|afficher|quels sont)\b.*\btickets?\b",
        r"\btickets?\s+de\s+maintenance\b",
    ]
    if any(re.search(p, q) for p in open_ticket_patterns):
        return "open_tickets", "Demande de consultation des tickets ouverts détectée."

    # 3. Historique d'un véhicule / équipement (MCP)
    history_patterns = [
        r"\bhistorique\b.*\b(equipement|vehicule|véhicule|voiture|camion|utilitaire|interventions?|incidents?|maintenance)\b",
        r"\binterventions?\s+(precedentes?|passees?|anterieures?)\b",
        r"\bhistorique\s+de\s+(san|veh|véhicule)\b",
        r"\bhistorique\b.*\b(san[-_ ]?lab|veh[-_ ]?\d)",
    ]
    if any(re.search(p, q) for p in history_patterns):
        return "equipment_history", "Demande d'historique équipement via MCP détectée."

    # 4. Ambiguïté manifeste : mot isolé générique sans contexte technique
    vague_only = {"aide", "bonjour", "salut", "probleme", "erreur", "panne", "san", "veh", "véhicule", "maintenance", "ticket"}
    if len(tokens) <= 2 and set(tokens).issubset(vague_only):
        return "ambiguous", "Intention ambiguë : plusieurs actions possibles."

    # 5. Par défaut : question sur le corpus documentaire (automobile)
    return "manual_question", "Question documentaire sur le corpus automobile."


def parse_ticket_draft_from_query(query: str) -> dict:
    """Extrait un brouillon structuré de ticket depuis une demande en langage naturel."""
    q_norm = normalize_text(query)
    eq_id = extract_equipment_id(query, default="VEH-2000")

    # Priorité
    priority = "medium"
    if any(w in q_norm for w in ("critique", "critical", "urgence", "rouge", "p0", "indisponible", "bloque")):
        priority = "critical" if "critique" in q_norm or "critical" in q_norm else "high"
    elif any(w in q_norm for w in ("haute", "high", "elevee", "p1", "p0420", "p0300")):
        priority = "high"
    elif any(w in q_norm for w in ("basse", "low", "faible", "mineur")):
        priority = "low"

    # Extraction d'un code d'alarme ou composant pour construire un titre propre
    alarms = [m.upper() for m in ALARM_REGEX.findall(query)]
    cleaned = re.sub(
        r"(?i)^(peux[- ]tu\s+|merci\s+de\s+|je\s+veux\s+|veuillez\s+)?(preparer|creer|ouvrir|declarer)\s+(un\s+)?ticket(\s+de\s+maintenance)?(\s+pour|\s+sur|\s*:)?\s*",
        "",
        query.strip(),
    ).strip(" .:")

    if len(cleaned) >= 6:
        title = cleaned[:90]
    elif alarms:
        title = f"Intervention {eq_id} suite à {', '.join(alarms)}"
    else:
        title = ""

    description = query.strip() if len(query.strip()) >= 15 else ""
    missing = []
    if not title or len(title) < 5:
        missing.append("title (objet précis de l'intervention)")
    if not description or len(description) < 15:
        missing.append("description (symptôme ou constat observé)")

    idem = compute_idempotency_key(eq_id, title or "draft", description or "draft")
    return {
        "equipment_id": eq_id,
        "title": title,
        "description": description,
        "priority": priority,
        "evidence_ids": alarms,
        "idempotency_key": idem,
        "missing_fields": missing,
    }


# ═══════════════════════════════════════════════════════════════════════════
# API agentique active (src.agents.nodes / state) — gradio_app, scripts,
# évaluation, couche de compatibilité runtime.
# ═══════════════════════════════════════════════════════════════════════════

def build_workflow(runtime):
    """Compile the orchestrator and its three named LangGraph worker nodes."""
    from src.agents.nodes import (
        agent_documentaire,
        agent_maintenance,
        agent_vision,
        orchestrate_agents,
        verify_answer,
    )
    from src.agents.state import AgentState

    def named_node(name, tag, fn, *, advances_agent=False):
        def call(state):
            result = dict(fn(state, runtime))
            if advances_agent:
                result["agent_index"] = int(state.get("agent_index", 0)) + 1
            return result

        return RunnableLambda(call).with_config(
            {"run_name": name, "tags": [tag]}
        )

    def next_step(state):
        if state.get("needs_clarification") or state.get("status") == "needs_clarification":
            return "end"
        if state.get("status") == "error":
            return "end"
        agents = state.get("selected_agents") or []
        index = int(state.get("agent_index", 0))
        if index >= len(agents):
            return "verify"
        return agents[index]

    workflow = StateGraph(AgentState)
    workflow.add_node(
        "orchestrateur",
        named_node("orchestrateur", "agent:orchestrateur", orchestrate_agents),
    )
    workflow.add_node(
        "agent_documentaire",
        named_node(
            "agent_documentaire",
            "agent:documentaire",
            agent_documentaire,
            advances_agent=True,
        ),
    )
    workflow.add_node(
        "agent_vision",
        named_node(
            "agent_vision",
            "agent:vision",
            agent_vision,
            advances_agent=True,
        ),
    )
    workflow.add_node(
        "agent_maintenance",
        named_node(
            "agent_maintenance",
            "agent:maintenance",
            agent_maintenance,
            advances_agent=True,
        ),
    )
    workflow.add_node(
        "verify_answer",
        named_node("verify_answer", "stage:verification", verify_answer),
    )
    path_map = {
        "agent_documentaire": "agent_documentaire",
        "agent_vision": "agent_vision",
        "agent_maintenance": "agent_maintenance",
        "verify": "verify_answer",
        "end": END,
    }
    workflow.add_edge(START, "orchestrateur")
    workflow.add_conditional_edges(
        "orchestrateur", next_step, path_map,
    )
    for name in ("agent_maintenance", "agent_documentaire", "agent_vision"):
        workflow.add_conditional_edges(name, next_step, path_map)
    workflow.add_edge("verify_answer", END)
    return workflow.compile()


def _invoke_with_optional_langsmith_tracing(graph, initial):
    """Invoke LangGraph avec traces LangSmith uniquement après opt-in explicite.

    Activé seulement si ``LANGSMITH_TRACING=true`` ET ``LANGSMITH_API_KEY``
    sont définis. Toutes les données envoyées passent par
    ``redact_sensitive_data`` ; pour agent_maintenance, le contenu des
    demandes d'ordres (question/historique/réponse) est masqué en plus.
    Désactivé ou sans clé : exécution normale, aucun client créé.
    """
    selected_agents = list(initial.get("selected_agents") or [])
    user_roles = list(initial.get("user_roles") or [])
    tags = ["agent:orchestrateur"] + [
        f"agent:{name.removeprefix('agent_')}" for name in selected_agents
    ]
    run_id = uuid4()
    metadata = {
        "selected_agents": selected_agents,
        "routing_reason": initial.get("routing_reason", ""),
        "llm_calls": f"{int(initial.get('llm_calls') or 0)}/6",
        "mcp_calls": f"{int(initial.get('mcp_calls') or 0)}/3",
        "status": "running",
        "user_role": user_roles,
        "thread_id": str(initial.get("conversation_id") or "default"),
    }
    config = {
        "recursion_limit": 20,
        "run_id": run_id,
        "run_name": "run_agent",
        "tags": tags,
        "metadata": metadata,
    }

    api_key = os.environ.get("LANGSMITH_API_KEY", "").strip()
    tracing_enabled = os.environ.get("LANGSMITH_TRACING", "").strip().lower() == "true"
    if not tracing_enabled or not api_key:
        try:
            from langsmith.run_helpers import tracing_context
        except ImportError:
            return graph.invoke(initial, config=config)
        with tracing_context(enabled=False):
            return graph.invoke(initial, config=config)

    from langchain_core.tracers.context import tracing_v2_enabled
    from langsmith import Client
    from src.security.redaction import redact_sensitive_data

    # LANGSMITH_SHOW_CONTENT=true : questions et réponses visibles, y compris
    # pour la maintenance (les secrets, titres et descriptions restent masqués).
    show_content = os.environ.get("LANGSMITH_SHOW_CONTENT", "").strip().lower() == "true"

    def readable(value):
        """Question / réponse en tête, pour l'aperçu Input / Output."""
        if not isinstance(value, dict):
            return value
        answer = value.get("answer")
        if isinstance(answer, dict) and "answer" in answer:
            value = {**value, "answer": answer["answer"]}
        first = [k for k in ("answer", "question") if value.get(k)][:1]
        return {**{k: value[k] for k in first}, **value}

    def trace_anonymizer(payload):
        redacted = readable(redact_sensitive_data(payload))
        if show_content or not (
            "agent_maintenance" in selected_agents
            or initial.get("maintenance_trace_redaction")
        ):
            return redacted

        def hide_order_request_content(value):
            if isinstance(value, dict):
                return {
                    key: "[REDACTED]"
                    if str(key).lower() in {"question", "history", "answer", "raw_response"}
                    else hide_order_request_content(item)
                    for key, item in value.items()
                }
            if isinstance(value, list):
                return [hide_order_request_content(item) for item in value]
            return value

        return hide_order_request_content(redacted)

    # Workspace agent-based : LANGSMITH_AGENT_ID + LANGSMITH_AGENT_ENVIRONMENT
    # adressent les traces (on ne passe alors PAS de project_name, qui
    # primerait sur l'adressage agent et enverrait les traces vers un projet
    # legacy). Sinon, repli projet via LANGSMITH_PROJECT (défaut "maintidoc").
    if os.environ.get("LANGSMITH_AGENT_ID", "").strip():
        project_name = None
    else:
        project_name = os.environ.get("LANGSMITH_PROJECT", "").strip() or "maintidoc"
    client = Client(api_key=api_key, anonymizer=trace_anonymizer)
    try:
        with tracing_v2_enabled(project_name=project_name, client=client):
            result = graph.invoke(initial, config=config)
            metadata.update({
                "llm_calls": f"{int(result.get('llm_calls') or 0)}/6",
                "mcp_calls": f"{int(result.get('mcp_calls') or 0)}/3",
                "status": result.get("status", "unknown"),
            })
            try:
                client.update_run(run_id, extra={"metadata": metadata})
            except Exception as exc:  # noqa: BLE001
                # L'observabilité ne doit jamais faire échouer une réponse.
                logger.warning("Trace LangSmith non envoyée (%s).", type(exc).__name__)
            return result
    finally:
        client.close()


def run_agent(runtime, question: str, user_roles: list[str] | None = None,
              visual_query: str | None = None, conversation_id: str = "default",
              actor: str | None = None, history: list[dict] | None = None,
              user_images: list[bytes] | None = None) -> dict:
    """Exécute une question via le workflow agentique actif et retourne l'état final."""
    import time as _time
    from src.agents.state import AgentState

    t0 = _time.perf_counter()
    started_at = _time.monotonic()
    # Validation d'entrée pour les appels hors interface (rt.ask, scripts, API) :
    # l'UI Streamlit applique déjà validate_question() en amont.
    from src.common.exceptions import SecurityError
    from src.security.input_validation import validate_question
    try:
        checked = validate_question(question, runtime.settings)
    except SecurityError as exc:
        return {"status": "error", "error": str(exc), "answer": None,
                "timings_ms": {"total_ms": round((_time.perf_counter() - t0) * 1000.0, 1)},
                "steps": ["validation de la question rejetée"]}
    question_suspicious = checked.suspicious

    from src.agents.nodes import analyze_question, choose_subagents

    roles = [str(r).lower() for r in (user_roles or []) if str(r).strip()]
    images = [bytes(img) for img in (user_images or []) if img][:1] or None
    visual_text = (visual_query or "").strip() or None
    preview = analyze_question(
        {
            "question": checked.text,
            "visual_query": visual_text,
            "user_images": images,
        },
        runtime,
    )
    planned_agents, planned_reason = choose_subagents(
        checked.text, images, visual_text, roles, runtime.settings
    )
    if preview.get("needs_clarification"):
        selected_agents, routing_reason = [], "précision utilisateur requise avant le routage"
    else:
        selected_agents, routing_reason = planned_agents, planned_reason
    graph = build_workflow(runtime)
    initial: AgentState = {
        "question": checked.text,
        "visual_query": visual_text,
        "user_images": images,
        "user_roles": roles,
        "conversation_id": conversation_id or "default",
        "history": list(history or []),
        "actor": actor or "agent",
        "attempts": 0,
        "planned_tools": [],
        "tool_results": [],
        "llm_calls": 0,
        "mcp_calls": 0,
        "started_at": started_at,
        "timings_ms": {},
        "selected_agents": selected_agents,
        "routing_reason": routing_reason,
        "maintenance_trace_redaction": "agent_maintenance" in planned_agents,
        "agent_index": 0,
        "steps": ["question suspectée : motifs d'injection détectés (traitée comme donnée)"] if question_suspicious else [],
    }
    state = _invoke_with_optional_langsmith_tracing(graph, initial)
    total_ms = round((_time.perf_counter() - t0) * 1000.0, 1)
    if isinstance(state, dict):
        out = dict(state)
        timings = dict(out.get("timings_ms") or {})
        timings["total_ms"] = total_ms
        out["timings_ms"] = timings
        logger.info("run_agent terminé en %.1f ms (statut=%s, timings=%s)", total_ms, out.get("status"), timings)
        return out
    return {"status": "error", "error": "État de workflow inattendu", "answer": None,
            "timings_ms": {"total_ms": total_ms}, "steps": []}