"""Orchestration agentique de l'assistant RAG automobile.

- `classify_intent`, `extract_equipment_id`, `parse_ticket_draft_from_query` :
  helpers déterministes (intention, entités, brouillon de ticket).
- `build_workflow` / `run_agent` : graphe LangGraph actif (voir src/agents/nodes.py).
"""
from __future__ import annotations

import re
from typing import Literal, TypedDict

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
# API agentique active (src.agents.nodes / state) — streamlit_app, scripts,
# évaluation, couche de compatibilité runtime.
# ═══════════════════════════════════════════════════════════════════════════

def build_workflow(runtime):
    """Compile le graphe agentique actif (analyse → outils MCP → retrieval/boucle → LLM → vérif)."""
    from src.agents.nodes import (
        analyze_question,
        execute_mcp_tools,
        generate_answer,
        plan_mcp_tools,
        retrieve_evidence,
        rewrite_query,
        select_evidence,
        verify_answer,
    )
    from src.agents.state import AgentState

    # Les nœuds attendent (state, runtime) ; on les encapsule pour que LangGraph
    # n'injecte pas son propre objet Runtime dans le paramètre `runtime`.
    def _node(fn):
        def call(state):
            return fn(state, runtime)
        return call

    def route_after_analyze(state):
        if state.get("needs_clarification") or state.get("status") == "needs_clarification":
            return "end"
        return "plan_tools"

    def route_after_tools(state):
        if state.get("mcp_only"):
            return "verify_answer"
        return "retrieve"

    def route_after_retrieve(state):
        status = state.get("status")
        if status == "retrieved":
            return "select_evidence"
        if status == "needs_rewrite":
            return "rewrite_query"
        if status in {"insufficient_evidence", "answered"}:
            return "verify_answer"
        return "end"

    def route_after_select(state):
        if state.get("status") == "evidence_selected":
            return "generate_answer"
        if state.get("status") in {"insufficient_evidence", "answered"}:
            return "verify_answer"
        return "end"

    workflow = StateGraph(AgentState)
    workflow.add_node("analyze", _node(analyze_question))
    workflow.add_node("plan_tools", _node(plan_mcp_tools))
    workflow.add_node("execute_tools", _node(execute_mcp_tools))
    workflow.add_node("retrieve", _node(retrieve_evidence))
    workflow.add_node("rewrite_query", _node(rewrite_query))
    workflow.add_node("select_evidence", _node(select_evidence))
    workflow.add_node("generate", _node(generate_answer))
    workflow.add_node("verify", _node(verify_answer))

    workflow.add_edge(START, "analyze")
    workflow.add_conditional_edges(
        "analyze",
        route_after_analyze,
        {"end": END, "plan_tools": "plan_tools"},
    )
    workflow.add_edge("plan_tools", "execute_tools")
    workflow.add_conditional_edges(
        "execute_tools",
        route_after_tools,
        {"verify_answer": "verify", "retrieve": "retrieve"},
    )
    workflow.add_conditional_edges(
        "retrieve",
        route_after_retrieve,
        {
            "select_evidence": "select_evidence",
            "rewrite_query": "rewrite_query",
            "verify_answer": "verify",
            "end": END,
        },
    )
    workflow.add_edge("rewrite_query", "retrieve")
    workflow.add_conditional_edges(
        "select_evidence",
        route_after_select,
        {"generate_answer": "generate", "verify_answer": "verify", "end": END},
    )
    workflow.add_edge("generate", "verify")
    workflow.add_edge("verify", END)
    return workflow.compile()


def run_agent(runtime, question: str, user_roles: list[str] | None = None,
              visual_query: str | None = None, conversation_id: str = "default",
              actor: str | None = None, history: list[dict] | None = None,
              user_images: list[bytes] | None = None) -> dict:
    """Exécute une question via le workflow agentique actif et retourne l'état final."""
    import time as _time
    from src.agents.state import AgentState

    t0 = _time.perf_counter()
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

    graph = build_workflow(runtime)
    initial: AgentState = {
        "question": checked.text,
        "visual_query": (visual_query or "").strip() or None,
        "user_images": [bytes(img) for img in (user_images or []) if img][:1] or None,
        "user_roles": [str(r).lower() for r in (user_roles or []) if str(r).strip()],
        "conversation_id": conversation_id or "default",
        "history": list(history or []),
        "actor": actor or "agent",
        "attempts": 0,
        "planned_tools": [],
        "tool_results": [],
        "llm_calls": 0,
        "mcp_calls": 0,
        "started_at": _time.monotonic(),
        "timings_ms": {},
        "steps": ["question suspectée : motifs d'injection détectés (traitée comme donnée)"] if question_suspicious else [],
    }
    state = graph.invoke(initial, config={"recursion_limit": 20})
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
