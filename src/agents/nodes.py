from __future__ import annotations

import logging
import re
import time
from typing import Any

from config.settings import Settings
from src.agents import tools as agent_tools
from src.agents.state import AgentState
from src.common.exceptions import RetrievalError
from src.common.models import AnswerStatus, GeneratedAnswer, enum_value
from src.llm.response_generator import ResponseGenerator
from src.retrieval.retrieval import Retriever
from src.security.input_validation import contains_injection
from src.security.safety_guardrails import enforce_answer_safety

logger = logging.getLogger(__name__)

AMBIGUOUS_PATTERNS = [
    r"^(ça|cela|ceci|ça va|ok|bonjour|salut)\b",
    r"^(?:probl[eè]me|panne|souci)\s*[.!?]*$",
    r"\b(truc|machin|bidule)\b",
    # Formulations vagues seulement : « j'ai une panne » ≠ « causes de panne ».
    r"^(?:j'ai|on a|il y a|j'ai eu)\s+(?:un|une|des|le|la)?\s*(?:problème|souci|panne)\b",
]

# Clarification véhicule : mention d'un véhicule sans identifiant exploitable.
_VEHICLE_MENTION_RE = re.compile(
    r"\b(voiture|vehicule|véhicule|auto|clio|transit|golf|308|3008|megane|berlingo|"
    r"polo|focus|yaris|corolla|206|307|captur|scenic)\b",
    re.IGNORECASE,
)
_INTENT_NEEDS_VEHICLE = {"equipment_history", "ticket_preparation"}


def _has_vehicle_id(question: str) -> bool:
    from src.agents.workflow import EQUIPMENT_REGEX
    return bool(EQUIPMENT_REGEX.search(question or ""))


def _clarification_for(question: str, user_images: list[bytes] | None) -> tuple[str, str] | None:
    """Retourne (kind, question de clarification) si une précision est requise."""
    q = (question or "").strip()
    # Photo fournie sans question exploitable -> photo illisible / à décrire.
    if user_images and len(q) < 8:
        return (
            "photo_illisible",
            "La photo fournie ne suffit pas à identifier la panne : pouvez-vous décrire le symptôme "
            "(voyant allumé, bruit, fuite…) ou reprendre la photo plus nette ?",
        )
    from src.agents.workflow import classify_intent
    intent, _ = classify_intent(q)
    if intent in _INTENT_NEEDS_VEHICLE and not _has_vehicle_id(q):
        return (
            "vehicule_manquant",
            "Pour quel véhicule ? Indiquez l'identifiant (ex. VEH-2000) ou la marque, le modèle et l'année.",
        )
    # Question véhicule sans identifiant : marque/modèle/année utiles à la réponse.
    if intent == "manual_question" and _VEHICLE_MENTION_RE.search(q) and not _has_vehicle_id(q):
        return (
            "vehicule_attributs",
            "Pouvez-vous préciser la marque, le modèle et l'année du véhicule concerné ?",
        )
    return None


def _global_timeout_exceeded(state: AgentState, runtime: AgentRuntime) -> bool:
    """Timeout global 60 s (hors attente humaine : mesuré dans run_agent uniquement)."""
    limit = float(getattr(runtime.settings, "agent_global_timeout_seconds", 60.0) or 60.0)
    started = state.get("started_at")
    if started is None or limit <= 0:
        return False
    return (time.monotonic() - float(started)) > limit


def _timeout_answer(state: AgentState, node: str) -> dict[str, Any]:
    steps = _step(state, f"{node} : délai global dépassé")
    return {
        "status": "error",
        "error": "Délai global dépassé",
        "answer": GeneratedAnswer(
            status=AnswerStatus.ERROR,
            answer="La demande a dépassé le délai global autorisé ; elle n'a pas pu aboutir.",
            uncertainties=["Timeout global atteint (60 s hors attente humaine)."],
        ),
        "steps": steps,
    }
_DOC_MIXED_RE = re.compile(
    r"\b(manuel|proc[ée]dure|sch[ée]ma|figure|que signifie|signification|comment v[ée]rifier|tableau|page|selon le|"
    r"guide|documentation|diagnostic|sympt[oô]me|phare|projecteur|sonde|capteur|compresseur|[ée]chappement|"
    r"faisceau|frein|radiateur|calculateur)\b",
    re.IGNORECASE,
)
_VISION_REQUEST_RE = re.compile(
    r"\b(image|photo|photographie|sch[ée]ma|figure|ocr|vision|"
    r"analyse(?:r)?\s+l['’]?image|d[ée]cris|que voit[- ]on)\b",
    re.IGNORECASE,
)

MAX_LLM_CALLS = 6
MAX_MCP_CALLS = 3


def choose_subagents(question: str, user_images: list[bytes] | None,
                     visual_query: str | None, roles: list[str] | None,
                     settings: Settings) -> tuple[list[str], str]:
    """Choose relevant workers deterministically, without spending model or MCP calls."""
    question = (question or "").strip()
    visual_text = (visual_query or "").strip()
    planned_tools = agent_tools.plan_tools(question, roles, settings)
    maintenance = bool(planned_tools)
    vision = bool(user_images) or bool(visual_text) or bool(_VISION_REQUEST_RE.search(question))
    documentation = bool(_DOC_MIXED_RE.search(question)) or (
        vision and bool(_DOC_MIXED_RE.search(visual_text))
    ) or (not maintenance and not vision)

    selected = []
    reasons = []
    if maintenance:
        selected.append("agent_maintenance")
        reasons.append("requête opérationnelle reconnue par le planificateur MCP")
    if documentation:
        selected.append("agent_documentaire")
        reasons.append("question documentaire ou demande mixte avec recherche de preuves")
    if vision:
        selected.append("agent_vision")
        reasons.append(
            "image fournie" if user_images else "demande visuelle; preuves OCR/texte en repli"
        )
    if not selected:
        selected.append("agent_documentaire")
        reasons.append("routage documentaire par défaut")

    return selected, "; ".join(reasons)


def orchestrate_agents(state: AgentState, runtime: AgentRuntime) -> dict[str, Any]:
    """Validate the request and expose the orchestrator's selected workers to the trace."""
    analyzed = analyze_question(state, runtime)
    if analyzed.get("needs_clarification"):
        return {
            **analyzed,
            "selected_agents": [],
            "routing_reason": "précision utilisateur requise avant le routage",
            "agent_index": 0,
        }
    selected, reason = choose_subagents(
        analyzed.get("question") or state.get("question") or "",
        state.get("user_images"),
        analyzed.get("visual_query") or state.get("visual_query"),
        state.get("user_roles"),
        runtime.settings,
    )
    steps = list(analyzed.get("steps") or [])
    steps.append(
        "orchestrateur : agents sélectionnés — "
        + ", ".join(selected)
        + f" ({reason})"
    )
    return {
        **analyzed,
        "selected_agents": selected,
        "routing_reason": reason,
        "agent_index": 0,
        "status": "running",
        "steps": steps,
    }


def _timings(state: AgentState, key: str, elapsed_ms: float) -> dict[str, float]:
    timings = dict(state.get("timings_ms") or {})
    timings[key] = round(timings.get(key, 0.0) + elapsed_ms, 1)
    return timings


def _is_pure_operational_query(state: AgentState, tool_results: list[dict[str, Any]]) -> bool:
    if not agent_tools.has_successful_tools(tool_results):
        return False
    selected_agents = state.get("selected_agents") or []
    if selected_agents and (
        selected_agents != ["agent_maintenance"]
    ):
        return False
    # Si la requête porte sur un ticket de préparation, répondre directement sans LLM.
    if any(r.get("tool") == "prepare_repair_order" and r.get("ok") for r in tool_results):
        return True
    if state.get("user_images") or (state.get("visual_query") or "").strip():
        return False
    question = state.get("question") or ""
    return not bool(_DOC_MIXED_RE.search(question))


def _format_mcp_answer(tool_results: list[dict[str, Any]]) -> str:
    sections: list[str] = []
    for res in tool_results:
        if not res.get("ok"):
            continue
        tool = res.get("tool")
        data = res.get("data")
        if not isinstance(data, dict):
            continue
        if tool == "get_vehicle_history":
            eq_id = data.get("vehicle_id") or data.get("equipment_id") or (data.get("vehicle") or {}).get("vehicle_id", "?")
            vehicle = data.get("vehicle") or {}
            eq_name = f"{vehicle.get('brand', '')} {vehicle.get('model', '')}".strip() or eq_id
            events = data.get("interventions") or data.get("history") or []
            lines = [f"**Historique de `{eq_id}` ({eq_name})** — {len(events)} intervention(s) *(données fictives MCP)* :"]
            for ev in events[:10]:
                lines.append(f"- `{ev.get('event_id', '')}` ({str(ev.get('occurred_at', ''))[:10]}) [{ev.get('severity', 'info')}] : {ev.get('summary', '')}")
            if not events:
                lines.append("- Aucune intervention enregistrée.")
            sections.append("\n".join(lines))
        elif tool == "get_open_repair_orders":
            orders = data.get("orders") or data.get("tickets") or []
            lines = [f"**Ordres de réparation ouverts ({len(orders)})** *(données fictives MCP)* :"]
            for t in orders[:15]:
                oid = t.get("order_id") or t.get("ticket_id")
                vid = t.get("vehicle_id") or t.get("equipment_id")
                lines.append(
                    f"- **{oid}** (`{vid}`, priorité `{t.get('priority')}`, "
                    f"statut `{t.get('status')}`) : {t.get('title')}"
                )
            if not orders:
                lines.append("- Aucun ordre de réparation ouvert actuellement.")
            sections.append("\n".join(lines))
        elif tool == "prepare_repair_order":
            sections.append(
                f"**Brouillon d'ordre de réparation préparé : `{data.get('draft_id')}`** *(statut `{data.get('status')}` — validation humaine requise, aucune création réelle)* :\n"
                f"- **Véhicule :** `{data.get('vehicle_id')}`\n"
                f"- **Titre :** {data.get('title')}\n"
                f"- **Priorité :** `{data.get('priority')}`\n"
                f"- **Clé d'idempotence :** `{data.get('idempotency_key', '-')}`"
            )
    return "\n\n".join(sections) if sections else "Résultat MCP disponible dans la trace d'exécution."


class AgentRuntime:
    def __init__(self, settings: Settings, retriever: "Retriever | None" = None,
                 generator: "ResponseGenerator | None" = None):
        self.settings = settings
        self.retriever = retriever or Retriever(settings)
        self.generator = generator or ResponseGenerator(settings)

    def close(self) -> None:
        self.retriever.close()


def _step(state: AgentState, message: str) -> list[str]:
    steps = list(state.get("steps", []))
    steps.append(message)
    return steps


def analyze_question(state: AgentState, runtime: AgentRuntime) -> dict[str, Any]:
    question = (state.get("question") or "").strip()
    visual_query = (state.get("visual_query") or "").strip() or None
    user_images = state.get("user_images")
    lowered = question.lower()
    steps = _step(state, "analyse de la question")

    clarification = _clarification_for(question, user_images)
    ambiguous = len(question) < 8 or any(re.search(p, lowered) for p in AMBIGUOUS_PATTERNS)
    if clarification is not None:
        kind, question_text = clarification
        steps.append(f"clarification ciblée ({kind})")
        return {
            "question": question,
            "visual_query": visual_query,
            "needs_clarification": True,
            "clarification_question": question_text,
            "status": "needs_clarification",
            "answer": GeneratedAnswer(
                status=AnswerStatus.NEEDS_CLARIFICATION,
                answer="Une précision est nécessaire avant de répondre.",
                clarification_question=question_text,
                uncertainties=[f"Clarification requise : {kind}."],
                proposed_action=f"clarify_{kind}",
            ),
            "steps": steps,
        }
    if ambiguous:
        steps.append("question ambiguë : clarification demandée")
        return {
            "question": question,
            "visual_query": visual_query,
            "needs_clarification": True,
            "clarification_question": "Pouvez-vous préciser le document, la page, le composant ou le code défaut concerné ?",
            "status": "needs_clarification",
            "answer": GeneratedAnswer(
                status=AnswerStatus.NEEDS_CLARIFICATION,
                answer="La question est trop ambiguë pour être documentaire.",
                clarification_question="Pouvez-vous préciser le document, la page, le composant ou le code défaut concerné ?",
                uncertainties=["Clarification requise avant recherche."],
                proposed_action="clarify_ambiguous",
            ),
            "steps": steps,
        }
    return {
        "question": question,
        "visual_query": visual_query,
        "needs_clarification": False,
        "steps": steps,
        "attempts": int(state.get("attempts", 0)),
    }


def plan_mcp_tools(state: AgentState, runtime: AgentRuntime) -> dict[str, Any]:
    question = state.get("question") or ""
    roles = state.get("user_roles") or []
    planned = agent_tools.plan_tools(question, roles, runtime.settings)
    step = f"planification outils MCP : {len(planned)} appel(s)"
    if planned:
        step += " (" + ", ".join(t.get("name", "?") for t in planned) + ")"
    return {
        "planned_tools": planned,
        "tool_results": list(state.get("tool_results") or []),
        "steps": _step(state, step),
    }


def execute_mcp_tools(state: AgentState, runtime: AgentRuntime) -> dict[str, Any]:
    if _global_timeout_exceeded(state, runtime):
        return _timeout_answer(state, "exécution outils MCP")
    t0 = time.perf_counter()
    planned = list(state.get("planned_tools") or [])
    # Compteur MCP : borne dure à mcp_max_tool_calls (déjà côté planification,
    # revérifié ici pour les états reconstruits).
    max_calls = min(
        MAX_MCP_CALLS,
        max(0, int(getattr(runtime.settings, "mcp_max_tool_calls", MAX_MCP_CALLS))),
    )
    already = int(state.get("mcp_calls") or 0)
    planned = planned[: max(0, max_calls - already)]
    if state.get("planned_tools") and not planned:
        message = f"Limite MCP atteinte ({MAX_MCP_CALLS} appels maximum); aucune action supplémentaire n'a été exécutée."
        return {
            "mcp_calls": already,
            "tool_results": list(state.get("tool_results") or []),
            "status": "insufficient_evidence",
            "answer": GeneratedAnswer(
                status=AnswerStatus.INSUFFICIENT_EVIDENCE,
                answer=message,
                uncertainties=[message],
                proposed_action="retry_or_clarify",
            ),
            "steps": _step(state, message),
        }
    results = agent_tools.execute_tools(
        planned,
        runtime.settings,
        actor=state.get("actor") or "agent",
        roles=state.get("user_roles") or [],
    )
    mcp_calls = already + len(results)
    # Réponses MCP suspectes : jamais de réponse directe sans passage par le LLM.
    mcp_injection = any(r.get("injection_suspected") for r in results)
    elapsed = (time.perf_counter() - t0) * 1000.0
    ok = sum(1 for r in results if r.get("ok"))
    steps = _step(state, f"exécution outils MCP : {ok}/{len(results)} succès ({elapsed:.0f} ms)")
    if mcp_injection:
        steps.append("réponse MCP suspectée d'injection : traitée comme donnée")
    timings = _timings(state, "tools_ms", elapsed)

    if (getattr(runtime.settings, "fast_mcp_direct_answer", True)
            and not mcp_injection
            and _is_pure_operational_query(state, results)):
        text = _format_mcp_answer(results)
        steps.append("réponse opérationnelle directe MCP (sans appel LLM)")
        proposed = "create_repair_order" if any(
            r.get("tool") == "prepare_repair_order" and r.get("ok") for r in results
        ) else None
        return {
            "tool_results": results,
            "mcp_calls": mcp_calls,
            "mcp_only": True,
            "status": "answered",
            "answer": GeneratedAnswer(
                status=AnswerStatus.ANSWERED,
                answer=text,
                citations=[],
                uncertainties=["Réponse construite directement depuis les données opérationnelles simulées (MCP)."],
                proposed_action=proposed,
            ),
            "timings_ms": timings,
            "steps": steps,
        }

    return {
        "tool_results": results,
        "mcp_calls": mcp_calls,
        "mcp_only": False,
        "timings_ms": timings,
        "steps": steps,
        "injection_suspected": mcp_injection or bool(state.get("injection_suspected")),
    }


def rewrite_query(state: AgentState, runtime: AgentRuntime) -> dict[str, Any]:
    """Boucle contrôlée (1 réécriture max) pour enrichir une requête sans preuve."""
    orig = (state.get("question") or "").strip()
    q_low = orig.lower()
    hints: list[str] = []
    if any(w in q_low for w in ("phare", "projecteur", "xenon", "xénon", "led", "ballast", "ampoule", "eclairage", "éclairage", "feu")):
        hints.append("phare projecteur xénon ballast LED éclairage faisceau lumineux")
    if any(w in q_low for w in ("sonde", "lambda", "capteur", "abs", "oscillogramme")):
        hints.append("sonde lambda capteur ABS oscillogramme mesure multimètre")
    if any(w in q_low for w in ("clim", "compresseur", "frigorifique", "refrigerant", "réfrigérant", "r134a", "r1234yf")):
        hints.append("climatisation compresseur frigorigène R-134a R-1234yf condenseur évaporateur")
    if any(w in q_low for w in ("echappement", "échappement", "fap", "catalyseur", "scr", "adblue", "egr")):
        hints.append("échappement FAP catalyseur SCR AdBlue post-traitement")
    if any(w in q_low for w in ("refroidissement", "radiateur", "thermostat", "purge")):
        hints.append("refroidissement moteur radiateur thermostat liquide de refroidissement")
    if any(w in q_low for w in ("frein", "disque", "plaquette", "plaquettes", "étrier", "etrie")):
        hints.append("freinage disque de frein plaquettes étrier liquide de frein")
    if any(w in q_low for w in ("faisceau", "fusible", "boîtier", "boitier", "connecteur", "calculateur", "schéma", "schema", "hdi", "molex", "relais")):
        hints.append("faisceau électrique fusible boîtier connecteur calculateur schéma câblage")
    if any(w in q_low for w in ("voyant", "alerte", "alarme", "defaut", "défaut", "panne", "symptôme", "symptome", "diagnostic", "dtc")):
        hints.append("voyant alerte défaut diagnostic code défaut DTC panne")
    if any(w in q_low for w in ("ticket", "intervention", "incident", "historique", "vehicule", "véhicule", "reparation", "réparation")):
        hints.append("ticket intervention véhicule historique ordre de réparation")
    rewritten = f"{orig} {' '.join(hints)}".strip() if hints else f"{orig} documentation technique automobile diagnostic maintenance"
    return {
        "rewritten_question": rewritten,
        "steps": _step(state, f"réécriture contrôlée de requête (tentative {int(state.get('attempts', 0)) + 1})"),
    }


def retrieve_evidence(state: AgentState, runtime: AgentRuntime) -> dict[str, Any]:
    if _global_timeout_exceeded(state, runtime):
        return _timeout_answer(state, "recherche")
    t0 = time.perf_counter()
    attempts = int(state.get("attempts", 0)) + 1
    question = state.get("rewritten_question") or state.get("question") or ""
    visual_query = state.get("visual_query")
    roles = state.get("user_roles") or []
    try:
        result = runtime.retriever.hybrid_search(question, visual_query=visual_query, roles=roles)
    except RetrievalError as exc:
        elapsed = (time.perf_counter() - t0) * 1000.0
        return {"status": "error", "error": str(exc), "attempts": attempts,
                "timings_ms": _timings(state, "retrieval_ms", elapsed),
                "steps": _step(state, f"recherche multimodale échouée : {exc}")}
    elapsed = (time.perf_counter() - t0) * 1000.0
    timings = _timings(state, "retrieval_ms", elapsed)
    steps = _step(
        state,
        f"recherche multimodale (tentative {attempts}) : {len(result.selected)} preuves, {len(result.images)} images ({elapsed:.0f} ms)",
    )
    if not result.selected:
        if agent_tools.has_successful_tools(state.get("tool_results")):
            steps.append("aucune preuve documentaire, mais des données MCP sont disponibles")
            return {"retrieval": result, "selected": [], "images": [], "attempts": attempts,
                    "timings_ms": timings, "status": "retrieved", "steps": steps}
        # Hors-sujet rapide : si le score max est quasi nul, on évite le LLM.
        pool = list(getattr(result, "text_candidates", None) or []) + list(getattr(result, "image_candidates", None) or [])

        def _cand_score(c: Any) -> float:
            for attr in ("rerank_score", "text_score", "image_score", "rrf_score"):
                val = getattr(c, attr, None)
                if val is not None:
                    return float(val)
            return 0.0

        max_score = max((_cand_score(c) for c in pool), default=0.0)
        if pool and max_score < 0.01 and not state.get("user_images"):
            return {
                "retrieval": result, "selected": [], "images": [], "attempts": attempts,
                "timings_ms": timings, "status": "insufficient_evidence",
                "answer": GeneratedAnswer(
                    status=AnswerStatus.INSUFFICIENT_EVIDENCE,
                    answer="Aucun document du corpus ne traite ce sujet.",
                    uncertainties=["Aucune correspondance trouvée dans les documents automobiles autorisés."],
                ),
                "steps": steps,
            }
        # Boucle contrôlée : autorise au plus 1 réécriture si aucune preuve trouvée au 1er essai.
        if (
            getattr(runtime.settings, "controlled_rewrite_enabled", True)
            and attempts < 2
            and not state.get("user_images")
            and not state.get("rewritten_question")
        ):
            return {"retrieval": result, "selected": [], "images": [], "attempts": attempts,
                    "timings_ms": timings, "status": "needs_rewrite", "steps": steps}
        return {
            "retrieval": result,
            "selected": [],
            "images": [],
            "attempts": attempts,
            "timings_ms": timings,
            "status": "insufficient_evidence",
            "answer": GeneratedAnswer(
                status=AnswerStatus.INSUFFICIENT_EVIDENCE,
                answer="Aucune preuve pertinente n'a été trouvée dans les documents automobiles autorisés.",
                uncertainties=["Le corpus ne contient pas d'information suffisante pour répondre."],
            ),
            "steps": steps,
        }
    return {"retrieval": result, "selected": result.selected, "images": result.images,
            "attempts": attempts, "timings_ms": timings, "status": "retrieved", "steps": steps}


def select_evidence(state: AgentState, runtime: AgentRuntime) -> dict[str, Any]:
    selected = list(state.get("selected") or [])
    # Anti-injection sur les passages de documents et l'OCR : une preuve
    # contenant des instructions hostiles est écartée avant le LLM.
    clean, injected = [], 0
    for c in selected:
        if contains_injection(getattr(c, "content", "") or ""):
            injected += 1
            continue
        clean.append(c)
    selected = clean
    images = [c for c in selected if enum_value(c.type) == "image"]
    texts = [c for c in selected if enum_value(c.type) != "image"]
    # Déduplique et borne le contexte.
    seen = set()
    deduped = []
    for c in texts + images:
        if c.evidence_id in seen:
            continue
        seen.add(c.evidence_id)
        deduped.append(c)
    steps = _step(state, f"sélection des preuves : {len(deduped)} éléments retenus")
    extra = {"injection_filtered": int(state.get("injection_filtered") or 0) + injected}
    if injected:
        steps.append(f"{injected} preuve(s) écartée(s) : injection suspectée dans le contenu")
        extra["injection_suspected"] = True
    if not deduped:
        if agent_tools.has_successful_tools(state.get("tool_results")):
            return {"selected": [], "images": [], "status": "evidence_selected",
                    "steps": steps, **extra}
        return {"selected": [], "images": [], "status": "insufficient_evidence",
                "steps": steps, **extra,
                "answer": GeneratedAnswer(status=AnswerStatus.INSUFFICIENT_EVIDENCE,
                                          answer="Aucune preuve exploitable après sélection.",
                                          uncertainties=["Sélection de preuves vide."])}
    return {"selected": deduped, "images": [c for c in deduped if enum_value(c.type) == "image"],
            "status": "evidence_selected", "steps": steps, **extra}


def generate_answer(state: AgentState, runtime: AgentRuntime) -> dict[str, Any]:
    if _global_timeout_exceeded(state, runtime):
        return _timeout_answer(state, "génération")
    max_llm = min(
        MAX_LLM_CALLS,
        max(0, int(getattr(runtime.settings, "agent_max_llm_calls", MAX_LLM_CALLS))),
    )
    llm_calls = int(state.get("llm_calls") or 0)
    if llm_calls >= max_llm:
        message = (
            f"Limite de {MAX_LLM_CALLS} appels modèle atteinte; "
            "réponse de repli : aucune réponse supplémentaire n'a été générée."
        )
        steps = _step(state, message)
        return {
            "status": "insufficient_evidence",
            "llm_calls": llm_calls,
            "answer": GeneratedAnswer(
                status=AnswerStatus.INSUFFICIENT_EVIDENCE,
                answer=message,
                uncertainties=[message],
                proposed_action="retry_or_clarify",
            ),
            "steps": steps,
        }
    t0 = time.perf_counter()
    question = state.get("question") or ""
    selected = list(state.get("selected") or [])
    operational_context = ""
    if agent_tools.has_successful_tools(state.get("tool_results")):
        operational_context = agent_tools.tool_context_text(
            state.get("tool_results"),
            max_chars=runtime.settings.max_operational_context_chars,
        )
    user_images = state.get("user_images")
    if not selected and not operational_context and not user_images:
        return {"status": "insufficient_evidence", "steps": _step(state, "génération ignorée : aucune preuve")}
    attempted_calls = llm_calls + 1
    try:
        prefer_vision = bool(state.get("vision_mode")) or bool((state.get("visual_query") or "").strip())
        try:
            from langsmith import traceable

            @traceable(
                name="response_generator.generate",
                run_type="llm",
                tags=[f"agent:{'vision' if prefer_vision else 'documentaire'}"],
            )
            def traced_generate(question, candidates, context, vision, images):
                return runtime.generator.generate(
                    question,
                    candidates,
                    operational_context=context,
                    prefer_vision=vision,
                    user_images=images,
                )

            answer = traced_generate(
                question,
                selected,
                context=operational_context or None,
                vision=prefer_vision,
                images=user_images,
            )
        except ImportError:
            answer = runtime.generator.generate(
                question,
                selected,
                operational_context=operational_context or None,
                prefer_vision=prefer_vision,
                user_images=user_images,
            )
    except Exception as exc:
        elapsed = (time.perf_counter() - t0) * 1000.0
        logger.warning("Erreur de génération : %s", exc)
        return {"status": "error", "error": str(exc),
                "answer": GeneratedAnswer(status=AnswerStatus.ERROR, answer="Erreur de génération.",
                                          uncertainties=[str(exc)]),
                "llm_calls": attempted_calls,
                "timings_ms": _timings(state, "generation_ms", elapsed),
                "steps": _step(state, f"génération échouée : {exc}")}
    elapsed = (time.perf_counter() - t0) * 1000.0
    steps = _step(state, f"génération terminée : {enum_value(answer.status)} ({elapsed:.0f} ms)")
    return {"answer": answer, "status": enum_value(answer.status), "llm_calls": attempted_calls,
            "timings_ms": _timings(state, "generation_ms", elapsed), "steps": steps}


def verify_answer(state: AgentState, runtime: AgentRuntime) -> dict[str, Any]:
    answer = state.get("answer")
    selected = state.get("selected") or []
    steps = list(state.get("steps", []))
    if answer is None:
        return {"status": "error", "error": "Réponse absente", "steps": _step(state, "vérification : réponse absente")}

    allowed_refs = {f"{c.document_id}:p{c.page}:{c.evidence_id}" for c in selected}
    valid_citations = [c for c in answer.citations if c.ref in allowed_refs]
    invalid_count = len(answer.citations) - len(valid_citations)
    if invalid_count:
        answer.uncertainties.append(f"{invalid_count} citation(s) invalide(s) écartée(s) lors de la vérification.")

    # Validation sémantique : le passage cité doit soutenir l'affirmation.
    if valid_citations and enum_value(answer.status) == AnswerStatus.ANSWERED.value:
        from src.retrieval.citation_validation import validate_citation_support
        report = validate_citation_support(
            state.get("question") or "", answer.answer or "",
            valid_citations, selected, runtime.settings,
        )
        if report.dropped:
            answer.uncertainties.append(
                f"Validation sémantique des citations : {len(report.kept)}/{report.checked} "
                f"confirmée(s) (seuil {report.threshold}) ; "
                f"{len(report.dropped)} retirée(s) faute de soutien suffisant."
            )
        answer.citations = report.kept
        valid_citations = report.kept
    if enum_value(answer.status) == AnswerStatus.INSUFFICIENT_EVIDENCE.value and valid_citations:
        text = (answer.answer or "").strip()
        if len(text) >= 30 and not text.lower().startswith(("aucune", "je ne", "insufficient")):
            answer.status = AnswerStatus.ANSWERED
            # Supprimer silencieusement la question de clarification superflue.
            answer.clarification_question = None
            answer.uncertainties.append("Statut relevé à answered : la réponse s'appuie sur des citations valides.")
    tool_context = agent_tools.has_successful_tools(state.get("tool_results"))
    if answer.status == AnswerStatus.ANSWERED and not valid_citations:
        if tool_context:
            answer.uncertainties.append("Réponse fondée sur des données opérationnelles simulées (MCP) ; aucune citation documentaire.")
        elif state.get("user_images"):
            answer.uncertainties.append("Réponse fondée sur l'image fournie ; aucune citation documentaire n'a été associée.")
        else:
            answer.status = AnswerStatus.INSUFFICIENT_EVIDENCE
            answer.uncertainties.append("La réponse affirmative n'a pas pu être reliée à une preuve valide.")

    if state.get("injection_suspected") or state.get("injection_filtered"):
        answer.uncertainties.append(
            "Injection suspectée dans des données non fiables (document, OCR ou MCP) : traitée comme donnée, jamais comme instruction."
        )

    # Garde-fous code : dangers automobiles, formulations interdites, confiance.
    answer = enforce_answer_safety(answer, selected)

    status = answer.status.value if hasattr(answer.status, "value") else str(answer.status)
    # proposed_action : ordre de réparation proposé si un brouillon MCP a réussi.
    if answer.proposed_action is None and agent_tools.has_successful_tools(state.get("tool_results")):
        if any(r.get("tool") == "prepare_repair_order" and r.get("ok") for r in state.get("tool_results") or []):
            answer.proposed_action = "create_repair_order"
    steps.append(f"vérification : {status}, {len(valid_citations)} citation(s) valide(s)")
    return {"answer": answer, "status": status, "steps": steps}


def _insufficient_agent_answer(message: str) -> dict[str, Any]:
    return {
        "status": "insufficient_evidence",
        "answer": GeneratedAnswer(
            status=AnswerStatus.INSUFFICIENT_EVIDENCE,
            answer=message,
            uncertainties=[message],
        ),
    }


def agent_maintenance(state: AgentState, runtime: AgentRuntime) -> dict[str, Any]:
    """Run only the existing RBAC-protected MCP planner and read/draft tools."""
    if _global_timeout_exceeded(state, runtime):
        return _timeout_answer(state, "agent maintenance")

    working = dict(state)
    working.update(plan_mcp_tools(working, runtime))
    planned = list(working.get("planned_tools") or [])
    if not planned:
        message = "Aucun outil MCP autorisé ou pertinent; aucune action de maintenance n'a été exécutée."
        return {
            **_insufficient_agent_answer(message),
            "steps": _step(state, message),
        }

    result = execute_mcp_tools(working, runtime)
    working.update(result)
    successful = agent_tools.has_successful_tools(working.get("tool_results"))
    has_later_agent = int(state.get("agent_index", 0)) + 1 < len(
        state.get("selected_agents") or []
    )
    if not successful or (
        working.get("injection_suspected") and not has_later_agent
    ):
        message = (
            "Les données MCP sont indisponibles ou suspectes; aucune action n'a été effectuée."
            if working.get("injection_suspected")
            else "La demande de maintenance n'a pas pu être traitée par les outils MCP."
        )
        working.update(_insufficient_agent_answer(message))
        working["steps"] = _step(working, message)
    return working


def agent_documentaire(state: AgentState, runtime: AgentRuntime) -> dict[str, Any]:
    """Retrieve and select citable automotive evidence, then answer if vision is not next."""
    if _global_timeout_exceeded(state, runtime):
        return _timeout_answer(state, "agent documentaire")

    working = dict(state)
    working.update(retrieve_evidence(working, runtime))
    for _ in range(2):
        if working.get("status") != "needs_rewrite":
            break
        working.update(rewrite_query(working, runtime))
        working.update(retrieve_evidence(working, runtime))

    if working.get("status") != "retrieved":
        if "agent_vision" in (state.get("selected_agents") or []):
            if working.get("status") == "error":
                working["status"] = "running"
                working["error"] = None
            return working
        if working.get("answer") is None:
            return {
                **working,
                **_insufficient_agent_answer(
                    "Aucune preuve documentaire exploitable n'a été trouvée."
                ),
            }
        return working

    working.update(select_evidence(working, runtime))
    if "agent_vision" in (state.get("selected_agents") or []):
        return working
    working.update(generate_answer(working, runtime))
    return working


def agent_vision(state: AgentState, runtime: AgentRuntime) -> dict[str, Any]:
    """Use the existing image-capable response pipeline, falling back to retrieved OCR text."""
    if _global_timeout_exceeded(state, runtime):
        return _timeout_answer(state, "agent vision")

    working = dict(state)
    if not working.get("selected"):
        working.update(retrieve_evidence(working, runtime))
        if working.get("status") == "needs_rewrite":
            working.update(rewrite_query(working, runtime))
            working.update(retrieve_evidence(working, runtime))
        if working.get("status") == "retrieved":
            working.update(select_evidence(working, runtime))

    if not working.get("user_images"):
        working["selected"] = [
            candidate
            for candidate in working.get("selected") or []
            if enum_value(candidate.type) != "image"
        ]
        working["images"] = []
        working["steps"] = _step(
            working,
            "aucune image fournie : utilisation des preuves OCR/texte disponibles",
        )
    working["vision_mode"] = True
    generated = generate_answer(working, runtime)
    working.update(generated)
    if working.get("answer") is None:
        message = (
            "Aucune image ni preuve OCR/texte exploitable n'est disponible pour l'analyse visuelle."
        )
        working.update(_insufficient_agent_answer(message))
        working["error"] = None
    return working
