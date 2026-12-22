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

logger = logging.getLogger(__name__)

AMBIGUOUS_PATTERNS = [
    r"^(ça|cela|ceci|ça va|ok|bonjour|salut)\b",
    r"\b(truc|machin|bidule|problème|souci|panne)\b",
]
_DOC_MIXED_RE = re.compile(
    r"\b(manuel|proc[ée]dure|sch[ée]ma|figure|que signifie|signification|comment v[ée]rifier|tableau|page|selon le|"
    r"guide|documentation|diagnostic|sympt[oô]me|phare|projecteur|sonde|capteur|compresseur|[ée]chappement|"
    r"faisceau|frein|radiateur|calculateur)\b",
    re.IGNORECASE,
)


def _timings(state: AgentState, key: str, elapsed_ms: float) -> dict[str, float]:
    timings = dict(state.get("timings_ms") or {})
    timings[key] = round(timings.get(key, 0.0) + elapsed_ms, 1)
    return timings


def _is_pure_operational_query(state: AgentState, tool_results: list[dict[str, Any]]) -> bool:
    if not agent_tools.has_successful_tools(tool_results):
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
    lowered = question.lower()
    ambiguous = len(question) < 8 or any(re.search(p, lowered) for p in AMBIGUOUS_PATTERNS)
    steps = _step(state, "analyse de la question")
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
    t0 = time.perf_counter()
    planned = list(state.get("planned_tools") or [])
    results = agent_tools.execute_tools(
        planned,
        runtime.settings,
        actor=state.get("actor") or "agent",
        roles=state.get("user_roles") or [],
    )
    elapsed = (time.perf_counter() - t0) * 1000.0
    ok = sum(1 for r in results if r.get("ok"))
    steps = _step(state, f"exécution outils MCP : {ok}/{len(results)} succès ({elapsed:.0f} ms)")
    timings = _timings(state, "tools_ms", elapsed)

    if getattr(runtime.settings, "fast_mcp_direct_answer", True) and _is_pure_operational_query(state, results):
        text = _format_mcp_answer(results)
        steps.append("réponse opérationnelle directe MCP (sans appel LLM)")
        return {
            "tool_results": results,
            "mcp_only": True,
            "status": "answered",
            "answer": GeneratedAnswer(
                status=AnswerStatus.ANSWERED,
                answer=text,
                citations=[],
                uncertainties=["Réponse construite directement depuis les données opérationnelles simulées (MCP)."],
            ),
            "timings_ms": timings,
            "steps": steps,
        }

    return {
        "tool_results": results,
        "mcp_only": False,
        "timings_ms": timings,
        "steps": steps,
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
    if not deduped:
        if agent_tools.has_successful_tools(state.get("tool_results")):
            return {"selected": [], "images": [], "status": "evidence_selected", "steps": steps}
        return {"selected": [], "images": [], "status": "insufficient_evidence",
                "steps": steps,
                "answer": GeneratedAnswer(status=AnswerStatus.INSUFFICIENT_EVIDENCE,
                                          answer="Aucune preuve exploitable après sélection.",
                                          uncertainties=["Sélection de preuves vide."])}
    return {"selected": deduped, "images": [c for c in deduped if enum_value(c.type) == "image"],
            "status": "evidence_selected", "steps": steps}


def generate_answer(state: AgentState, runtime: AgentRuntime) -> dict[str, Any]:
    t0 = time.perf_counter()
    question = state.get("question") or ""
    selected = list(state.get("selected") or [])
    operational_context = ""
    if agent_tools.has_successful_tools(state.get("tool_results")):
        operational_context = agent_tools.tool_context_text(
            state.get("tool_results"),
            max_chars=runtime.settings.max_operational_context_chars,
        )
    if not selected and not operational_context:
        return {"status": "insufficient_evidence", "steps": _step(state, "génération ignorée : aucune preuve")}
    try:
        prefer_vision = bool((state.get("visual_query") or "").strip())
        answer = runtime.generator.generate(
            question,
            selected,
            operational_context=operational_context or None,
            prefer_vision=prefer_vision,
            user_images=state.get("user_images"),
        )
    except Exception as exc:
        elapsed = (time.perf_counter() - t0) * 1000.0
        logger.warning("Erreur de génération : %s", exc)
        return {"status": "error", "error": str(exc),
                "answer": GeneratedAnswer(status=AnswerStatus.ERROR, answer="Erreur de génération.",
                                          uncertainties=[str(exc)]),
                "timings_ms": _timings(state, "generation_ms", elapsed),
                "steps": _step(state, f"génération échouée : {exc}")}
    elapsed = (time.perf_counter() - t0) * 1000.0
    steps = _step(state, f"génération terminée : {enum_value(answer.status)} ({elapsed:.0f} ms)")
    return {"answer": answer, "status": enum_value(answer.status), "timings_ms": _timings(state, "generation_ms", elapsed), "steps": steps}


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
    answer.citations = valid_citations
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
        else:
            answer.status = AnswerStatus.INSUFFICIENT_EVIDENCE
            answer.uncertainties.append("La réponse affirmative n'a pas pu être reliée à une preuve valide.")

    status = answer.status.value if hasattr(answer.status, "value") else str(answer.status)
    steps.append(f"vérification : {status}, {len(valid_citations)} citation(s) valide(s)")
    return {"answer": answer, "status": status, "steps": steps}
