"""Orchestration agentique MaintiDoc basée sur LangChain & LangGraph.

Workflow complet :
1. Réception de la question utilisateur
2. Analyse de l'intention et du type de demande (5 routes : manual_question,
   equipment_history, open_tickets, ticket_preparation, ambiguous)
3. Transitions conditionnelles vers la recherche documentaire hybride ou MCP
4. Boucle contrôlée de réécriture de requête si le score RRF/recouvrement est faible
5. Limite stricte du nombre d'appels d'outils (max_tool_calls)
6. Construction du contexte, génération LLM, validation structurelle des citations
7. Abstention explicite si les preuves sont insuffisantes
8. Préparation de brouillon de ticket SANS création automatique (validation humaine exigée)
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Literal, TypedDict

from langchain_core.messages import HumanMessage, AIMessage
from langgraph.graph import END, START, StateGraph

from config.logging_config import get_logger
from src.embeddings.text_embedder import normalize_text, tokenize
from src.mcp.server import compute_idempotency_key
from src.retrieval.citations import validate_citations
from src.retrieval.hybrid_search import build_context
from src.retrieval.reranker import LexicalReranker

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
EQUIPMENT_REGEX = re.compile(r"\b(SAN-LAB-\d{4}|SAN[-_ ]?LAB[-_ ]?\d{4})\b", re.IGNORECASE)
ALARM_REGEX = re.compile(r"\b(AL-0[0-4]|PROC-SAN-\d+|DIAG-FC-\d+|DISC-\d+|INC-\d+|FIG-0[1-5])\b", re.IGNORECASE)


def extract_equipment_id(query: str, default: str = "") -> str:
    m = EQUIPMENT_REGEX.search(query or "")
    if not m:
        return default
    raw = re.sub(r"[\s_]+", "-", m.group(1).upper())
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

    # 3. Historique d'un équipement (MCP)
    history_patterns = [
        r"\bhistorique\b.*\b(equipement|baie|san|interventions?|incidents?|maintenance)\b",
        r"\binterventions?\s+(precedentes?|passees?|anterieures?)\b",
        r"\bhistorique\s+de\s+san\b",
        r"\bhistorique\b.*\bsan[-_ ]?lab\b",
    ]
    if any(re.search(p, q) for p in history_patterns):
        return "equipment_history", "Demande d'historique équipement via MCP détectée."

    # 4. Ambiguïté manifeste : mot isolé générique sans contexte technique
    vague_only = {"aide", "bonjour", "salut", "probleme", "erreur", "panne", "san", "maintenance", "ticket"}
    if len(tokens) <= 2 and set(tokens).issubset(vague_only):
        return "ambiguous", "Intention ambiguë : plusieurs actions possibles."

    # 5. Par défaut : question sur le corpus documentaire (droit marocain)
    return "manual_question", "Question documentaire sur le corpus juridique marocain."


def parse_ticket_draft_from_query(query: str) -> dict:
    """Extrait un brouillon structuré de ticket depuis une demande en langage naturel."""
    q_norm = normalize_text(query)
    eq_id = extract_equipment_id(query, default="SAN-LAB-2000")

    # Priorité
    priority = "medium"
    if any(w in q_norm for w in ("critique", "critical", "urgence", "rouge", "al-03", "indisponible")):
        priority = "critical" if "critique" in q_norm or "critical" in q_norm else "high"
    elif any(w in q_norm for w in ("haute", "high", "elevee", "al-02", "b03")):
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


# -- Construction du graphe LangGraph -----------------------------------------
def build_maintidoc_graph(indexing_service, hybrid_searcher, llm, mcp_client, settings):
    reranker = LexicalReranker()

    def _resolve_image_file(path_value: str) -> str:
        """Retrouve un fichier image même si le manifeste contient un chemin d'un autre hôte."""
        if not path_value:
            return ""
        direct = Path(path_value)
        if direct.exists():
            return str(direct)
        norm = str(path_value).replace("\\", "/")
        marker = "/data/processed/"
        if marker in norm:
            suffix = norm.split(marker, 1)[1]
            candidate = Path(settings.processed_dir) / suffix
            if candidate.exists():
                return str(candidate)
        name = Path(norm).name
        roots = [
            Path(settings.processed_dir),
            Path(getattr(settings, "storage_dir", settings.project_root / "storage")),
            Path(getattr(settings, "images_dir", settings.project_root / "storage" / "images")),
        ]
        for root in roots:
            try:
                if root.exists():
                    matches = list(root.rglob(name))
                    if matches:
                        return str(matches[0])
            except Exception:
                continue
        return ""

    def analyze_intent_node(state: MaintiDocState) -> dict:
        query = (state.get("query") or "").strip()
        intent, reason = classify_intent(query)
        eq_id = state.get("equipment_id") or extract_equipment_id(query, default="")
        trace = list(state.get("steps_trace") or [])
        trace.append(f"1. analyze_intent -> {intent} ({reason})")
        return {
            "intent": intent,
            "equipment_id": eq_id,
            "rewritten_query": query,
            "tool_calls_count": int(state.get("tool_calls_count") or 0),
            "max_tool_calls": int(state.get("max_tool_calls") or settings.max_tool_calls),
            "retrieval_attempts": 0,
            "steps_trace": trace,
            "messages": [HumanMessage(content=query)],
        }

    def clarify_node(state: MaintiDocState) -> dict:
        trace = list(state.get("steps_trace") or [])
        trace.append("2. clarify_request -> demande de précision à l'utilisateur")
        msg = (
            "Votre demande est ambiguë ou trop courte. Pouvez-vous préciser :\n"
            "- une **question juridique** (ex. *Quelle durée de conservation des documents prévoit la loi n° 43-05 ?*),\n"
            "- la **consultation de l'historique** d'un équipement (ex. *Historique de SAN-LAB-2000*),\n"
            "- la **liste des tickets ouverts** (ex. *Quels sont les tickets ouverts ?*),\n"
            "- ou la **préparation d'un ticket** (ex. *Préparer un ticket pour SAN-LAB-2000 : alerte AL-02 disque B03*)."
        )
        return {
            "status": "needs_clarification",
            "answer": msg,
            "citations": [],
            "citation_checks": [],
            "uncertainties": ["Intention ambiguë : aucune action exécutée sans clarification."],
            "steps_trace": trace,
            "messages": list(state.get("messages") or []) + [AIMessage(content=msg)],
        }

    def retrieve_manual_node(state: MaintiDocState) -> dict:
        trace = list(state.get("steps_trace") or [])
        calls = int(state.get("tool_calls_count") or 0)
        max_calls = int(state.get("max_tool_calls") or settings.max_tool_calls)
        attempts = int(state.get("retrieval_attempts") or 0)

        if calls >= max_calls:
            trace.append(f"retrieve_manual bloqué : limite d'appels atteinte ({calls}/{max_calls})")
            return {
                "error": f"Limite d'appels d'outils atteinte ({max_calls}).",
                "steps_trace": trace,
            }

        elements = indexing_service.load_all_cached_elements()
        if not elements:
            trace.append("retrieve_manual : aucun document indexé dans Qdrant")
            return {
                "evidence": [],
                "rrf_pages": [],
                "chosen_images": [],
                "tool_calls_count": calls + 1,
                "retrieval_attempts": attempts + 1,
                "steps_trace": trace,
            }

        q = state.get("rewritten_query") or state.get("query") or ""
        res = hybrid_searcher.search(q)
        top_pages = res["pages"][: settings.top_pages]
        evidence, chosen_imgs = build_context(
            top_pages, elements,
            max_images=settings.max_images_to_llm,
            max_chars=settings.max_context_chars,
        )
        reranked = reranker.rerank(q, evidence)
        img_paths = []
        for im in chosen_imgs:
            resolved = _resolve_image_file(getattr(im, "image_path", "") or "")
            if resolved:
                img_paths.append(resolved)
        trace.append(
            f"2.{attempts + 1} retrieve_manual (appel {calls + 1}/{max_calls}) -> "
            f"{len(reranked)} preuves sur pages {[p['page'] for p in top_pages]}"
        )
        return {
            "evidence": reranked,
            "chosen_images": img_paths,
            "rrf_pages": top_pages,
            "tool_calls_count": calls + 1,
            "retrieval_attempts": attempts + 1,
            "steps_trace": trace,
        }

    def rewrite_query_node(state: MaintiDocState) -> dict:
        """Boucle contrôlée (1 seule réécriture) : enrichit la requête avec synonymes juridiques."""
        orig = state.get("query") or ""
        synonyms = []
        qn = normalize_text(orig)
        if any(w in qn for w in ("loi", "article", "code", "droit", "juridique", "dahir", "decret", "constitution")):
            synonyms.append("texte juridique loi article code dahir décret disposition légale")
        if any(w in qn for w in ("travail", "contrat", "employeur", "salaire", "licenciement")):
            synonyms.append("code du travail contrat de travail durée du travail")
        if any(w in qn for w in ("famille", "mariage", "divorce", "succession", "heritier", "heredite")):
            synonyms.append("code de la famille mariage divorce succession héritier")
        if any(w in qn for w in ("immobilier", "foncier", "propriete", "bail", "expropriation")):
            synonyms.append("droit immobilier foncier propriété bail expropriation")
        if any(w in qn for w in ("ticket", "intervention", "incident", "historique")):
            synonyms.append("ticket maintenance incident intervention")
        expanded = (orig + " " + " ".join(synonyms)).strip() if synonyms else f"{orig} droit marocain texte juridique"
        trace = list(state.get("steps_trace") or [])
        trace.append(f"2.b rewrite_query (boucle contrôlée) -> '{expanded[:90]}'")
        return {"rewritten_query": expanded, "steps_trace": trace}

    def generate_manual_answer_node(state: MaintiDocState) -> dict:
        trace = list(state.get("steps_trace") or [])
        evidence = state.get("evidence") or []
        q = state.get("query") or ""

        if not evidence:
            msg = (
                "Abstention : aucun document indexé ou aucune preuve trouvée dans la base vectorielle Qdrant. "
                "Veuillez importer et indexer les PDF juridiques dans l'espace **Documents**."
            )
            trace.append("3. generate_manual_answer -> abstention (aucune preuve)")
            return {
                "status": "abstained",
                "answer": msg,
                "citations": [],
                "citation_checks": [],
                "uncertainties": ["Aucune preuve disponible dans Qdrant."],
                "steps_trace": trace,
            }

        # Vérification minimale de pertinence lexicale sur la QUESTION D'ORIGINE (abstention hors-sujet)
        q_tokens = set(tokenize(q))
        orig_overlap = max(
            (
                len(q_tokens & set(tokenize(e.get("content", "")))) / max(len(q_tokens), 1)
                for e in evidence if e.get("type") != "image"
            ),
            default=0.0,
        )
        legal_domain_hint = bool(
            re.search(
                r"\b(loi|article|code|droit|juridique|dahir|decret|constitution|marocain|marocaine|"
                r"contrat|travail|famille|mariage|divorce|immobilier|foncier|expropriation|blanchiment|"
                r"notaire|notariat|successsion|heritage)\b",
                q,
            )
        ) or bool(
            q_tokens & {"loi", "article", "droit", "juridique", "dahir", "decret", "constitution",
                        "contrat", "travail", "famille", "mariage", "immobilier", "foncier",
                        "expropriation", "blanchiment", "notaire", "successsion", "heritage",
                        "texte", "disposition", "legal", "penal", "procedure", "tableau"}
        )
        if orig_overlap < 0.15 and not legal_domain_hint:
            msg = (
                "Abstention : les preuves extraites des documents juridiques indexés ne soutiennent pas cette demande "
                "(sujet absent du corpus ou preuves insuffisantes)."
            )
            trace.append(f"3. generate_manual_answer -> abstention hors-périmètre (orig_overlap={orig_overlap:.2f})")
            return {
                "status": "abstained",
                "answer": msg,
                "citations": [],
                "citation_checks": [],
                "uncertainties": ["Preuves insuffisantes dans le corpus juridique pour répondre sans inventer."],
                "steps_trace": trace,
            }

        try:
            llm_out = llm.generate(q, evidence, images=state.get("chosen_images") or None)
        except Exception as exc:
            logger.error("Erreur génération LLM : %s", exc)
            trace.append(f"3. generate_manual_answer -> erreur LLM ({exc})")
            return {
                "status": "error",
                "error": f"Erreur lors de l'appel au modèle : {exc}",
                "answer": "Une erreur est survenue pendant la génération de la réponse.",
                "citations": [],
                "citation_checks": [],
                "uncertainties": [str(exc)],
                "steps_trace": trace,
            }

        trace.append(f"3. generate_manual_answer ({ getattr(llm, 'name', 'llm') }) -> status={llm_out.get('status')}")
        return {"raw_llm_output": llm_out, "steps_trace": trace}

    def validate_citations_node(state: MaintiDocState) -> dict:
        trace = list(state.get("steps_trace") or [])
        if state.get("status") in ("abstained", "error"):
            return {"steps_trace": trace}

        raw = state.get("raw_llm_output") or {}
        evidence = state.get("evidence") or []
        raw_citations = raw.get("citations") or []
        checks = validate_citations(raw_citations, evidence)
        valid_cits = [c["citation"] for c in checks if c["valid"]]
        invalid_cits = [c for c in checks if not c["valid"]]

        uncertainties = list(raw.get("uncertainties") or [])
        if invalid_cits:
            uncertainties.append(
                f"{len(invalid_cits)} citation(s) rejetée(s) car absente(s) des preuves fournies."
            )

        status = raw.get("status") or "answered"
        answer = (raw.get("answer") or "").strip()
        if status == "answered" and not valid_cits:
            status = "abstained"
            uncertainties.append("Aucune citation valide ne soutient la réponse : abstention de sécurité.")
            answer = (
                "Abstention : aucune citation vérifiable des documents juridiques n'a pu être validée pour cette réponse.\n\n"
                f"Éléments bruts non confirmés : {answer}"
            )

        trace.append(f"4. validate_citations -> {len(valid_cits)} valide(s), {len(invalid_cits)} rejetée(s)")
        return {
            "status": status,
            "answer": answer,
            "citations": valid_cits,
            "citation_checks": checks,
            "uncertainties": uncertainties,
            "steps_trace": trace,
            "messages": list(state.get("messages") or []) + [AIMessage(content=answer)],
        }

    def mcp_history_node(state: MaintiDocState) -> dict:
        trace = list(state.get("steps_trace") or [])
        calls = int(state.get("tool_calls_count") or 0)
        max_calls = int(state.get("max_tool_calls") or settings.max_tool_calls)
        if calls >= max_calls:
            return {"status": "error", "answer": "Limite d'appels MCP atteinte.", "steps_trace": trace}

        eq_id = state.get("equipment_id") or "SAN-LAB-2000"
        payload = mcp_client.get_equipment_history(eq_id)
        trace.append(f"2. mcp_get_equipment_history({eq_id}) -> ok={payload.get('ok')}")
        if not payload.get("ok"):
            known = payload.get("known_equipment") or []
            msg = f"Impossible de récupérer l'historique via MCP : {payload.get('error')}"
            if known:
                msg += f"\nÉquipements connus (fictifs) : {', '.join(known)}."
            return {
                "status": "needs_clarification",
                "answer": msg,
                "mcp_payload": payload,
                "citations": [],
                "citation_checks": [],
                "uncertainties": ["Données issues de la base MCP de démonstration (fictive)."],
                "tool_calls_count": calls + 1,
                "steps_trace": trace,
            }

        interventions = payload.get("interventions") or []
        lines = [
            f"### Historique MCP de `{eq_id}` *(données de démonstration fictives)*",
            f"**Site :** {payload['equipment'].get('site')} — **{len(interventions)} intervention(s) enregistrée(s) :**",
        ]
        for it in interventions:
            lines.append(
                f"- **{it['incident_id']}** ({it['date']}) — *{it['asset']}* : {it['observation']} `[statut: {it['status']}]`"
            )
        if not interventions:
            lines.append("- Aucune intervention antérieure enregistrée pour cet équipement.")
        msg = "\n".join(lines)
        return {
            "status": "answered",
            "answer": msg,
            "mcp_payload": payload,
            "citations": [],
            "citation_checks": [],
            "uncertainties": ["Source : serveur MCP MaintiDoc (base locale fictive de démonstration)."],
            "tool_calls_count": calls + 1,
            "steps_trace": trace,
            "messages": list(state.get("messages") or []) + [AIMessage(content=msg)],
        }

    def mcp_open_tickets_node(state: MaintiDocState) -> dict:
        trace = list(state.get("steps_trace") or [])
        calls = int(state.get("tool_calls_count") or 0)
        max_calls = int(state.get("max_tool_calls") or settings.max_tool_calls)
        if calls >= max_calls:
            return {"status": "error", "answer": "Limite d'appels MCP atteinte.", "steps_trace": trace}

        eq_id = state.get("equipment_id") or ""
        payload = mcp_client.get_open_tickets(eq_id)
        trace.append(f"2. mcp_get_open_tickets(filter={eq_id or '*'}) -> ok={payload.get('ok')}")
        if not payload.get("ok"):
            return {
                "status": "error",
                "answer": f"Erreur MCP lors de la lecture des tickets : {payload.get('error')}",
                "mcp_payload": payload,
                "citations": [],
                "citation_checks": [],
                "uncertainties": [],
                "tool_calls_count": calls + 1,
                "steps_trace": trace,
            }

        tickets = payload.get("tickets") or []
        lines = [
            f"### Tickets de maintenance ouverts ({len(tickets)}) *(base MCP fictive)*",
        ]
        for t in tickets:
            lines.append(
                f"- **{t['ticket_id']}** | `{t['equipment_id']}` | priorité **{t['priority']}** | "
                f"statut `{t['status']}` — **{t['title']}** ({t['description']})"
            )
        if not tickets:
            lines.append("- Aucun ticket ouvert actuellement.")
        msg = "\n".join(lines)
        return {
            "status": "answered",
            "answer": msg,
            "mcp_payload": payload,
            "citations": [],
            "citation_checks": [],
            "uncertainties": ["Source : serveur MCP MaintiDoc (lecture seule)."],
            "tool_calls_count": calls + 1,
            "steps_trace": trace,
            "messages": list(state.get("messages") or []) + [AIMessage(content=msg)],
        }

    def prepare_ticket_node(state: MaintiDocState) -> dict:
        """Prépare un brouillon de ticket et vérifie les doublons en LECTURE.

        RÈGLE STRICTE : n'appelle JAMAIS l'écriture effective avec human_confirmed=True.
        """
        trace = list(state.get("steps_trace") or [])
        calls = int(state.get("tool_calls_count") or 0)
        q = state.get("query") or ""
        draft = parse_ticket_draft_from_query(q)

        # Consultation MCP en lecture des tickets ouverts pour signaler un éventuel doublon dès le récapitulatif
        open_res = mcp_client.get_open_tickets(draft["equipment_id"])
        calls += 1
        existing_open = open_res.get("tickets") or [] if open_res.get("ok") else []
        potential_dup = None
        for t in existing_open:
            if compute_idempotency_key(t["equipment_id"], t["title"], t["description"]) == draft["idempotency_key"] \
               or (draft["title"] and t["title"].strip().lower() == draft["title"].strip().lower()):
                potential_dup = t["ticket_id"]
                break
        draft["potential_duplicate_ticket_id"] = potential_dup

        if draft["missing_fields"]:
            trace.append(f"2. prepare_ticket -> champs manquants : {draft['missing_fields']}")
            msg = (
                "Pour préparer le ticket de maintenance, certaines informations obligatoires manquent :\n"
                + "\n".join(f"- **{m}**" for m in draft["missing_fields"])
                + "\n\nReformulez par exemple : *« Préparer un ticket pour SAN-LAB-2000 : Alerte AL-02 sur disque B03, vérification groupe RAID requise (priorité haute) »* "
                "ou utilisez le formulaire dédié dans l'onglet **Tickets de maintenance**."
            )
            return {
                "status": "needs_clarification",
                "ticket_draft": draft,
                "answer": msg,
                "citations": [],
                "citation_checks": [],
                "uncertainties": ["Aucun ticket n'a été créé (informations incomplètes)."],
                "tool_calls_count": calls,
                "steps_trace": trace,
            }

        trace.append("2. prepare_ticket -> récapitulatif prêt, en attente de validation humaine explicite")
        dup_warn = (
            f"\n⚠️ **Attention doublon potentiel :** un ticket ouvert similaire existe déjà (`{potential_dup}`)."
            if potential_dup else ""
        )
        msg = (
            "### Récapitulatif du ticket préparé *(non créé — validation humaine requise)*\n"
            f"- **Équipement :** `{draft['equipment_id']}`\n"
            f"- **Titre :** {draft['title']}\n"
            f"- **Priorité :** `{draft['priority']}`\n"
            f"- **Description :** {draft['description']}\n"
            f"- **Références détectées :** {', '.join(draft['evidence_ids']) if draft['evidence_ids'] else 'Aucune'}\n"
            f"- **Clé d'idempotence :** `{draft['idempotency_key']}`"
            f"{dup_warn}\n\n"
            "👉 **Aucune création automatique n'a été effectuée.** "
            "Confirmez ou refusez explicitement ce brouillon ci-dessous (ou dans l'espace **Tickets de maintenance**)."
        )
        return {
            "status": "awaiting_human_validation",
            "ticket_draft": draft,
            "answer": msg,
            "citations": [],
            "citation_checks": [],
            "uncertainties": ["Validation humaine obligatoire avant tout appel d'écriture MCP create_ticket."],
            "tool_calls_count": calls,
            "steps_trace": trace,
            "messages": list(state.get("messages") or []) + [AIMessage(content=msg)],
        }

    # -- Routage conditionnel -------------------------------------------------
    def route_by_intent(state: MaintiDocState) -> str:
        intent = state.get("intent") or "manual_question"
        if intent == "ambiguous":
            return "clarify"
        if intent == "equipment_history":
            return "mcp_history"
        if intent == "open_tickets":
            return "mcp_open_tickets"
        if intent == "ticket_preparation":
            return "prepare_ticket"
        return "retrieve_manual"

    def route_after_retrieval(state: MaintiDocState) -> str:
        if state.get("error"):
            return "generate_manual_answer"
        evidence = state.get("evidence") or []
        attempts = int(state.get("retrieval_attempts") or 0)
        calls = int(state.get("tool_calls_count") or 0)
        max_calls = int(state.get("max_tool_calls") or settings.max_tool_calls)
        best_overlap = max((float(e.get("overlap", 0.0)) for e in evidence if e.get("type") != "image"), default=0.0)
        # Boucle contrôlée : au plus 1 réécriture si recouvrement faible et budget d'outils disponible
        if evidence and best_overlap < 0.20 and attempts < 2 and calls < max_calls:
            return "rewrite_query"
        return "generate_manual_answer"

    workflow = StateGraph(MaintiDocState)
    workflow.add_node("analyze_intent", analyze_intent_node)
    workflow.add_node("clarify", clarify_node)
    workflow.add_node("retrieve_manual", retrieve_manual_node)
    workflow.add_node("rewrite_query", rewrite_query_node)
    workflow.add_node("generate_manual_answer", generate_manual_answer_node)
    workflow.add_node("validate_citations", validate_citations_node)
    workflow.add_node("mcp_history", mcp_history_node)
    workflow.add_node("mcp_open_tickets", mcp_open_tickets_node)
    workflow.add_node("prepare_ticket", prepare_ticket_node)

    workflow.add_edge(START, "analyze_intent")
    workflow.add_conditional_edges(
        "analyze_intent",
        route_by_intent,
        {
            "clarify": "clarify",
            "retrieve_manual": "retrieve_manual",
            "mcp_history": "mcp_history",
            "mcp_open_tickets": "mcp_open_tickets",
            "prepare_ticket": "prepare_ticket",
        },
    )
    workflow.add_conditional_edges(
        "retrieve_manual",
        route_after_retrieval,
        {
            "rewrite_query": "rewrite_query",
            "generate_manual_answer": "generate_manual_answer",
        },
    )
    workflow.add_edge("rewrite_query", "retrieve_manual")
    workflow.add_edge("generate_manual_answer", "validate_citations")
    workflow.add_edge("validate_citations", END)
    workflow.add_edge("clarify", END)
    workflow.add_edge("mcp_history", END)
    workflow.add_edge("mcp_open_tickets", END)
    workflow.add_edge("prepare_ticket", END)

    return workflow.compile()


# ═══════════════════════════════════════════════════════════════════════════
# API agentique active (src.agents.nodes / state) — streamlit_app, scripts,
# évaluation. Coexiste avec le graphe historique build_maintidoc_graph ci-dessus.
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
    graph = build_workflow(runtime)
    initial: AgentState = {
        "question": (question or "").strip(),
        "visual_query": (visual_query or "").strip() or None,
        "user_images": [bytes(img) for img in (user_images or []) if img][:1] or None,
        "user_roles": [str(r).lower() for r in (user_roles or []) if str(r).strip()],
        "conversation_id": conversation_id or "default",
        "history": list(history or []),
        "actor": actor or "agent",
        "attempts": 0,
        "planned_tools": [],
        "tool_results": [],
        "timings_ms": {},
        "steps": [],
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
