"""Interface Gradio MaintiDoc — unique UI de l'application.

Deux espaces :
A. Assistant RAG — questions, photos, réponses citées, historique de
   conversation, propositions d'ordres avec approbation humaine.
   Toutes les règles métier restent côté API FastAPI (Bearer token émis
   par /v1/auth/login, rôle résolu serveur).
B. Monitoring — données réelles via GET /v1/monitoring/summary
   (settings:manage), sans aucun appel LLM ; onglet réservé aux admins.

Lancement : ``python gradio_app.py`` (port 7860).
Configurez MAINTIDOC_API_URL si l'API n'est pas sur http://127.0.0.1:8000.
"""
from __future__ import annotations

import base64
import csv
import html
import mimetypes
import os
import time
from pathlib import Path
from urllib.parse import quote

import gradio as gr
import httpx

from config.settings import Settings, get_settings


def _api_base() -> str:
    return (os.getenv("MAINTIDOC_API_URL") or "http://127.0.0.1:8000").rstrip("/")


# ------------------------------------------------------------------ API ----
def api_login(username: str, password: str) -> dict:
    """POST /v1/auth/login -> session {token, username, role, display_name}."""
    resp = httpx.post(
        f"{_api_base()}/v1/auth/login",
        json={"username": username, "password": password},
        timeout=15.0,
    )
    resp.raise_for_status()
    data = resp.json()
    return {
        "token": data["access_token"],
        "username": data["user"]["username"],
        "role": data["user"]["role"],
        "display_name": data["user"].get("display_name") or data["user"]["username"],
    }


def _headers(session: dict) -> dict[str, str]:
    token = (session or {}).get("token")
    return {"Authorization": f"Bearer {token}"} if token else {}


def api_ask(session: dict, question: str, image_path: str | None,
            conversation_id: str) -> dict:
    """POST /v1/ask -> réponse brute de l'API."""
    payload: dict = {"question": question, "conversation_id": conversation_id}
    if image_path:
        image_bytes = Path(image_path).read_bytes()
        payload["image_b64"] = base64.b64encode(image_bytes).decode("ascii")
        payload["image_mime"] = mimetypes.guess_type(image_path)[0] or "image/jpeg"
    resp = httpx.post(f"{_api_base()}/v1/ask", json=payload,
                      headers=_headers(session), timeout=120.0)
    resp.raise_for_status()
    return resp.json()


def api_approve(session: dict, order: dict) -> dict:
    """POST /v1/approve — ticket_id (brouillon) prioritaire, sinon champs à plat."""
    payload = {"ticket_id": order.get("ticket_id")} if order.get("ticket_id") else {
        "vehicle_id": order.get("vehicle_id"),
        "title": order.get("title"),
        "description": order.get("description"),
        "idempotency_key": order.get("idempotency_key"),
    }
    resp = httpx.post(f"{_api_base()}/v1/approve", json=payload,
                      headers=_headers(session), timeout=60.0)
    if resp.status_code >= 400:
        try:
            detail = resp.json().get("detail", resp.text)
        except Exception:  # noqa: BLE001
            detail = resp.text
        return {"ok": False, "error": detail}
    return resp.json()


def api_monitoring(session: dict) -> dict:
    """GET /v1/monitoring/summary — réservé settings:manage côté API."""
    resp = httpx.get(f"{_api_base()}/v1/monitoring/summary",
                     headers=_headers(session), timeout=30.0)
    resp.raise_for_status()
    return resp.json()


# ------------------------------------------------------------- formatage ---
def _citation_html(citations: list[dict], token: str) -> str:
    base = _api_base()
    cards = []
    for citation in citations or []:
        document_id = str(citation.get("document_id") or "")
        if not document_id:
            continue
        page = int(citation.get("page") or 1)
        ref = html.escape(str(citation.get("ref") or "Citation"))
        url = (f"{base}/v1/documents/{quote(document_id, safe='')}/source"
               f"?access_token={quote(token, safe='')}#page={page}")
        cards.append(
            '<div style="padding:10px;margin:6px 0;border-left:3px solid #1683ff;'
            'background:var(--block-background-fill)">'
            f"<strong>{ref}</strong><br>"
            f'<a href="{html.escape(url, quote=True)}" target="_blank" '
            'rel="noopener">Ouvrir la source'
            + (f" — page {page}" if page else "")
            + "</a></div>"
        )
    return "".join(cards) or "<p>Aucune citation.</p>"


def _answer_text(result: dict) -> str:
    parts = []
    status = str(result.get("status") or "")
    if status and status not in ("answered", "success"):
        parts.append(f"**Statut : {html.escape(status)}**")
    parts.append(html.escape(str(result.get("answer") or "(pas de réponse)")))
    for uncertainty in result.get("uncertainties") or []:
        parts.append(f"⚠️ {html.escape(str(uncertainty))}")
    if result.get("clarification_question"):
        parts.append(f"❓ {html.escape(str(result['clarification_question']))}")
    if result.get("error"):
        parts.append(f"❌ {html.escape(str(result['error']))}")
    return "\n\n".join(parts)


def _fmt_error(exc: Exception) -> str:
    if isinstance(exc, httpx.HTTPStatusError):
        try:
            detail = exc.response.json().get("detail", exc.response.text)
        except Exception:  # noqa: BLE001
            detail = exc.response.text
        return f"Erreur API ({exc.response.status_code}) : {html.escape(str(detail)[:300])}"
    if isinstance(exc, httpx.TimeoutException):
        return "⏳ Délai dépassé — réessayez."
    return f"API inaccessible : {html.escape(str(exc)[:200])}"


# ------------------------------------------------------- monitoring format --
def _services_rows(services: list[dict]) -> list[list[str]]:
    return [[str(s.get("name", "?")), "✅ OK" if s.get("ok") else "❌ KO",
             str(s.get("status_code") or s.get("detail") or s.get("error") or "-"),
             f"{s.get('latency_ms')} ms" if s.get("latency_ms") is not None else "-"]
            for s in services or []]


def _agents_rows(agents: dict) -> list[list[str]]:
    if not agents or not agents.get("total"):
        return [["-", "Aucune requête /v1/ask enregistrée", "", "", "", ""]]
    rows = [["requêtes totales", str(agents["total"]), "", "",
             f"latence médiane : {agents.get('latency_median_s')} s",
             f"p95 : {agents.get('latency_p95_s')} s"]]
    for status, count in sorted((agents.get("by_status") or {}).items()):
        rows.append([f"statut {status}", str(count), "", "", "", ""])
    for agent, count in sorted((agents.get("by_agents") or {}).items()):
        rows.append([f"agent {agent}", str(count), "", "", "", ""])
    rows.append(["erreurs", str(agents.get("errors", 0)), "", "",
                 f"appels LLM : {agents.get('llm_calls_total', 0)}",
                 f"appels MCP : {agents.get('mcp_calls_total', 0)}"])
    return rows


def _mcp_rows(mcp: dict) -> list[list[str]]:
    by_tool = mcp.get("by_tool") or {}
    if not by_tool:
        return [["-", "0", "0", "0", "-"]]
    first = True
    rows = []
    for tool, entry in sorted(by_tool.items()):
        rows.append([tool, str(entry.get("total", 0)), str(entry.get("ok", 0)),
                     str(entry.get("failed", 0)),
                     f"{mcp.get('avg_duration_ms')} ms" if first else ""])
        first = False
    return rows


def _banner(name: str = "") -> str:
    hello = f"Bonjour {html.escape(name)}" if name else "Bonjour"
    return (f"<h2>{hello} 👋</h2><p>Décrivez la panne ou le voyant : "
            "vous obtenez une réponse avec ses sources.</p>")


def _documents_html(session: dict) -> str:
    """Catalogue corpus.csv filtré par rôle ; l'API revérifie l'accès à l'ouverture."""
    user = session or {}
    path = Path(__file__).parent / "data" / "corpus.csv"
    if not user.get("token") or not path.exists():
        return ""
    rows = []
    with path.open(encoding="utf-8-sig", newline="") as handle:
        for doc in csv.DictReader(handle):
            roles = (doc.get("droits") or "").split(";")
            if user.get("role") != "admin" and roles != [""] and user.get("role") not in roles:
                continue
            url = (f"{_api_base()}/v1/documents/{quote(doc['document_id'], safe='')}/source"
                   f"?access_token={quote(user['token'], safe='')}")
            rows.append(f"<tr><td>{html.escape(doc.get('titre') or doc.get('title') or doc['document_id'])}</td>"
                        f"<td>{html.escape(doc.get('axe') or '')}</td>"
                        f'<td><a href="{html.escape(url)}" target="_blank" rel="noopener">Ouvrir</a></td></tr>')
    return ("<table style='width:100%'><tr><th>Document</th><th>Domaine</th><th></th></tr>"
            + "".join(rows) + "</table>")


def _ticket_rows(tickets: dict) -> list[list[str]]:
    recent = tickets.get("recent") or []
    if not recent:
        return [["-", "-", "Aucun ticket enregistré", "-", "-"]]
    return [[str(t.get("ticket_id") or "-"), str(t.get("equipment_id") or "-"),
             str(t.get("title") or "")[:60], str(t.get("status") or "-"),
             str(t.get("approved_by") or t.get("created_by") or "-")]
            for t in recent[:20]]


def _log_rows(logs: dict, event_filter: str = "", actor_filter: str = "") -> list[list[str]]:
    events = (logs or {}).get("events") or []
    rows = []
    for e in events:
        event = str(e.get("event") or "")
        actor = str(e.get("actor") or "")
        if event_filter and event_filter.lower() not in event.lower():
            continue
        if actor_filter and actor_filter.lower() not in actor.lower():
            continue
        rows.append([str(e.get("timestamp") or ""), event, actor,
                     str(e.get("details") or "")[:160]])
        if len(rows) >= 100:
            break
    return rows or [["-", "Aucun événement", "-", "-"]]


def _monitoring_empty(message: str):
    return (gr.update(), gr.update(), gr.update(), gr.update(),
            gr.update(), message)


# ----------------------------------------------------------------- style ----
THEME = gr.themes.Base(
    primary_hue="blue", neutral_hue="slate", radius_size="lg",
    font=[gr.themes.GoogleFont("Barlow"), "Segoe UI", "sans-serif"],
).set(
    body_background_fill="#eef3fa", body_background_fill_dark="#eef3fa",
    button_primary_background_fill="#0b63d8",
    button_primary_background_fill_hover="#084aa3",
    button_primary_text_color="#ffffff",
)

# L'interface est toujours claire, même si Windows est en mode sombre.
LIGHT_JS = "() => { document.body.classList.remove('dark'); }"

CSS = """
.gradio-container { max-width: 1240px !important; margin: 0 auto !important; }
footer { display: none !important; }
#login-split { min-height: 82vh; gap: 0; align-items: stretch;
  border: 1px solid #e4e4e7; }
#showcase { background: linear-gradient(160deg,#06142b,#0d2f63); justify-content: center; padding: 40px;
  border-bottom: 8px solid #1683ff; }
#showcase h1 { color: #fff; font: 700 3.4rem "Barlow Condensed", "Barlow", sans-serif;
  margin: 0; }
#showcase p { color: #c4c7cd; font-size: 1.1rem; }
#showcase svg { width: 100%; max-width: 480px; margin-top: 32px; }
#login-form { justify-content: center; padding: 56px; }
#login-form h2 { font-size: 1.8rem; margin: 0; }
#user-bar { align-items: center; background: #06142b; border-radius: 12px; padding: 12px 20px; }
#user-bar, #user-bar * { color: #fff; }
#logout { background: #0b63d8; }
#login-split { border-radius: 16px; overflow: hidden; background: #fff; }
#hero { background: linear-gradient(115deg,#06142b 55%,#0b63d8); border-radius: 16px; padding: 28px 32px; }
#hero h2, #hero p { color: #fff; margin: 0 0 6px; }
#brand { font-size: 1.4rem; font-weight: 700; }
#logout { flex: 0 0 auto; min-width: 150px; }
#refresh { align-self: flex-end; width: auto; min-width: 160px; }
.section-title h3 { font-size: 1rem; margin: 12px 0 0; }
"""

SHOWCASE = """<h1>MaintiDoc</h1>
<p>Du symptôme à l’ordre de réparation, documents à l’appui.</p>
<svg viewBox="0 0 480 270" role="img" aria-label="Voiture vue de face">
  <path fill="none" stroke="#e4e4e7" stroke-width="3" stroke-linejoin="round"
    d="M90 130l42-78q8-14 24-16q84-10 168 0q16 2 24 16l42 78q26 10 26 40v52H64v-52q0-30 26-40z
       M90 130q150-22 300 0 M120 120l34-62q86-10 172 0l34 62q-120-14-240 0z
       M90 135l-34-6v-20l48 4 M390 135l34-6v-20l-48 4 M80 222v26h54v-26 M346 222v26h54v-26"/>
  <path fill="#ffffff" d="M84 164l78 10-8 22-64-6z M396 164l-78 10 8 22 64-6z"/>
  <path fill="none" stroke="#1683ff" stroke-width="4"
    d="M182 172h116l-12 30h-92z M16 262h448"/>
</svg>"""


# ------------------------------------------------------------------ UI -----
def build_app(settings: Settings | None = None) -> gr.Blocks:
    settings = settings or get_settings()

    with gr.Blocks(title="MaintiDoc — Assistant automobile") as demo:
        session = gr.State({})
        chat = gr.State([])
        proposed_order = gr.State(None)

        with gr.Row(elem_id="login-split") as login_panel:
            with gr.Column(elem_id="showcase", min_width=340):
                gr.HTML(SHOWCASE, padding=False)
            with gr.Column(elem_id="login-form", min_width=340):
                gr.Markdown("## 🚘 Connexion\nAccédez à votre atelier.")
                username = gr.Textbox(label="Identifiant")
                password = gr.Textbox(label="Mot de passe", type="password")
                login_button = gr.Button("Se connecter", variant="primary")
                login_status = gr.Markdown()

        with gr.Column(visible=False) as workspace:
            with gr.Row(elem_id="user-bar"):
                gr.HTML("MaintiDoc", elem_id="brand", padding=False)
                user_label = gr.Markdown()
                logout_button = gr.Button("Se déconnecter", size="sm",
                                          scale=0, elem_id="logout")

            with gr.Tabs() as tabs:
                with gr.Tab("🏠 Accueil", id="home"):
                    hero = gr.HTML(_banner(), elem_id="hero", padding=False)
                    gr.Markdown("### Exemples de questions")
                    with gr.Row():
                        examples = [gr.Button(text) for text in (
                            "Le voyant de batterie est allumé, que faire ?",
                            "Mon voyant moteur clignote, puis-je rouler ?",
                            "Comment contrôler un capteur de vilebrequin ?")]
                # ------------------------------------------------ A. Assistant
                with gr.Tab("💬 Assistant", id="assistant"):
                    with gr.Row():
                        with gr.Column(scale=3, min_width=420):
                            chatbot = gr.Chatbot(label="Conversation", height=480)
                            question = gr.Textbox(
                                label="Question",
                                placeholder="Posez une question sur la documentation automobile")
                            ask_button = gr.Button("Envoyer", variant="primary")
                        with gr.Column(scale=1, min_width=260):
                            image = gr.Image(label="Photo (optionnelle)",
                                             type="filepath", height=180)
                            gr.Markdown("### Citations et sources",
                                        elem_classes="section-title")
                            citations = gr.HTML()
                            approval_note = gr.Markdown()
                            approve_button = gr.Button("Approuver et créer l'ordre",
                                                       variant="primary", visible=False)
                            approval_result = gr.Markdown()

                with gr.Tab("🎫 Tickets"):
                    ticket_note = gr.Markdown()
                    my_tickets = gr.Dataframe(
                        headers=["Ticket", "Véhicule", "Titre", "Statut", "Par"],
                        datatype=["str"] * 5, interactive=False)
                    ticket_refresh = gr.Button("Actualiser les tickets")

                with gr.Tab("📚 Documents"):
                    documents = gr.HTML()

                # ------------------------------------------------ B. Monitoring
                with gr.Tab("📊 Monitoring"):
                    monitoring_denied = gr.Markdown(
                        "⛔ Monitoring réservé aux administrateurs.", visible=False)
                    with gr.Column(visible=False) as monitoring_panel:
                        gr.Markdown("### État des services", elem_classes="section-title")
                        services_df = gr.Dataframe(
                            headers=["Service", "État", "Détail", "Latence"],
                            datatype=["str"] * 4, interactive=False)
                        refresh_button = gr.Button("Actualiser", variant="secondary",
                                                   size="sm", elem_id="refresh")
                        gr.Markdown("### Agents (metrics.jsonl)", elem_classes="section-title")
                        agents_df = gr.Dataframe(
                            headers=["Indicateur", "Valeur", "", "", "", ""],
                            datatype=["str"] * 6, interactive=False)
                        gr.Markdown("### Appels MCP (audit)", elem_classes="section-title")
                        mcp_df = gr.Dataframe(
                            headers=["Outil", "Total", "OK", "Échecs", "Durée moy."],
                            datatype=["str"] * 5, interactive=False)
                        gr.Markdown("### Tickets (file de revue)", elem_classes="section-title")
                        tickets_df = gr.Dataframe(
                            headers=["Ticket", "Véhicule", "Titre", "Statut", "Par"],
                            datatype=["str"] * 5, interactive=False)
                        gr.Markdown("### Logs d'audit", elem_classes="section-title")
                        with gr.Row():
                            event_filter = gr.Textbox(label="Filtre événement", scale=1)
                            actor_filter = gr.Textbox(label="Filtre acteur", scale=1)
                        logs_df = gr.Dataframe(
                            headers=["Timestamp", "Événement", "Acteur", "Détails"],
                            datatype=["str"] * 4, interactive=False)
                        monitoring_status = gr.Markdown()

        # ---------------------------------------------------------- login ----
        def do_login(name: str, secret: str, state: dict, history: list):
            try:
                user = api_login(name, secret)
            except Exception as exc:  # noqa: BLE001
                return (state, f"Connexion refusée : {_fmt_error(exc)}",
                        history, gr.update(visible=True), gr.update(visible=False),
                        gr.update(visible=False), gr.update(visible=True),
                        gr.update(visible=False))
            new_state = {"token": user["token"], "username": user["username"],
                         "role": user["role"], "display_name": user["display_name"]}
            is_admin = user["role"] == "admin"
            return (
                new_state,
                "",
                history,
                gr.update(visible=False),
                gr.update(visible=True),
                f"Connecté : **{html.escape(user['display_name'])}** (`{user['role']}`)",
                gr.update(visible=is_admin),      # monitoring_panel
                gr.update(visible=not is_admin),  # monitoring_denied
            )

        for button in examples:
            button.click(lambda text: (text, gr.Tabs(selected="assistant")),
                         inputs=[button], outputs=[question, tabs])

        def load_tickets(state: dict):
            user = state or {}
            if user.get("role") != "admin":
                return [], "La liste des tickets est réservée aux administrateurs."
            try:
                data = api_monitoring(user)
            except Exception as exc:  # noqa: BLE001
                return [], f"Tickets indisponibles : {_fmt_error(exc)}"
            return _ticket_rows(data.get("tickets") or {}), ""

        def load_pages(state: dict):
            return (_banner((state or {}).get("display_name", "")),
                    _documents_html(state), *load_tickets(state))

        ticket_refresh.click(load_tickets, inputs=[session],
                             outputs=[my_tickets, ticket_note])

        login_button.click(
            do_login,
            inputs=[username, password, session, chat],
            outputs=[session, login_status, chat, login_panel, workspace,
                     user_label, monitoring_panel, monitoring_denied],
        ).then(load_pages, inputs=[session],
               outputs=[hero, documents, my_tickets, ticket_note])

        # ---------------------------------------------------------- logout ---
        def do_logout(state: dict, history: list):
            return ({}, "Session fermée.", history,
                    gr.update(visible=True), gr.update(visible=False),
                    "", "", None, gr.update(visible=False), "",
                    gr.update(visible=False), gr.update(visible=True))

        logout_button.click(
            do_logout,
            inputs=[session, chat],
            outputs=[session, login_status, chat, login_panel, workspace,
                     user_label, approval_result, proposed_order, approve_button,
                     monitoring_status, monitoring_panel, monitoring_denied],
        ).then(load_pages, inputs=[session],
               outputs=[hero, documents, my_tickets, ticket_note])

        # ------------------------------------------------------------- ask ---
        def on_ask(prompt: str, img, state: dict, history: list):
            user = state or {}
            if not user.get("token"):
                return (history, "", "<p>Session expirée : reconnectez-vous.</p>",
                        None, gr.update(visible=False), "")
            question_text = (prompt or "").strip()
            image_path = img if isinstance(img, str) else getattr(img, "name", None)
            if not question_text and not image_path:
                return (history, "", "<p>Posez une question ou joignez une photo.</p>",
                        None, gr.update(visible=False), "")
            conversation_id = f"gradio-{user.get('username', 'anon')}"
            try:
                result = api_ask(
                    user,
                    question_text or "Que faut-il analyser sur cette image ?",
                    image_path, conversation_id)
            except Exception as exc:  # noqa: BLE001
                return (history, "", f"<p>{_fmt_error(exc)}</p>",
                        None, gr.update(visible=False), "")

            new_history = list(history or [])
            new_history.append({"role": "user",
                                "content": question_text or "[photo]"})
            new_history.append({"role": "assistant", "content": _answer_text(result)})

            order = result.get("proposed_order")
            can_approve = user.get("role") == "admin" and bool(order)
            note = ""
            if result.get("proposed_action") and not order:
                note = "Une action est proposée mais sans brouillon exploitable."
            elif order and not can_approve:
                note = "Approbation réservée au rôle administrateur."
            return (
                new_history,
                "",
                _citation_html(result.get("citations") or [], user.get("token", "")),
                order,
                gr.update(visible=can_approve),
                note,
            )

        ask_button.click(
            on_ask,
            inputs=[question, image, session, chat],
            outputs=[chatbot, question, citations, proposed_order,
                     approve_button, approval_note],
        )

        # ---------------------------------------------------------- approve --
        def on_approve(order: dict | None, state: dict):
            user = state or {}
            if not user.get("token"):
                return "Session expirée : reconnectez-vous."
            if user.get("role") != "admin":
                return "Permission refusée : approbation réservée aux administrateurs."
            if not order:
                return "Aucun ordre proposé."
            try:
                result = api_approve(user, order)
            except Exception as exc:  # noqa: BLE001
                return f"Erreur : {_fmt_error(exc)}"
            if result.get("ok"):
                created = (result.get("order") or {}).get("order_id") or "confirmé"
                return f"✅ Ordre approuvé et créé : **{html.escape(str(created))}**."
            return ("❌ Approbation refusée : "
                    f"{html.escape(str(result.get('error') or 'erreur'))}")

        approve_button.click(
            on_approve,
            inputs=[proposed_order, session],
            outputs=[approval_result],
        )

        # ------------------------------------------------------- monitoring --
        def on_refresh(state: dict, ev: str, actor: str):
            user = state or {}
            if not user.get("token"):
                return _monitoring_empty("Session expirée : reconnectez-vous.")
            if user.get("role") != "admin":
                return _monitoring_empty("⛔ Monitoring réservé aux administrateurs.")
            try:
                data = api_monitoring(user)
            except httpx.HTTPStatusError as exc:
                return _monitoring_empty(
                    f"Accès refusé ou erreur API ({exc.response.status_code}).")
            except Exception as exc:  # noqa: BLE001
                return _monitoring_empty(f"Monitoring indisponible : {_fmt_error(exc)}")
            return (
                gr.update(value=_services_rows(data.get("services"))),
                gr.update(value=_agents_rows(data.get("agents"))),
                gr.update(value=_mcp_rows(data.get("mcp"))),
                gr.update(value=_ticket_rows(data.get("tickets"))),
                gr.update(value=_log_rows(data.get("logs"), ev, actor)),
                f"Données réelles actualisées — {time.strftime('%H:%M:%S')}",
            )

        refresh_button.click(
            on_refresh,
            inputs=[session, event_filter, actor_filter],
            outputs=[services_df, agents_df, mcp_df, tickets_df, logs_df,
                     monitoring_status],
        )

    return demo


if __name__ == "__main__":
    build_app().launch(
        server_name=os.getenv("GRADIO_SERVER_NAME", "127.0.0.1"),
        server_port=7860, show_error=True,
        theme=THEME, css=CSS, js=LIGHT_JS)
