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
from src.common.voyants import find_voyant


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
    base = _public_api_base()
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
            + "</a>"
            + f'<img src="{html.escape(url.split("/source?")[0])}/pages/{page}'
              f'?access_token={quote(token, safe="")}" alt="Aperçu de la page {page}" '
              'loading="lazy" style="width:100%;margin-top:8px;border:1px solid #dbe6f7"></div>'
        )
    return "".join(cards) or "<p>Aucune citation.</p>"


def _voyant_messages(question: str) -> list[dict]:
    found = find_voyant(question)
    if not found:
        return []
    path, label = found
    return [{"role": "assistant", "content": f"**{label}**"},
            {"role": "assistant", "content": {"path": str(path), "alt_text": label}}]


def _answer_text(result: dict) -> str:
    parts = []
    status = str(result.get("status") or "")
    if status and status not in ("answered", "success"):
        parts.append(f"**Statut : {html.escape(status)}**")
    parts.append(html.escape(str(result.get("answer") or "(pas de réponse)")).replace("\n&gt;", "\n>"))
    for uncertainty in result.get("uncertainties") or []:
        if "garde-fou code" in str(uncertainty):
            continue  # message technique : les consignes restent affichées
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


def _public_api_base() -> str:
    """Adresse de l'API vue par le navigateur (« api:8000 » n'existe que dans Docker)."""
    return (os.getenv("MAINTIDOC_API_PUBLIC_URL") or _api_base()).rstrip("/")


def api_reject(session: dict, ticket_id: str, reason: str) -> dict:
    resp = httpx.post(f"{_api_base()}/v1/reject", json={"ticket_id": ticket_id, "reason": reason or None},
                      headers=_headers(session), timeout=30.0)
    if resp.status_code >= 400:
        return {"ok": False, "error": resp.text[:300]}
    return resp.json()


def _banner(name: str = "") -> str:
    hello = f"Bonjour {html.escape(name)} !" if name else "Bonjour !"
    photo = _photo("banner")
    return (f"<div class='banner{' photo' if photo else ''}' style='{photo}'><div><h2>{hello} 👋</h2>"
            "<p>Posez votre question sur la maintenance automobile,<br>et obtenez une réponse "
            f"sourcée.</p></div>{'' if photo else CAR}</div>")


def _documents_html(session: dict) -> str:
    """Catalogue corpus.csv filtré par rôle ; l'API revérifie l'accès à l'ouverture."""
    user = session or {}
    path = Path(__file__).parent / "data" / "corpus.csv"
    if user.get("role") != "admin" or not path.exists():
        return ""
    rows = []
    with path.open(encoding="utf-8-sig", newline="") as handle:
        for doc in csv.DictReader(handle):
            roles = (doc.get("droits") or "").split(";")
            if user.get("role") != "admin" and roles != [""] and user.get("role") not in roles:
                continue
            url = (f"{_public_api_base()}/v1/documents/{quote(doc['document_id'], safe='')}/source"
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
    font=[gr.themes.GoogleFont("Inter"), "Segoe UI", "sans-serif"],
).set(body_background_fill="#f4f7fc", body_background_fill_dark="#f4f7fc",
      button_primary_background_fill="#0b63d8", button_primary_background_fill_hover="#084aa3",
      button_primary_text_color="#ffffff")

# L'interface est toujours claire, même si Windows est en mode sombre.
LIGHT_JS = "() => { document.body.classList.remove('dark'); }"

LOGO = ('<svg viewBox="0 0 200 90" width="190" aria-hidden="true" fill="none" stroke-linecap="round">'
        '<circle cx="128" cy="30" r="17" stroke="#1683ff" stroke-width="9"/>'
        '<circle cx="128" cy="30" r="24" stroke="#1683ff" stroke-width="7" stroke-dasharray="8 10.8"/>'
        '<path d="M14 68c4-18 22-22 42-26 14-14 26-20 46-20s34 10 46 24c22 4 36 10 40 22" stroke="#fff" stroke-width="7"/>'
        '<path d="M55 72h72m4-7a10 10 0 1 0 14 12" stroke="#1683ff" stroke-width="8"/></svg>')
CAR = ('<svg viewBox="0 0 420 170" width="400" aria-hidden="true">'
       '<path d="M20 125q0-35 45-42l55-10q45-45 115-43q65 2 105 48q62 8 62 40v17H20z" fill="#cfe0f7"/>'
       '<path d="M140 74q35-32 90-31v33zM245 43q45 3 75 37l-75-3z" fill="#0d2f63"/>'
       '<circle cx="105" cy="135" r="30" fill="#040d20" stroke="#8fb4e8" stroke-width="9"/>'
       '<circle cx="325" cy="135" r="30" fill="#040d20" stroke="#8fb4e8" stroke-width="9"/>'
       '<path d="M24 108h34M372 105h28" stroke="#1683ff" stroke-width="9" stroke-linecap="round"/></svg>')


def _photo(name: str) -> str:
    """Photo facultative data/ui/<name>.jpg, sinon dégradé seul."""
    path = Path(__file__).parent / "data" / "ui" / f"{name}.jpg"
    if not path.is_file():
        return ""
    data = base64.b64encode(path.read_bytes()).decode("ascii")
    return (f"background-image:linear-gradient(100deg,#06142bf2 30%,#06142b55),"
            f"url(data:image/jpeg;base64,{data});")


BRAND = f"<div class='brand'>{LOGO}<b>Mainti<i>Doc_SAN</i></b></div>"
SHOWCASE = (f"<div class='showcase' style='{_photo('login')}'>{BRAND}"
            "<p>Assistant RAG de maintenance automobile</p>"
            "<p><em>Posez vos questions, accédez à la documentation<br>et créez vos tickets "
            f"en toute simplicité.</em></p>{CAR}<div class='perks'><span>Documentation<br>technique</span>"
            "<span>Réponses<br>sourcées</span><span>Gestion<br>de tickets</span></div></div>")

CSS = """
.gradio-container { width: 100% !important; max-width: 1400px !important; margin: 0 auto !important; }
footer { display: none !important; }
body, .gradio-container { background: #f4f7fc !important; }
.brand { text-align: center; } .brand b { display: block; font-size: 1.5rem; color: #fff; }
.brand i { font-style: normal; color: #1683ff; }
#login-split { min-height: 88vh; gap: 0; background: #fff; border-radius: 20px; overflow: hidden;
  box-shadow: 0 20px 60px #06142b30; }
.showcase { min-height: 88vh; box-sizing: border-box; padding: 40px 24px; display: flex; flex-direction: column;
  align-items: center; justify-content: space-between; text-align: center; background-color: #06142b;
  background-image: radial-gradient(circle at 50% 70%,#0b63d877,transparent 60%); background-size: cover; background-position: center; }
.showcase .brand b { font-size: 3rem; } .showcase p { color: #fff; margin: 0; font-size: 1.1rem; }
.showcase svg { max-width: 100%; height: auto; } .showcase .brand b { font-size: 2.6rem !important; }
.showcase p, .showcase em, .perks span { color: #fff !important; }
#showcase { flex: 6 1 0 !important; min-width: 360px !important; padding: 0 !important; }
#login-form { flex: 5 1 0 !important; }
.perks { display: flex; gap: 32px; color: #fff; } .perks span { border-top: 3px solid #1683ff; padding-top: 8px; }
#login-form { justify-content: center; padding: 48px 10%; text-align: center; }
#login-form h2 { font-size: 2.2rem; color: #06142b; }
#shell { gap: 20px; align-items: stretch; }
#side { flex: 0 0 230px !important; min-width: 230px !important; background: linear-gradient(#06142b,#0a2450);
  border-radius: 16px; padding: 20px 12px; min-height: 88vh; }
#side button { background: transparent; color: #fff; border: 0; justify-content: flex-start; box-shadow: none; }
#side button:hover, #side button.active { background: #0b63d8; }
.online { color: #fff; margin-top: 40px; padding: 12px; border: 1px solid #1d3b6b; border-radius: 10px; }
.online:before { content: "●"; color: #22c55e; margin-right: 8px; }
#tabs [role="tablist"], #tabs .tab-wrapper { display: none !important; }
#user-bar { align-items: center; justify-content: flex-end; }
#user-bar > div:first-child { text-align: right; } #logout { flex: 0 0 auto; min-width: 150px; }
#hero { border-radius: 16px; overflow: hidden; }
.banner { display: flex; align-items: center; justify-content: space-between; flex-wrap: wrap; min-height: 200px;
  padding: 16px 32px; background: linear-gradient(110deg,#eaf2ff 45%,#8fbcf5 75%,#0b63d8); background-size: cover; }
.banner h2 { font-size: 2.2rem; color: #06142b; margin: 0; } .banner p { color: #17365f; }
.banner svg { max-width: 100%; width: 340px; }
.banner.photo h2, .banner.photo p { color: #fff; }
#ask-bar { background: #fff; border: 1px solid #cfe0f7; border-radius: 14px; padding: 8px; align-items: center; }
.pill { border-radius: 99px !important; background: #eaf2ff !important; border: 1px solid #cfe0f7 !important; font-size: .9rem; }
.card { background: #fff !important; min-height: 90px; border: 1px solid #dbe6f7 !important; box-shadow: 0 6px 18px #06142b12;
  white-space: pre-line; color: #0b3c85 !important; }
.stats { display: flex; gap: 14px; flex-wrap: wrap; }
.stats div { flex: 1; min-width: 130px; background: #fff; border-radius: 14px; padding: 14px 18px;
  border-left: 5px solid #1683ff; box-shadow: 0 6px 18px #06142b12; }
.stats b { display: block; font-size: 1.8rem; }
table { background: #fff; border-collapse: collapse; } table th, table td { padding: 12px; border: 0;
  border-bottom: 1px solid #e3ebf7; text-align: left; }
#review { background: #fff; border-radius: 16px; padding: 16px; }
@media (max-width: 800px) { #shell { flex-direction: column; } #side { flex: 1 1 auto !important; min-height: 0; }
  .showcase { min-height: 0; } }
"""


def _stats_html(tickets: dict) -> str:
    counts = tickets.get("by_status") or {}
    items = [("Total", sum(counts.values())), ("En attente", counts.get("pending_approval", 0)),
             ("Créés", counts.get("created_simulated", 0)), ("Rejetés", counts.get("rejected", 0))]
    return "<div class='stats'>" + "".join(f"<div>{k}<b>{v}</b></div>" for k, v in items) + "</div>"


def load_history(session: dict, clear: bool = False) -> list[list[str]]:
    """Historique conservé par l'API (le plus récent en premier)."""
    if not (session or {}).get("token"):
        return []
    try:
        url = f"{_api_base()}/v1/history"
        if clear:
            httpx.delete(url, headers=_headers(session), timeout=15.0).raise_for_status()
        resp = httpx.get(url, headers=_headers(session), timeout=15.0)
        resp.raise_for_status()
        return [[str(e.get("at", ""))[:16].replace("T", " "), str(e.get("question", ""))]
                for e in reversed(resp.json().get("items") or [])]
    except Exception:  # noqa: BLE001
        gr.Warning("Historique indisponible pour le moment.")
        return []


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
                gr.Markdown("## Connexion\nAccédez à votre assistant MaintiDoc_SAN")
                username = gr.Textbox(label="Identifiant")
                password = gr.Textbox(label="Mot de passe", type="password")
                login_button = gr.Button("Se connecter", variant="primary")
                login_status = gr.Markdown()

        with gr.Column(visible=False) as workspace:
            with gr.Row(elem_id="shell"):
              with gr.Column(elem_id="side"):
                gr.HTML(BRAND, padding=False)
                nav = {key: gr.Button(label, visible=key in ("home", "assistant", "history"))
                       for key, label in (("home", "⌂  Accueil"), ("assistant", "✦  Assistant"),
                                          ("history", "◷  Historique"), ("tickets", "▤  Tickets"),
                                          ("documents", "▥  Documentation"), ("monitoring", "◔  Monitoring"))}
                gr.HTML("<div class='online'>Session connectée</div>", padding=False)
              with gr.Column(scale=5):
                with gr.Row(elem_id="user-bar"):
                    user_label = gr.Markdown()
                    logout_button = gr.Button("Se déconnecter", size="sm", scale=0, elem_id="logout")

                with gr.Tabs(elem_id="tabs") as tabs:
                  with gr.Tab("Accueil", id="home"):
                    hero = gr.HTML(_banner(), elem_id="hero", padding=False)
                    with gr.Row(elem_id="ask-bar"):
                        home_question = gr.Textbox(show_label=False, container=False, scale=8,
                                                   placeholder="Votre question ici…")
                        home_send = gr.Button("➤ Envoyer", variant="primary", scale=1, min_width=110)
                    gr.Markdown("**Exemples de questions :**")
                    with gr.Row():
                        examples = [gr.Button(text, elem_classes="pill", size="sm") for text in (
                            "Le voyant de batterie est allumé, que faire ?",
                            "Pourquoi le voyant ABS s’allume ?",
                            "Comment contrôler un capteur de vilebrequin ?")]
                    with gr.Row():
                        open_assistant = gr.Button("Joindre une photo\nPosez une question avec une image", elem_classes="card")
                        open_history = gr.Button("Voir l’historique\nVos questions de cette session", elem_classes="card")

                  with gr.Tab("Historique", id="history"):
                    history_table = gr.Dataframe(headers=["Date (UTC)", "Question"], datatype=["str"] * 2,
                                                 interactive=False)
                    gr.Markdown("Vos questions des 30 derniers jours (100 au maximum).")
                    history_clear = gr.Button("Effacer mon historique", variant="stop")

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

                  with gr.Tab("Tickets", id="tickets", visible=False) as tickets_tab:
                      ticket_stats_box = gr.HTML()
                      ticket_note = gr.Markdown()
                      my_tickets = gr.Dataframe(
                          headers=["Ticket", "Véhicule", "Titre", "Statut", "Par"],
                          datatype=["str"] * 5, interactive=False)
                      ticket_refresh = gr.Button("Actualiser les tickets")
                      with gr.Column(elem_id="review"):
                          gr.Markdown("### Décision sur un ticket en attente")
                          pending = gr.Dropdown(label="Ticket en attente", choices=[], value=None)
                          reason = gr.Textbox(label="Motif du refus (facultatif)")
                          with gr.Row():
                              accept_button = gr.Button("✅ Approuver", variant="primary")
                              reject_button = gr.Button("✖ Rejeter", variant="stop")
                          decision = gr.Markdown()

                  with gr.Tab("Documentation", id="documents", visible=False) as documents_tab:
                      documents = gr.HTML()

                  # ------------------------------------------------ B. Monitoring
                  with gr.Tab("Monitoring", id="monitoring", visible=False) as monitoring_tab:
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

        for key, button in nav.items():
            button.click(lambda key=key: gr.Tabs(selected=key), outputs=[tabs])
        open_assistant.click(lambda: gr.Tabs(selected="assistant"), outputs=[tabs])
        open_history.click(lambda: gr.Tabs(selected="history"), outputs=[tabs])
        for button in (nav["history"], open_history):
            button.click(load_history, inputs=[session], outputs=[history_table])
        history_clear.click(lambda state: load_history(state, clear=True), inputs=[session],
                            outputs=[history_table],
                            js="(s) => confirm('Effacer définitivement votre historique ?') ? s : null")

        def load_tickets(state: dict):
            user = state or {}
            empty = gr.update(choices=[], value=None)
            if user.get("role") != "admin":
                return [], "", empty, ""
            try:
                tickets = api_monitoring(user).get("tickets") or {}
            except Exception as exc:  # noqa: BLE001
                return [], f"Tickets indisponibles : {_fmt_error(exc)}", empty, ""
            waiting = [(f"{t.get('ticket_id')} · {t.get('equipment_id')} · {str(t.get('title'))[:60]}",
                        t.get("ticket_id"))
                       for t in tickets.get("recent") or [] if t.get("status") == "pending_approval"]
            return (_ticket_rows(tickets), f"**{len(waiting)} ticket(s) en attente de décision**",
                    gr.update(choices=waiting, value=waiting[0][1] if waiting else None),
                    _stats_html(tickets))

        def load_pages(state: dict):
            admin = (state or {}).get("role") == "admin"
            return (_banner((state or {}).get("display_name", "")), _documents_html(state),
                    *load_tickets(state), *[gr.update(visible=admin)] * 6)

        def decide(accept: bool, ticket_id: str, why: str, state: dict):
            if (state or {}).get("role") != "admin" or not ticket_id:
                return "Aucun ticket à traiter."
            try:
                result = (api_approve(state, {"ticket_id": ticket_id}) if accept
                          else api_reject(state, ticket_id, why))
            except Exception as exc:  # noqa: BLE001
                return f"Erreur : {_fmt_error(exc)}"
            if not result.get("ok"):
                return f"❌ Échec : {html.escape(str(result.get('error')))}"
            return f"Ticket **{ticket_id}** {'approuvé ✅' if accept else 'rejeté ✖'}."

        ticket_outputs = [my_tickets, ticket_note, pending, ticket_stats_box]
        ticket_refresh.click(load_tickets, inputs=[session], outputs=ticket_outputs)
        for button, accept in ((accept_button, True), (reject_button, False)):
            button.click(lambda t, w, u, accept=accept: decide(accept, t, w, u),
                         inputs=[pending, reason, session], outputs=[decision]
                         ).then(load_tickets, inputs=[session], outputs=ticket_outputs)
        tickets_tab.select(load_tickets, inputs=[session], outputs=ticket_outputs)

        page_outputs = [hero, documents, *ticket_outputs, tickets_tab, documents_tab, monitoring_tab,
                        nav["tickets"], nav["documents"], nav["monitoring"]]

        login_button.click(
            do_login,
            inputs=[username, password, session, chat],
            outputs=[session, login_status, chat, login_panel, workspace,
                     user_label, monitoring_panel, monitoring_denied],
        ).then(load_pages, inputs=[session],
               outputs=page_outputs)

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
               outputs=page_outputs
        ).then(lambda: ([], [], "", "", "", None, "", "", "", None, gr.Tabs(selected="home"), [], ""),
               outputs=[chat, chatbot, question, citations, approval_note, image,
                        approval_result, decision, reason, proposed_order, tabs,
                        history_table, home_question])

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
            new_history.extend(_voyant_messages(question_text))

            order = result.get("proposed_order")
            can_approve = user.get("role") == "admin" and bool(order)
            note = ""
            if result.get("proposed_action") and not order:
                note = "Une action est proposée mais sans brouillon exploitable."
            elif order and not can_approve:
                note = "Demande transmise : en attente de la décision de l’administrateur."
            return (
                new_history,
                "",
                _citation_html(result.get("citations") or [], user.get("token", "")),
                order,
                gr.update(visible=can_approve),
                note,
            )

        ask_outputs = [chatbot, question, citations, proposed_order, approve_button, approval_note]
        ask_inputs = [question, image, session, chat]
        for trigger in (ask_button.click, question.submit):
            trigger(on_ask, inputs=ask_inputs, outputs=ask_outputs)
        for trigger in (home_send.click, home_question.submit):
            trigger(lambda text: (text, "", gr.Tabs(selected="assistant")),
                    inputs=[home_question], outputs=[question, home_question, tabs]
                    ).then(on_ask, inputs=ask_inputs, outputs=ask_outputs)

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
