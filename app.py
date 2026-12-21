"""Interface web Streamlit MaintiDoc — Plateforme RAG multimodale et agentique (droit marocain).

Quatre espaces fonctionnels (périmètre étapes 1 à 4) :
1. Documents : importation PDF, extraction/indexation Qdrant, état et inventaire.
2. Assistant documentaire : conversation agentique LangGraph, citations et preuves.
3. Historique des équipements : sélection d'équipement et consultation via MCP.
4. Tickets de maintenance : tickets ouverts via MCP, préparation, récapitulatif et validation humaine explicite.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

from src.services.runtime import MaintiDocRuntime

st.set_page_config(
    page_title="MaintiDoc — RAG Multimodal & Agentique (Droit marocain)",
    page_icon="🛠️",
    layout="wide",
)


@st.cache_resource(show_spinner="Initialisation de MaintiDoc (Qdrant, Embedders, LLM, MCP, LangGraph)...")
def get_runtime() -> MaintiDocRuntime:
    return MaintiDocRuntime()


def _init_session_state() -> None:
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []
    if "pending_ticket_draft" not in st.session_state:
        st.session_state.pending_ticket_draft = None
    if "last_created_ticket" not in st.session_state:
        st.session_state.last_created_ticket = None
    if "last_index_report" not in st.session_state:
        st.session_state.last_index_report = None


def render_sidebar(rt: MaintiDocRuntime) -> None:
    inv = rt.indexing.inventory()
    with st.sidebar:
        st.markdown("## 🛠️ MaintiDoc")
        st.caption("Assistant multimodal & agentique — droit marocain (Étapes 1 à 4)")
        st.divider()
        st.markdown("### État technique actif")
        st.write(f"- **Stockage Qdrant :** `{rt.settings.qdrant_path.name}/` (persistant)")
        st.write(
            f"- **Points indexés :** `{inv['qdrant_points']['text']}` texte / "
            f"`{inv['qdrant_points']['visual']}` visuel"
        )
        st.write(f"- **Embedder texte :** `{inv['text_embedder']}`")
        st.write(f"- **Embedder visuel :** `{inv['visual_embedder']}`")
        st.write(f"- **Modèle LLM :** `{getattr(rt.llm, 'name', 'inconnu')}` (`{rt.settings.ollama_model}`)")
        st.write(f"- **OCR Tesseract :** `{'actif' if inv['ocr_available'] else 'non installé (optionnel)'}`")
        st.write("- **Serveur MCP :** `stdio / FastMCP` (lecture & écriture séparées)")
        st.divider()
        st.info(
            "Données d'équipement, d'historique et de tickets : **fictives** "
            "(environnement pédagogique `SAN-LAB 2000`).\n\n"
            "🔒 **Règle active :** aucun ticket n'est créé sans validation humaine explicite."
        )


def render_documents_tab(rt: MaintiDocRuntime) -> None:
    st.subheader("📄 Espace 1 — Gestion et indexation des documents PDF juridiques")
    st.caption(
        "Extraction PyMuPDF (textes, tableaux, schémas), indexation séparée texte/visuel dans Qdrant "
        "et détection SHA-256 pour éviter toute réindexation inutile."
    )

    col_up, col_existing = st.columns(2)

    with col_up:
        st.markdown("#### Importer un nouveau document PDF")
        uploaded = st.file_uploader("Sélectionner un fichier PDF", type=["pdf"], key="pdf_uploader")
        doc_id_up = st.text_input("Identifiant documentaire", value="JUR-001", key="doc_id_upload")
        force_up = st.checkbox("Forcer la réindexation si déjà présent", value=False, key="force_upload")
        if st.button("Importer et indexer le PDF importé", type="primary", disabled=uploaded is None):
            target = rt.settings.documents_dir / uploaded.name
            target.write_bytes(uploaded.getvalue())
            with st.spinner("Extraction et indexation dans Qdrant en cours..."):
                report = rt.indexing.index_pdf(target, document_id=doc_id_up.strip() or "JUR-001",
                                               force_reindex=force_up)
            st.session_state.last_index_report = report
            st.rerun()

    with col_existing:
        st.markdown("#### Documents présents dans `data/documents/`")
        pdfs = sorted(rt.settings.documents_dir.rglob("*.pdf"))
        if not pdfs:
            st.warning("Aucun PDF trouvé dans `data/documents/`.")
        else:
            selected_pdf = st.selectbox(
                "Choisir un document local",
                options=pdfs,
                format_func=lambda p: str(p.relative_to(rt.settings.documents_dir)),
                key="local_pdf_select",
            )
            doc_id_local = st.text_input("Identifiant du document local", value="JUR-001", key="doc_id_local")
            force_local = st.checkbox("Forcer la réindexation complète", value=False, key="force_local")
            if st.button("Extraire et indexer ce document", key="btn_index_local"):
                with st.spinner(f"Traitement séquentiel de {selected_pdf.name}..."):
                    report = rt.indexing.index_pdf(
                        selected_pdf,
                        document_id=doc_id_local.strip() or "JUR-001",
                        force_reindex=force_local,
                    )
                st.session_state.last_index_report = report
                st.rerun()

    if st.session_state.last_index_report:
        rep = st.session_state.last_index_report
        if rep["status"] == "skipped_already_indexed":
            st.info(
                f"ℹ️ **{rep['document_name']}** est déjà indexé dans Qdrant "
                f"(SHA-256 `{rep['document_sha256'][:16]}…`) — aucune réindexation inutile effectuée."
            )
        else:
            st.success(
                f"✅ **{rep['document_name']}** indexé avec succès — "
                f"`{rep['upserted']['text']}` vecteurs texte/tableaux et "
                f"`{rep['upserted']['visual']}` vecteurs visuels enregistrés dans Qdrant."
            )

    st.divider()
    inv = rt.indexing.inventory()
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Documents indexés (Qdrant)", len(inv["indexed_documents"]))
    m2.metric("Chunks de texte", inv["totals"]["texts"])
    m3.metric("Tableaux extraits", inv["totals"]["tables"])
    m4.metric("Images / schémas extraits", inv["totals"]["images"])

    if inv["indexed_documents"]:
        st.markdown("#### Documents persistés dans Qdrant")
        st.dataframe(pd.DataFrame(inv["indexed_documents"]), use_container_width=True, hide_index=True)

    elements = inv["elements"]
    if elements:
        st.markdown("#### Inventaire détaillé des éléments extraits (textes, tableaux, images)")
        sub_t, sub_tab, sub_img = st.tabs([
            f"📝 Textes ({inv['totals']['texts']})",
            f"📊 Tableaux ({inv['totals']['tables']})",
            f"🖼️ Images & Schémas ({inv['totals']['images']})",
        ])
        with sub_t:
            rows_t = [
                {"ID": e.element_id, "Doc": e.document_id, "Page": e.page, "Aperçu": e.text[:220] + "…"}
                for e in elements if e.modality == "text"
            ]
            st.dataframe(pd.DataFrame(rows_t), use_container_width=True, hide_index=True)
        with sub_tab:
            rows_tb = [
                {"ID": e.element_id, "Doc": e.document_id, "Page": e.page, "Contenu": e.text[:260]}
                for e in elements if e.modality == "table"
            ]
            st.dataframe(pd.DataFrame(rows_tb), use_container_width=True, hide_index=True)
        with sub_img:
            imgs = [e for e in elements if e.modality == "image"]
            cols = st.columns(3)
            for idx, im_el in enumerate(imgs):
                with cols[idx % 3]:
                    p = Path(im_el.image_path)
                    if p.exists():
                        st.image(
                            str(p),
                            caption=f"{im_el.element_id} — Page {im_el.page} {im_el.figure_id} ({im_el.width}x{im_el.height})",
                            use_column_width=True,
                        )


def render_assistant_tab(rt: MaintiDocRuntime) -> None:
    st.subheader("🤖 Espace 2 — Assistant documentaire & agentique (LangGraph)")
    st.caption(
        "Posez une question juridique sur le corpus marocain, demandez l'historique d'un équipement, "
        "les tickets ouverts ou la préparation d'un ticket. Le graphe LangGraph route automatiquement la demande."
    )

    with st.expander("💡 Exemples de questions rapides pour la démonstration", expanded=False):
        ex_cols = st.columns(2)
        examples = [
            "Quelle durée de conservation des documents prévoit la loi n° 43-05 ?",
            "Que modifie la loi n° 12-18 au Code pénal marocain ?",
            "Quel est l'historique des interventions de l'équipement SAN-LAB-2000 ?",
            "Quels sont les tickets de maintenance ouverts actuellement ?",
            "Préparer un ticket pour SAN-LAB-2000 : Alerte AL-04 capacité volume VOL-DB à 91 %, vérification tendance requise",
        ]
        for i, ex in enumerate(examples):
            if ex_cols[i % 2].button(ex, key=f"ex_btn_{i}"):
                st.session_state["prefill_question"] = ex

    for turn_idx, item in enumerate(st.session_state.chat_history):
        with st.chat_message("user"):
            st.markdown(item["query"])
        with st.chat_message("assistant"):
            res = item["result"]
            badge = f"**Intention :** `{res.get('intent')}` | **Statut :** `{res.get('status')}`"
            st.caption(badge)
            st.markdown(res.get("answer", ""))

            citations = res.get("citations") or []
            if citations:
                cit_str = " · ".join(f"`{c['id']}` (p. {c['page']})" for c in citations)
                st.markdown(f"📌 **Citations vérifiées :** {cit_str}")

            uncertainties = res.get("uncertainties") or []
            if uncertainties:
                st.caption("ℹ️ Notes / limites : " + " | ".join(uncertainties))

            evidence = res.get("evidence") or []
            steps = res.get("steps_trace") or []
            if evidence or steps:
                with st.expander("🔍 Consulter les preuves utilisées et la trace du workflow LangGraph"):
                    if steps:
                        st.markdown("**Trace des nœuds LangGraph :**")
                        for s in steps:
                            st.code(s, language="text")
                    if evidence:
                        st.markdown("**Preuves sélectionnées (RRF + reranker) :**")
                        for ev in evidence:
                            st.markdown(
                                f"- **`{ev['id']}`** (page {ev['page']}, type `{ev['type']}`, "
                                f"score `{ev.get('rerank_score', 0)}`) : {ev.get('content', '')[:450]}"
                            )
                            if ev.get("type") == "image" and ev.get("image_path") and Path(ev["image_path"]).exists():
                                st.image(ev["image_path"], width=360, caption=f"Preuve visuelle {ev['id']} (p. {ev['page']})")

    # Si un brouillon de ticket a été préparé depuis le chat, afficher les boutons de validation humaine
    if st.session_state.pending_ticket_draft:
        draft = st.session_state.pending_ticket_draft
        st.warning(
            f"🛑 **Validation humaine requise** avant création du ticket sur `{draft['equipment_id']}` : "
            f"**{draft['title']}** (priorité `{draft['priority']}`)."
        )
        c_ok, c_ko = st.columns(2)
        if c_ok.button("✅ Confirmer explicitement la création du ticket (MCP)", key="chat_confirm_ticket", type="primary"):
            created = rt.confirm_ticket_creation(draft)
            st.session_state.pending_ticket_draft = None
            st.session_state.last_created_ticket = created
            if created.get("ok"):
                t = created["ticket"]
                st.success(f"Ticket **{t['ticket_id']}** enregistré via MCP (`status={created.get('status')}`).")
            else:
                st.error(f"Échec création MCP : {created.get('error')}")
        if c_ko.button("❌ Refuser et annuler ce brouillon", key="chat_cancel_ticket"):
            st.session_state.pending_ticket_draft = None
            st.info("Brouillon annulé : aucun ticket n'a été créé.")
            st.rerun()

    prompt = st.chat_input("Posez votre question juridique, sur l'historique ou les tickets...")
    if "prefill_question" in st.session_state and not prompt:
        prompt = st.session_state.pop("prefill_question")

    if prompt:
        with st.spinner("Exécution du workflow LangGraph..."):
            result = rt.ask(prompt)
        st.session_state.chat_history.append({"query": prompt, "result": result})
        if result.get("status") == "awaiting_human_validation" and result.get("ticket_draft"):
            st.session_state.pending_ticket_draft = result["ticket_draft"]
        st.rerun()


def render_history_tab(rt: MaintiDocRuntime) -> None:
    st.subheader("🗂️ Espace 3 — Historique des équipements (via MCP)")
    st.caption("Consultation en lecture seule via l'outil MCP `get_equipment_history()` sur la base de démonstration fictive.")

    equipments = rt.demo_db.list_equipment()
    eq_options = [e["equipment_id"] for e in equipments]
    selected_eq = st.selectbox("Sélectionner un équipement SAN", options=eq_options, key="hist_eq_select")

    if st.button("Consulter l'historique via MCP", type="primary", key="btn_fetch_history"):
        st.session_state["last_history_mcp"] = rt.mcp_client.get_equipment_history(selected_eq)

    # Chargement initial automatique pour une ergonomie immédiate
    if "last_history_mcp" not in st.session_state or (
        st.session_state["last_history_mcp"].get("equipment", {}).get("equipment_id") != selected_eq
    ):
        st.session_state["last_history_mcp"] = rt.mcp_client.get_equipment_history(selected_eq)

    payload = st.session_state["last_history_mcp"]
    if not payload.get("ok"):
        st.error(payload.get("error", "Erreur MCP inconnue"))
        return

    eq = payload["equipment"]
    st.markdown(
        f"**Équipement :** `{eq['equipment_id']}` — {eq['name']} | **Site :** {eq['site']} | "
        f"**Contrôleurs :** {', '.join(eq['controllers'])} | **Fabrics :** {', '.join(eq['fabrics'])}"
    )
    interventions = payload.get("interventions") or []
    if interventions:
        st.dataframe(pd.DataFrame(interventions), use_container_width=True, hide_index=True)
    else:
        st.info("Aucune intervention enregistrée pour cet équipement dans la base de démonstration.")


def render_tickets_tab(rt: MaintiDocRuntime) -> None:
    st.subheader("🎫 Espace 4 — Tickets de maintenance (MCP + Validation humaine)")
    st.caption(
        "Consultation via `get_open_tickets()` et création contrôlée via `create_ticket(...)` "
        "avec étape obligatoire de récapitulatif et confirmation humaine."
    )

    # 1. Consultation des tickets ouverts via MCP
    col_head, col_btn = st.columns([4, 1])
    with col_head:
        st.markdown("#### Tickets actuellement ouverts (lecture MCP)")
    with col_btn:
        if st.button("🔄 Actualiser (MCP)", key="btn_refresh_tickets"):
            st.rerun()

    open_res = rt.mcp_client.get_open_tickets()
    if open_res.get("ok"):
        tickets = open_res.get("tickets") or []
        if tickets:
            display_cols = ["ticket_id", "equipment_id", "priority", "status", "title", "description", "created_at"]
            df_t = pd.DataFrame(tickets)
            cols_present = [c for c in display_cols if c in df_t.columns]
            st.dataframe(df_t[cols_present], use_container_width=True, hide_index=True)
        else:
            st.info("Aucun ticket ouvert.")
    else:
        st.error(f"Erreur MCP : {open_res.get('error')}")

    if st.session_state.last_created_ticket:
        last = st.session_state.last_created_ticket
        if last.get("ok"):
            tk = last["ticket"]
            if last.get("deduplicated"):
                st.warning(
                    f"♻️ Doublon évité : le ticket ouvert existant **{tk['ticket_id']}** a été conservé "
                    "(aucune création en double)."
                )
            else:
                st.success(f"✅ Dernier ticket créé après validation humaine : **{tk['ticket_id']}** (`{tk['title']}`).")

    st.divider()
    # 2. Formulaire de préparation d'un ticket (étape 1 : brouillon, sans création)
    st.markdown("#### Préparer un nouveau ticket de maintenance")
    equipments = [e["equipment_id"] for e in rt.demo_db.list_equipment()]
    with st.form("prepare_ticket_form"):
        f_eq = st.selectbox("Équipement concerné *", options=equipments)
        f_prio = st.selectbox("Priorité *", options=["low", "medium", "high", "critical"], index=1)
        f_title = st.text_input("Titre court de l'intervention *", placeholder="Ex: Alerte AL-04 sur volume VOL-DB")
        f_desc = st.text_area(
            "Description détaillée / constats *",
            placeholder="Ex: Seuil de capacité dépassé (91 %), analyse de tendance et libération d'espace à planifier.",
        )
        f_ev = st.text_input("Identifiants de preuves du manuel (optionnel, séparés par des virgules)",
                             placeholder="Ex: P04-TAB01, AL-04")
        submitted = st.form_submit_button("1️⃣ Préparer et afficher le récapitulatif (sans créer)")

    if submitted:
        ev_list = [x.strip() for x in f_ev.split(",") if x.strip()]
        prep = rt.prepare_ticket_form(
            equipment_id=f_eq,
            title=f_title,
            description=f_desc,
            priority=f_prio,
            evidence_ids=ev_list,
        )
        prev = prep["preview_response"]
        if prev.get("status") == "missing_or_invalid_fields" or prev.get("status") == "unknown_equipment":
            st.error(prev.get("error", "Champs invalides."))
        else:
            st.session_state.pending_ticket_draft = prep["draft"]
            st.session_state.last_created_ticket = None

    # 3. Étape 2 : Récapitulatif + Confirmation ou Refus explicite
    if st.session_state.pending_ticket_draft:
        draft = st.session_state.pending_ticket_draft
        st.markdown("#### 📋 Récapitulatif avant création — Validation humaine obligatoire")
        st.json({
            "equipment_id": draft["equipment_id"],
            "title": draft["title"],
            "description": draft["description"],
            "priority": draft["priority"],
            "evidence_ids": draft.get("evidence_ids", []),
            "idempotency_key": draft["idempotency_key"],
            "statut_actuel": "EN_ATTENTE_VALIDATION_HUMAINE (non créé)",
        })
        if draft.get("potential_duplicate_ticket_id"):
            st.warning(
                f"⚠️ Un ticket ouvert similaire existe déjà : **{draft['potential_duplicate_ticket_id']}**. "
                "La prévention anti-doublon MCP bloquera une création redondante."
            )

        b_yes, b_no = st.columns(2)
        if b_yes.button("✅ Confirmer la création du ticket", type="primary", key="form_confirm_btn"):
            res_create = rt.confirm_ticket_creation(draft)
            st.session_state.pending_ticket_draft = None
            st.session_state.last_created_ticket = res_create
            st.rerun()
        if b_no.button("❌ Refuser / Annuler la création", key="form_reject_btn"):
            st.session_state.pending_ticket_draft = None
            st.info("Création refusée par l'opérateur : aucune écriture effectuée.")
            st.rerun()

    with st.expander("📜 Journal de traçabilité des appels MCP de la session"):
        if rt.mcp_client.traces:
            st.dataframe(pd.DataFrame([t.to_dict() for t in rt.mcp_client.traces]),
                         use_container_width=True, hide_index=True)
        else:
            st.caption("Aucun appel MCP enregistré dans cette session.")


def main() -> None:
    _init_session_state()
    rt = get_runtime()
    render_sidebar(rt)

    st.title("🛠️ MaintiDoc — Assistant RAG multimodal & agentique (droit marocain)")
    t1, t2, t3, t4 = st.tabs([
        "📄 1. Documents",
        "🤖 2. Assistant documentaire",
        "🗂️ 3. Historique équipements",
        "🎫 4. Tickets de maintenance",
    ])
    with t1:
        render_documents_tab(rt)
    with t2:
        render_assistant_tab(rt)
    with t3:
        render_history_tab(rt)
    with t4:
        render_tickets_tab(rt)


if __name__ == "__main__":
    main()
