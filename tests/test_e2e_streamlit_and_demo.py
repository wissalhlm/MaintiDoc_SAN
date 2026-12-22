"""Test de bout en bout (E2E) dans l'interface Streamlit via AppTest + Scénario de démonstration 1..10.

Exécute réellement `app.py` via `streamlit.testing.v1.AppTest` et déroule les 10 étapes
du scénario de démonstration demandé :
1. Importer un document automobile du corpus marocain.
2. Indexer son contenu.
3. Poser une question sur une information présente dans le document.
4. Vérifier la réponse et les citations.
5. Demander l'historique d'un équipement.
6. Consulter les tickets ouverts.
7. Demander la création d'un ticket.
8. Vérifier que le système présente un récapitulatif et attend une validation.
9. Confirmer la création.
10. Vérifier que le ticket apparaît dans les données de démonstration.
"""
from __future__ import annotations

import os
import shutil
from pathlib import Path

from streamlit.testing.v1 import AppTest

from config.settings import Settings, get_settings
from src.services.runtime import MaintiDocRuntime

PROJECT_ROOT = Path(__file__).resolve().parent.parent
AUTO_PDF = (
    PROJECT_ROOT / "data" / "documents" / "automobile"
    / "Sonde lambda - Contrôle, dépannage et remplacement _ HELLA.pdf"
)


def test_full_10_step_demo_scenario_end_to_end(tmp_path: Path):
    settings = Settings(
        project_root=tmp_path,
        data_dir=tmp_path / "data",
        storage_dir=tmp_path / "storage",
        documents_dir=tmp_path / "documents",
        processed_dir=tmp_path / "storage" / "processed",
        images_dir=tmp_path / "storage" / "images",
        qdrant_path=tmp_path / "storage" / "qdrant",
        tickets_dir=tmp_path / "storage" / "tickets",
        audit_log_path=tmp_path / "storage" / "audit.jsonl",
        auth_users_path=tmp_path / "storage" / "auth_users.json",
        mcp_data_dir=tmp_path / "storage" / "mcp",
        text_embedder="hashing",
        visual_embedder="fallback",
    )
    settings.ensure_dirs()

    # Étape 1 : Importer un document automobile dans data/documents
    imported_pdf = settings.documents_dir / AUTO_PDF.name
    shutil.copyfile(AUTO_PDF, imported_pdf)
    assert imported_pdf.exists()

    rt = MaintiDocRuntime(settings=settings)

    # Étape 2 : Indexer son contenu dans Qdrant
    idx_report = rt.indexing.index_pdf(imported_pdf, document_id="AUTO-CAP-TEST")
    assert idx_report["status"] == "indexed"
    assert idx_report["qdrant_points"]["text"] > 0
    assert idx_report["qdrant_points"]["visual"] > 0

    # Étape 3 & 4 : Poser une question automobile et vérifier la réponse + citations
    ans_manual = rt.ask("Comment contrôler le fonctionnement d'une sonde lambda ?")
    assert ans_manual["status"] == "answered"
    assert len(ans_manual["citations"]) >= 1
    assert all(c["valid"] for c in ans_manual["citation_checks"])

    # Étape 5 : Demander l'historique d'un véhicule
    ans_hist = rt.ask("Quel est l'historique des interventions du véhicule VEH-2000 ?")
    assert ans_hist["intent"] == "equipment_history"
    assert ans_hist["status"] == "answered"
    assert "EVT-0002" in ans_hist["answer"]

    # Étape 6 : Consulter les tickets ouverts (ordres de réparation, base SQLite fictive)
    ans_open = rt.ask("Quels sont les tickets ouverts ?")
    assert ans_open["intent"] == "open_tickets"
    assert ans_open["status"] == "answered"
    initial_tickets = ans_open["mcp_payload"]["tickets"]
    assert any(t.get("order_id") == "TKT-1001" or t.get("ticket_id") == "TKT-1001" for t in initial_tickets)

    # Étape 7 & 8 : Demander la création d'un ordre de réparation -> récapitulatif + attente validation
    ans_prep = rt.ask(
        "Créer un ticket pour VEH-2000 : remplacement sonde lambda amont suite à défaut DTC P0135"
    )
    assert ans_prep["intent"] == "ticket_preparation"
    assert ans_prep["status"] == "awaiting_human_validation"
    assert "Récapitulatif" in ans_prep["answer"]
    draft = ans_prep["ticket_draft"]
    # Le brouillon est pending_approval : aucun ordre "open" n'est créé sans validation.
    open_tickets = rt.mcp_client.get_open_tickets()["tickets"]
    open_ids_before = {t["ticket_id"] for t in open_tickets}
    assert draft["ticket_id"].startswith("DRAFT-")
    assert draft["ticket_id"] not in open_ids_before

    # Étape 9 : Confirmer humainement la création (create_repair_order via MCP + jeton HMAC)
    created = rt.confirm_ticket_creation(draft)
    assert created["ok"] is True
    new_id = created["ticket"]["ticket_id"]
    assert new_id.startswith("TKT-")

    # Étape 10 : Vérifier que l'ordre apparaît dans les données de démonstration via MCP
    open_after = rt.mcp_client.get_open_tickets("VEH-2000")
    ids_after = [t["ticket_id"] for t in open_after["tickets"]]
    assert new_id in ids_after
    assert created["ticket"]["status"] == "open"

    rt.close()


def test_streamlit_ui_renders_and_interacts_without_exception(tmp_path: Path):
    """Exécute réellement l'interface Streamlit (`app.py`) et vérifie ses 4 espaces et interactions."""
    # Smoke test UI : on force le LLM extractif local et un Qdrant temporaire pour
    # rester rapide, déterministe et compatible avec une app déjà lancée.
    old_qdrant_path = os.environ.get("MAINTIDOC_QDRANT_PATH")
    old_documents_dir = os.environ.get("MAINTIDOC_DOCUMENTS_DIR")
    old_llm_model = os.environ.get("MAINTIDOC_LLM_MODEL")
    os.environ["MAINTIDOC_QDRANT_PATH"] = str(tmp_path / "qdrant")
    # Modèle LLM volontairement inexistant : force le repli extractif local,
    # ce qui garde le test UI rapide et déterministe.
    os.environ["MAINTIDOC_LLM_MODEL"] = "modele-inexistant-test"
    # Corpus minimal et déterministe : un seul PDF automobile dans un dossier temporaire.
    ui_docs = tmp_path / "documents_ui"
    ui_docs.mkdir()
    shutil.copyfile(AUTO_PDF, ui_docs / AUTO_PDF.name)
    os.environ["MAINTIDOC_DOCUMENTS_DIR"] = str(ui_docs)
    get_settings.cache_clear()
    try:
        at = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=300)
        at.run()
        assert not at.exception, f"Exception au démarrage Streamlit : {at.exception}"

        # Cliquer sur l'indexation du document automobile local dans l'Espace 1
        at.button(key="btn_index_local").click().run()
        assert not at.exception, f"Exception lors de l'indexation UI : {at.exception}"

        # Soumettre une question automobile dans le chat de l'Espace 2
        at.chat_input[0].set_value(
            "Comment contrôler le fonctionnement d'une sonde lambda ?"
        ).run()
        assert not at.exception, f"Exception lors d'une question chat : {at.exception}"
        assert len(at.session_state["chat_history"]) == 1
        assert at.session_state["chat_history"][0]["result"]["status"] == "answered"

        # Demander la préparation d'un ordre de réparation depuis le chat -> pending_ticket_draft en attente
        at.chat_input[0].set_value(
            "Préparer un ticket pour VEH-2000 : Contrôle connectique suite à défaut DTC P0135 récurrent"
        ).run()
        assert not at.exception
        assert at.session_state["pending_ticket_draft"] is not None

        # Refuser la création dans l'UI pour ne pas polluer les données par défaut du projet
        at.button(key="chat_cancel_ticket").click().run()
        assert not at.exception
        assert at.session_state["pending_ticket_draft"] is None
    finally:
        if old_qdrant_path is None:
            os.environ.pop("MAINTIDOC_QDRANT_PATH", None)
        else:
            os.environ["MAINTIDOC_QDRANT_PATH"] = old_qdrant_path
        if old_documents_dir is None:
            os.environ.pop("MAINTIDOC_DOCUMENTS_DIR", None)
        else:
            os.environ["MAINTIDOC_DOCUMENTS_DIR"] = old_documents_dir
        if old_llm_model is None:
            os.environ.pop("MAINTIDOC_LLM_MODEL", None)
        else:
            os.environ["MAINTIDOC_LLM_MODEL"] = old_llm_model
        get_settings.cache_clear()
