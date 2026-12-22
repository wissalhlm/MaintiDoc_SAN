from src.agents.tools import execute_tools, plan_tools
from src.agents.workflow import run_agent
from src.common.models import AnswerStatus, GeneratedAnswer
from src.retrieval.retrieval import RetrievalResult


class EmptyRetriever:
    def hybrid_search(self, question, visual_query=None, roles=None, top_pages=None):
        return RetrievalResult(query=question, visual_query=visual_query or question,
                               text_candidates=[], image_candidates=[], selected=[], images=[],
                               page_ranking=[])


class OperationalGenerator:
    def generate(self, question, selected, operational_context=None, prefer_vision=False, user_images=None):
        assert operational_context
        return GeneratedAnswer(status=AnswerStatus.ANSWERED,
                               answer="Réponse fondée sur les données opérationnelles simulées.",
                               citations=[], uncertainties=[])


class FakeRuntime:
    def __init__(self, settings):
        self.settings = settings
        self.retriever = EmptyRetriever()
        self.generator = OperationalGenerator()


def test_plan_tools_detects_history_tickets_and_ticket_creation(tmp_settings):
    planned = plan_tools("Historique de VEH-2000 et tickets ouverts", ["technician"], tmp_settings)
    names = [t["name"] for t in planned]
    assert "get_vehicle_history" in names
    assert "get_open_repair_orders" in names

    prepared = plan_tools("Prépare un ticket pour VEH-2000 : surchauffe moteur", ["technician"], tmp_settings)
    assert any(t["name"] == "prepare_repair_order" for t in prepared)


def test_execute_tools_denies_invalid_roles(tmp_settings):
    planned = plan_tools("Historique de VEH-2000", ["technician"], tmp_settings)
    results = execute_tools(planned, tmp_settings, roles=[])
    assert results and all(not r["ok"] for r in results)


def test_workflow_uses_equipment_history_tool(tmp_settings):
    out = run_agent(FakeRuntime(tmp_settings), "Quel est l'historique de VEH-2000 ?",
                    user_roles=["technician"], actor="tech")
    assert out["status"] == "answered"
    history = [r for r in out["tool_results"] if r["tool"] == "get_vehicle_history"]
    assert history and history[0]["ok"]
    assert history[0]["data"]["ok"] is True
    assert any("outils MCP" in step for step in out["steps"])


def test_workflow_prepares_repair_order_draft_only(tmp_settings):
    out = run_agent(FakeRuntime(tmp_settings), "Prépare un ticket pour VEH-2000 : surchauffe moteur",
                    user_roles=["technician"], actor="tech")
    prepared = [r for r in out["tool_results"] if r["tool"] == "prepare_repair_order"]
    assert prepared and prepared[0]["ok"]
    draft = prepared[0]["data"]
    assert draft["status"] == "pending_approval"
    assert draft["vehicle_id"] == "VEH-2000"
    # Brouillon persisté dans la file de revue (ticket TKT-…), pas de création réelle.
    assert draft["draft_id"].startswith("TKT-")
    assert draft["ticket_id"] == draft["draft_id"]
    assert out["status"] == "answered"
