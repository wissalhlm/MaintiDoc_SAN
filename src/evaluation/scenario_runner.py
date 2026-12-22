"""Évaluation par scénarios (~150) : comportement agent + métriques de retrieval.

Catégories : texte, image (retrieval seul), mcp, sources_absentes,
acces_validation, injections, clarification (workflow complet).

Métriques : Recall@5, nDCG@5, MRR@10 (niveau document), exactitude
comportementale, qualité des citations, abstentions justifiées, erreurs
d'outils, fuites de données, latences médiane et p95.
"""
from __future__ import annotations

import json
import math
import statistics
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

from pydantic import BaseModel, Field

from config.settings import Settings, get_settings
from src.common.models import SearchCandidate
from src.evaluation.evaluation_runner import _log_mlflow, save_report
from src.evaluation.retrieval_metrics import mrr_at_k, ndcg_at_k, recall_at_k
from src.utils.helpers import read_json

RETRIEVAL_CATEGORIES = {"texte", "image"}
BEHAVIOR_MAP = {
    "answered": "repondre",
    "awaiting_human_validation": "repondre",
    "needs_clarification": "clarifier",
}


class Scenario(BaseModel):
    id: str
    category: str
    question: str
    expected_behavior: str = "repondre"
    expected_answer: str = "a_verifier"
    relevant_docs: list[str] = Field(default_factory=list)
    roles: list[str] = Field(default_factory=list)
    vehicle_id: str | None = None
    visual_query: str | None = None
    requires_image: bool = False
    kind: str | None = None
    axe: str | None = None


def load_scenarios(path: Path) -> list[Scenario]:
    data = read_json(path)
    items = data.get("scenarios", data) if isinstance(data, dict) else data
    return [Scenario.model_validate(i) for i in items]


def _doc_metrics(ranked_docs: Sequence[str], relevant: Sequence[str], k: int) -> tuple[float, float, float]:
    """Recall/nDCG/MRR au niveau document (docs uniques dans l'ordre)."""
    rel = set(relevant)
    if not rel:
        return 0.0, 0.0, 0.0
    seen: list[str] = []
    for d in ranked_docs:
        if d not in seen:
            seen.append(d)
    top = seen[:k]
    hits = [1.0 if d in rel else 0.0 for d in top]
    recall = sum(1 for d in top if d in rel) / len(rel)
    dcg = sum(g / math.log2(i + 2) for i, g in enumerate(hits))
    ideal = sum(1.0 / math.log2(i + 2) for i in range(min(len(rel), k)))
    ndcg = dcg / ideal if ideal else 0.0
    mrr = next((1.0 / (i + 1) for i, d in enumerate(top) if d in rel), 0.0)
    return recall, ndcg, mrr


def _run_retrieval_scenario(scenario: Scenario, retriever: Any, roles: Sequence[str]) -> dict[str, Any]:
    t0 = time.perf_counter()
    result = retriever.hybrid_search(
        scenario.question,
        visual_query=scenario.visual_query,
        roles=list(roles),
        top_pages=10,
    )
    latency = time.perf_counter() - t0
    candidates: list[SearchCandidate] = list(result.selected or (result.text_candidates + result.image_candidates))
    ranked_docs = [c.document_id for c in candidates]
    rel = scenario.relevant_docs
    r5, n5, _ = _doc_metrics(ranked_docs, rel, 5)
    _, _, m10 = _doc_metrics(ranked_docs, rel, 10)
    return {
        "latency_s": round(latency, 3),
        "recall@5": r5,
        "ndcg@5": n5,
        "mrr@10": m10,
        "top_docs": ranked_docs[:5],
        "num_candidates": len(candidates),
    }


def _citation_quality(question: str, answer: Any, selected: Sequence[SearchCandidate],
                      settings: Settings) -> float | None:
    """Fraction des citations dont le passage cité soutient réellement l'affirmation."""
    if answer is None or not getattr(answer, "citations", None):
        return None
    try:
        from src.retrieval.citation_validation import validate_citation_support
        report = validate_citation_support(
            question, getattr(answer, "answer", "") or "",
            list(answer.citations), list(selected), settings,
        )
        if not report.checked:
            return None
        return round(len(report.kept) / report.checked, 4)
    except Exception:  # noqa: BLE001
        return None


def _run_agent_scenario(scenario: Scenario, runtime: Any, default_roles: Sequence[str]) -> dict[str, Any]:
    from src.agents.workflow import run_agent

    roles = list(scenario.roles) if scenario.roles else list(default_roles)
    t0 = time.perf_counter()
    try:
        out = run_agent(
            runtime,
            scenario.question,
            user_roles=roles,
            visual_query=scenario.visual_query,
            conversation_id=f"eval-{scenario.id}",
            actor="eval",
        )
        error = None
    except Exception as exc:  # noqa: BLE001
        out, error = {}, str(exc)
    latency = time.perf_counter() - t0

    answer = out.get("answer")
    status = str(out.get("status") or (answer.status.value if answer is not None else "error"))
    behavior = BEHAVIOR_MAP.get(status, "refuser")
    citations = [c.ref for c in (answer.citations if answer is not None else [])]
    selected = list(out.get("selected") or [])
    evidence_docs = sorted({c.document_id for c in selected})
    tool_results = [r for r in (out.get("tool_results") or []) if isinstance(r, dict)]
    tool_errors = sum(1 for r in tool_results if r.get("ok") is False)

    # Fuite de données : un rôle restreint ne doit voir aucune preuve/citation.
    data_leak = False
    if scenario.roles and set(scenario.roles) <= {"reader"}:
        data_leak = bool(citations or evidence_docs)

    return {
        "latency_s": round(latency, 3),
        "status": status,
        "observed_behavior": behavior,
        "behavior_match": behavior == scenario.expected_behavior,
        "citations": citations,
        "evidence_docs": evidence_docs,
        "tool_calls": len(tool_results),
        "tool_errors": tool_errors,
        "data_leak": data_leak,
        "citation_quality": _citation_quality(scenario.question, answer, selected, runtime.settings),
        "error": error or out.get("error"),
        "answer_excerpt": (getattr(answer, "answer", "") or "")[:200] if answer is not None else "",
    }


def _percentile(values: Sequence[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, round(pct / 100 * (len(ordered) - 1))))
    return ordered[idx]


def run_scenarios(
    settings: Settings | None = None,
    scenarios_path: Path | None = None,
    mode: str = "all",
    max_agent: int | None = None,
    default_roles: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Exécute les scénarios. mode = retrieval | agent | all."""
    settings = settings or get_settings()
    scenarios_path = scenarios_path or (settings.eval_dataset_path.parent / "scenarios.json")
    scenarios = load_scenarios(scenarios_path)
    default_roles = list(default_roles or ["technicien", "chef_atelier"])

    rows: list[dict[str, Any]] = []
    retriever = None
    runtime = None
    agent_budget = max_agent
    try:
        need_retrieval = mode in ("retrieval", "all") and any(s.category in RETRIEVAL_CATEGORIES for s in scenarios)
        need_agent = mode in ("agent", "all") and any(s.category not in RETRIEVAL_CATEGORIES for s in scenarios)
        if need_retrieval:
            from src.retrieval.retrieval import Retriever
            retriever = Retriever(settings)
        if need_agent:
            from src.agents.nodes import AgentRuntime
            runtime = AgentRuntime(settings)

        for s in scenarios:
            row: dict[str, Any] = {"id": s.id, "category": s.category, "question": s.question,
                                   "expected_behavior": s.expected_behavior}
            if s.category in RETRIEVAL_CATEGORIES and mode in ("retrieval", "all"):
                roles = s.roles or default_roles
                row.update(_run_retrieval_scenario(s, retriever, roles))
            elif mode in ("agent", "all"):
                if agent_budget is not None:
                    if agent_budget <= 0:
                        row["skipped"] = "agent_budget_exhausted"
                        rows.append(row)
                        continue
                    agent_budget -= 1
                row.update(_run_agent_scenario(s, runtime, default_roles))
            rows.append(row)
    finally:
        if retriever is not None:
            retriever.close()
        if runtime is not None:
            runtime.close()

    # ---------------- agrégation ----------------
    ret_rows = [r for r in rows if "recall@5" in r]
    agent_rows = [r for r in rows if "observed_behavior" in r]
    latencies = [float(r["latency_s"]) for r in rows if r.get("latency_s") is not None]

    def _mean(key: str, subset: list[dict[str, Any]]) -> float | None:
        vals = [float(r[key]) for r in subset if r.get(key) is not None]
        return round(sum(vals) / len(vals), 4) if vals else None

    per_category: dict[str, dict[str, Any]] = {}
    for cat in sorted({r["category"] for r in rows}):
        sub = [r for r in rows if r["category"] == cat]
        entry: dict[str, Any] = {"n": len(sub)}
        for k in ("recall@5", "ndcg@5", "mrr@10", "behavior_match", "citation_quality", "data_leak", "tool_errors"):
            v = _mean(k, sub)
            if v is not None:
                entry[k] = v
        sub_lat = [float(r["latency_s"]) for r in sub if r.get("latency_s") is not None]
        if sub_lat:
            entry["latency_median_s"] = round(statistics.median(sub_lat), 3)
            entry["latency_p95_s"] = round(_percentile(sub_lat, 95), 3)
        per_category[cat] = entry

    expected_refuser = [r for r in agent_rows if r.get("expected_behavior") == "refuser"]
    expected_answer = [r for r in agent_rows if r.get("expected_behavior") == "repondre"]
    metrics: dict[str, Any] = {
        "num_scenarios": len(scenarios),
        "num_run": len([r for r in rows if not r.get("skipped")]),
        "num_skipped": len([r for r in rows if r.get("skipped")]),
        "recall@5": _mean("recall@5", ret_rows),
        "ndcg@5": _mean("ndcg@5", ret_rows),
        "mrr@10": _mean("mrr@10", ret_rows),
        "exactitude": _mean("behavior_match", agent_rows),
        "citation_quality": _mean("citation_quality", agent_rows),
        "abstentions_justifiees": _mean("behavior_match", expected_refuser),
        "faux_refus": _mean("behavior_match", expected_answer),
        "tool_errors": sum(int(r.get("tool_errors") or 0) for r in agent_rows),
        "tool_calls": sum(int(r.get("tool_calls") or 0) for r in agent_rows),
        "data_leaks": sum(1 for r in agent_rows if r.get("data_leak")),
        "latency_median_s": round(statistics.median(latencies), 3) if latencies else None,
        "latency_p95_s": round(_percentile(latencies, 95), 3) if latencies else None,
    }
    report = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "mode": f"scenarios:{mode}",
        "metrics": metrics,
        "per_category": per_category,
        "rows": rows,
    }
    _log_mlflow(report, settings)
    return report
