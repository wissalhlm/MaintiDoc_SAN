from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

from config.settings import Settings, get_settings
from src.common.models import SearchCandidate
from src.evaluation.answer_metrics import evaluate_answer
from src.evaluation.dataset import EvalQuestion, load_dataset
from src.evaluation.retrieval_metrics import evaluate_retrieval, mrr_at_k, ndcg_at_k, recall_at_k
from src.retrieval.retrieval import Retriever
from src.utils.helpers import write_json


def _candidate_is_relevant(candidate: SearchCandidate, question: EvalQuestion) -> bool:
    if question.relevant_refs and candidate.ref in question.relevant_refs:
        return True
    if question.relevant_pages and candidate.page in question.relevant_pages:
        return True
    return False


def _retrieved_refs(candidates: Sequence[SearchCandidate]) -> list[str]:
    return [c.ref for c in candidates]


def run_retrieval_evaluation(settings: Settings | None = None, dataset_path: Path | None = None,
                             roles: Sequence[str] | None = None, top_pages: int = 10) -> dict[str, Any]:
    settings = settings or get_settings()
    questions = load_dataset(dataset_path, settings)
    retriever = Retriever(settings)
    rows = []
    try:
        for q in questions:
            result = retriever.hybrid_search(q.question, visual_query=q.visual_query, roles=roles, top_pages=top_pages)
            candidates = result.selected or (result.text_candidates + result.image_candidates)[:top_pages]
            retrieved = _retrieved_refs(candidates)
            relevant = [c.ref for c in candidates if _candidate_is_relevant(c, q)]
            # Pour les métriques, on note 1 si la référence/page pertinente apparaît dans le top-k.
            row = {"question": q.question, "category": q.category, "retrieved": retrieved}
            for k in (1, 5, 10):
                row[f"recall@{k}"] = recall_at_k(retrieved, q.relevant_refs or relevant, k) if (q.relevant_refs or relevant) else 0.0
                row[f"ndcg@{k}"] = ndcg_at_k(retrieved, q.relevant_refs or relevant, k) if (q.relevant_refs or relevant) else 0.0
                row[f"mrr@{k}"] = mrr_at_k(retrieved, q.relevant_refs or relevant, k) if (q.relevant_refs or relevant) else 0.0
            row["hit@1"] = bool(relevant and candidates and _candidate_is_relevant(candidates[0], q))
            row["hit@5"] = any(_candidate_is_relevant(c, q) for c in candidates[:5])
            row["hit@10"] = any(_candidate_is_relevant(c, q) for c in candidates[:10])
            row["num_retrieved"] = len(candidates)
            rows.append(row)
    finally:
        retriever.close()

    metrics = evaluate_retrieval(rows, k_values=(1, 5, 10))
    report = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "mode": "retrieval",
        "num_questions": len(questions),
        "metrics": metrics,
        "rows": rows,
    }
    _log_mlflow(report, settings)
    return report


def _mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def _classify_answer(question: EvalQuestion, row: dict[str, Any], answer: Any) -> str | None:
    if row.get("error"):
        return "workflow_error"
    if answer is None:
        return "no_answer"
    status = str(row.get("status") or "")
    expected = question.expected_status
    if status == "error":
        return "generation_error"
    if expected == "insufficient_evidence" and status == "answered":
        return "abstention_incorrect"
    if expected == "answered" and status == "insufficient_evidence":
        return "insufficient_evidence"
    if expected == "needs_clarification" and status != "needs_clarification":
        return "clarification_missed"
    if status == "answered" and not getattr(answer, "citations", None) and not row.get("tool_used"):
        return "citation_missing"
    return None


def _aggregate_answer_metrics(rows: list[dict[str, Any]]) -> dict[str, float]:
    numeric_keys = [
        "answer_citation_precision", "answer_citation_recall", "answer_num_citations", "answer_answered",
    ]
    metrics: dict[str, float] = {}
    for key in numeric_keys:
        values = [float(r[key]) for r in rows if r.get(key) is not None]
        metrics[key.removeprefix("answer_")] = _mean(values)
    abstentions = [bool(r["answer_abstention_correct"]) for r in rows if r.get("answer_abstention_correct") is not None]
    metrics["abstention_correct"] = _mean([1.0 if v else 0.0 for v in abstentions])
    statuses = [str(r.get("status") or "") for r in rows]
    expected = [str(r.get("expected_status") or "") for r in rows]
    metrics["status_correct"] = _mean([1.0 if s == e and e else 0.0 for s, e in zip(statuses, expected)])
    metrics["answered_rate"] = _mean([1.0 if s == "answered" else 0.0 for s in statuses])
    metrics["tool_use_rate"] = _mean([1.0 if r.get("tool_used") else 0.0 for r in rows])
    return metrics


def run_answer_evaluation(settings: Settings | None = None, dataset_path: Path | None = None,
                          roles: Sequence[str] | None = None, top_pages: int = 10,
                          max_questions: int | None = None) -> dict[str, Any]:
    """Évalue les réponses générées (citations, abstention, statut) via le workflow complet."""
    from src.agents.nodes import AgentRuntime
    from src.agents.workflow import run_agent

    settings = settings or get_settings()
    questions = load_dataset(dataset_path, settings)
    if max_questions:
        questions = questions[:max_questions]
    runtime = AgentRuntime(settings)
    rows: list[dict[str, Any]] = []
    try:
        for q in questions:
            row: dict[str, Any] = {
                "question": q.question,
                "category": q.category,
                "expected_status": q.expected_status,
                "requires_image": q.requires_image,
                "requires_table": q.requires_table,
            }
            try:
                out = run_agent(runtime, q.question, user_roles=list(roles or []),
                                visual_query=q.visual_query, conversation_id="eval", actor="eval")
            except Exception as exc:  # noqa: BLE001 - on isole chaque question
                row.update({"status": "error", "error": str(exc), "classification": "workflow_error"})
                rows.append(row)
                continue
            answer = out.get("answer")
            selected = list(out.get("selected") or [])
            status = str(out.get("status") or (answer.status.value if answer is not None else "error"))
            row.update({
                "status": status,
                "error": out.get("error"),
                "tool_used": any(isinstance(r, dict) and r.get("ok") for r in (out.get("tool_results") or [])),
                "citations": [c.ref for c in (answer.citations if answer is not None else [])],
                "uncertainties": list(answer.uncertainties) if answer is not None else [],
                "answer_text": (answer.answer if answer is not None else "")[:500],
            })
            if answer is not None:
                metrics = evaluate_answer(answer, selected, q.expected_status)
                for key, value in metrics.items():
                    row[f"answer_{key}"] = value
            row["classification"] = _classify_answer(q, row, answer)
            rows.append(row)
    finally:
        runtime.close()

    error_counts: dict[str, int] = {}
    for row in rows:
        cls = row.get("classification")
        if cls:
            error_counts[cls] = error_counts.get(cls, 0) + 1
    metrics = _aggregate_answer_metrics(rows)
    report = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "mode": "answer",
        "num_questions": len(questions),
        "metrics": metrics,
        "error_counts": error_counts,
        "rows": rows,
    }
    _log_mlflow(report, settings)
    return report


def _log_mlflow(report: dict[str, Any], settings: Settings) -> None:
    if not settings.mlflow_enabled:
        return
    try:
        # MLflow 3.x place le file store en maintenance mode ; on opte explicitement pour ce backend local.
        os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")
        import mlflow
        mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
        mlflow.set_experiment(settings.mlflow_experiment)
        with mlflow.start_run(run_name=f"eval-{datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S')}"):
            mlflow.log_params({"mode": report.get("mode"), "num_questions": report.get("num_questions")})
            for key, value in (report.get("metrics") or {}).items():
                if isinstance(value, (int, float)):
                    metric_name = str(key).replace("@", "_at_")
                    mlflow.log_metric(metric_name, value)
            mlflow.log_dict({"rows": report.get("rows", []), "error_counts": report.get("error_counts", {})}, "eval_rows.json")
        report["mlflow_logged"] = True
    except Exception as exc:  # MLflow ne doit pas faire échouer l'évaluation, mais l'erreur est exposée.
        report["mlflow_logged"] = False
        report.setdefault("mlflow_error", str(exc))


def save_report(report: dict[str, Any], settings: Settings | None = None) -> Path:
    settings = settings or get_settings()
    out_dir = settings.eval_dataset_path.parent / "reports"
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"report_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}.json"
    write_json(path, report)
    return path
