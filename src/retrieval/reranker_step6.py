"""Fine-tuning du reranker pour l'évaluation étape 6.

- Triplets (question, positif, négatif dur) avec confusions métier :
  sonde lambda vs capteur ABS, compresseur clim vs refroidissement,
  projecteur xénon vs LED, guide_technique vs schema.
- Split train/validation/test PAR DOCUMENT (hash stable du document_id).
- Entraînement réel du CrossEncoder (fonctions de reranker_adapter).
- Comparaison 3 voies sur le test : sans reranker / reranker d'origine /
  reranker adapté. Métriques Recall@5, nDCG@5, MRR@10 (niveau document).
- Suivi MLflow + analyse des erreurs.
"""
from __future__ import annotations

import hashlib
import logging
import math
import random
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

from config.settings import Settings, get_settings
from src.common.models import ElementType
from src.evaluation.scenario_runner import Scenario, load_scenarios
from src.evaluation.retrieval_metrics import mrr_at_k, ndcg_at_k, recall_at_k
from src.ingestion.metadata_manager import list_documents, load_elements
from src.retrieval.retrieval import Retriever, _load_cross_encoder
from src.utils.helpers import write_json

logger = logging.getLogger(__name__)

# Groupes de documents « facilement confondables » (négatifs durs).
CONFUSION_GROUPS: list[set[str]] = [
    {"AUTO-CAP-001", "AUTO-CAP-002"},                      # ABS vs sonde lambda
    {"AUTO-CLM-001", "AUTO-CLM-002", "AUTO-REF-001", "AUTO-REF-002", "AUTO-REF-003"},  # clim vs refroidissement
    {"AUTO-ECL-001", "AUTO-ECL-005", "AUTO-ECL-002", "AUTO-ECL-003", "AUTO-ECL-004"},  # xénon vs LED
    {"AUTO-SCH-HDI-001", "AUTO-ECL-001", "AUTO-REF-001"},  # schema vs guide
]

_SPLIT_BUCKETS = {"train": 0, "validation": 1, "test": 2}


_SPLIT_SALT = ":v3"  # choisi pour équilibrer la couverture scénarios (~15/8/16)


def _doc_split(document_id: str) -> str:
    """Split déterministe par document : ~60/20/20."""
    h = int(hashlib.sha256((document_id + _SPLIT_SALT).encode()).hexdigest()[:8], 16)
    bucket = h % 10
    if bucket < 6:
        return "train"
    if bucket < 8:
        return "validation"
    return "test"


def _tokens(text: str) -> set[str]:
    return {t for t in text.lower().split() if len(t) > 3}


def _lexical_overlap(query: str, text: str) -> int:
    return len(_tokens(query) & _tokens(text))


def _confusable_docs(relevant: Sequence[str]) -> set[str]:
    rel = set(relevant)
    out: set[str] = set()
    for group in CONFUSION_GROUPS:
        if rel & group:
            out |= (group - rel)
    return out


def build_step6_training_data(
    settings: Settings,
    scenarios_path: Path,
    split: str = "train",
    positives_per_query: int = 2,
    negatives_per_query: int = 3,
    max_chars: int = 800,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Construit les paires (query, text, label) pour un split donné (par document)."""
    rng = random.Random(seed)
    scenarios = [
        s for s in load_scenarios(scenarios_path)
        if s.category == "texte" and s.relevant_docs
    ]
    docs = {d.document_id for d in list_documents(settings)}
    elements: dict[str, list[dict[str, Any]]] = {}
    for doc in list_documents(settings):
        rows = []
        for el in load_elements(doc.document_id, settings):
            if el.type == ElementType.IMAGE or not (el.content or "").strip():
                continue
            rows.append({
                "ref": el.evidence_ref,
                "document_id": doc.document_id,
                "text": el.content.strip()[:max_chars],
            })
        if rows:
            elements[doc.document_id] = rows

    pairs: list[dict[str, Any]] = []
    stats = {"queries": 0, "positives": 0, "negatives": 0, "hard_negatives": 0}
    for s in scenarios:
        rel_docs = [d for d in s.relevant_docs if d in elements]
        if not rel_docs:
            continue
        # Split strict par document : la question est rattachée au split de son
        # document pertinent principal ; on n'utilise que les documents du split
        # cible (positifs ET négatifs) pour éviter toute fuite train/test.
        if _doc_split(min(rel_docs)) != split:
            continue
        split_docs = {d for d in elements if _doc_split(d) == split}
        usable_rel = [d for d in rel_docs if d in split_docs]
        if not usable_rel:
            continue
        stats["queries"] += 1
        pos_pool = [e for d in usable_rel for e in elements[d]]
        pos_pool.sort(key=lambda e: _lexical_overlap(s.question, e["text"]), reverse=True)
        for e in pos_pool[:positives_per_query]:
            pairs.append({"query": s.question, "text": e["text"], "label": 1.0,
                          "ref": e["ref"], "document_id": e["document_id"]})
            stats["positives"] += 1

        confusable = _confusable_docs(usable_rel) & split_docs
        neg_pool = [e for d in confusable for e in elements[d]]
        hard = len(neg_pool)
        if len(neg_pool) < negatives_per_query:
            others = [e for d in split_docs
                      if d not in usable_rel and d not in confusable for e in elements[d]]
            rng.shuffle(others)
            neg_pool += others[: negatives_per_query - len(neg_pool)]
        neg_pool.sort(key=lambda e: _lexical_overlap(s.question, e["text"]), reverse=True)
        for e in neg_pool[:negatives_per_query]:
            pairs.append({"query": s.question, "text": e["text"], "label": 0.0,
                          "ref": e["ref"], "document_id": e["document_id"]})
            stats["negatives"] += 1
        stats["hard_negatives"] += min(hard, negatives_per_query)

    return pairs, stats


def _split_of_scenario(s: Scenario) -> str:
    if not s.relevant_docs:
        return "test"
    return _doc_split(min(s.relevant_docs))


def _rank_metrics(candidates: Sequence[Any], relevant_docs: Sequence[str]) -> dict[str, float]:
    ranked_docs = []
    for c in candidates:
        if c.document_id not in ranked_docs:
            ranked_docs.append(c.document_id)
    rel = set(relevant_docs)
    r5 = len({d for d in ranked_docs[:5]} & rel) / len(rel) if rel else 0.0
    # nDCG@5 / MRR@10 au niveau document
    top5 = ranked_docs[:5]
    gains = [1.0 if d in rel else 0.0 for d in top5]
    dcg = sum(g / math.log2(i + 2) for i, g in enumerate(gains))
    ideal = sum(1.0 / math.log2(i + 2) for i in range(min(len(rel), 5)))
    ndcg = dcg / ideal if ideal else 0.0
    top10 = ranked_docs[:10]
    mrr = next((1.0 / (i + 1) for i, d in enumerate(top10) if d in rel), 0.0)
    return {"recall@5": r5, "ndcg@5": ndcg, "mrr@10": mrr}


def evaluate_reranker_variants(
    settings: Settings,
    scenarios_path: Path,
    adapted_model_path: str | None,
    roles: Sequence[str] | None = None,
    top_k: int = 20,
) -> dict[str, Any]:
    """Compare 3 voies sur le split test : sans reranker / origine / adapté."""
    roles = list(roles or ["admin"])
    scenarios = [
        s for s in load_scenarios(scenarios_path)
        if s.category == "texte" and s.relevant_docs and _split_of_scenario(s) == "test"
    ]
    retriever = Retriever(settings)
    max_len = int(getattr(settings, "rerank_max_length", 256))
    variants: dict[str, Any] = {
        "sans_reranker": None,
        "origine": _load_cross_encoder(settings.reranker_model, max_length=max_len),
        "adapte": _load_cross_encoder(adapted_model_path, max_length=max_len) if adapted_model_path else None,
    }
    results: dict[str, list[dict[str, float]]] = {k: [] for k in variants}
    errors: list[dict[str, str]] = []
    max_chars = max(200, int(getattr(settings, "rerank_max_chars", 800)))
    try:
        for s in scenarios:
            candidates = retriever.search_text(s.question, roles=roles, top_k=top_k)
            if not candidates:
                for v in results:
                    results[v].append({"recall@5": 0.0, "ndcg@5": 0.0, "mrr@10": 0.0})
                continue
            # Voie 1 : sans reranker -> ordre vectoriel (text_score)
            by_vec = sorted(candidates, key=lambda c: float(c.text_score or 0.0), reverse=True)
            results["sans_reranker"].append(_rank_metrics(by_vec, s.relevant_docs))
            for name, model in (("origine", variants["origine"]), ("adapte", variants["adapte"])):
                if model is None:
                    results[name].append({"recall@5": 0.0, "ndcg@5": 0.0, "mrr@10": 0.0})
                    continue
                pairs = [(s.question, c.content[:max_chars]) for c in candidates]
                try:
                    scores = [float(x) for x in model.predict(pairs, show_progress_bar=False)]
                except Exception as exc:  # noqa: BLE001
                    errors.append({"scenario": s.id, "variant": name, "error": str(exc)})
                    results[name].append({"recall@5": 0.0, "ndcg@5": 0.0, "mrr@10": 0.0})
                    continue
                order = sorted(zip(scores, candidates), key=lambda x: x[0], reverse=True)
                results[name].append(_rank_metrics([c for _, c in order], s.relevant_docs))
    finally:
        retriever.close()

    summary: dict[str, Any] = {}
    for name, rows in results.items():
        if not rows:
            continue
        summary[name] = {
            k: round(sum(r[k] for r in rows) / len(rows), 4)
            for k in ("recall@5", "ndcg@5", "mrr@10")
        }
        summary[name]["n"] = len(rows)
    # Analyse des erreurs : questions où l'adapté perd contre l'origine.
    error_analysis = []
    for i, s in enumerate(scenarios):
        if i < len(results.get("origine", [])) and i < len(results.get("adapte", [])):
            o, a = results["origine"][i], results["adapte"][i]
            if a["recall@5"] < o["recall@5"]:
                error_analysis.append({"id": s.id, "question": s.question,
                                       "origine": o, "adapte": a})
    return {"summary": summary, "errors": errors, "regressions": error_analysis[:20],
            "num_test_questions": len(scenarios)}


def _log_mlflow_step6(report: dict[str, Any], settings: Settings) -> None:
    try:
        import os
        os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")
        import mlflow
        mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
        mlflow.set_experiment(settings.mlflow_experiment)
        with mlflow.start_run(run_name=f"reranker-step6-{datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S')}"):
            mlflow.log_params({
                "split_strategy": "by_document",
                "train_pairs": report.get("train_stats", {}).get("total_pairs"),
                "val_pairs": report.get("val_stats", {}).get("total_pairs"),
                "epochs": report.get("epochs"),
            })
            for variant, metrics in (report.get("comparison") or {}).get("summary", {}).items():
                for k, v in metrics.items():
                    if isinstance(v, (int, float)):
                        mlflow.log_metric(f"{variant}_{str(k).replace('@', '_at_')}", float(v))
            mlflow.log_dict({"comparison": report.get("comparison"),
                             "train_stats": report.get("train_stats"),
                             "val_stats": report.get("val_stats")}, "step6_report.json")
        report["mlflow_logged"] = True
    except Exception as exc:  # noqa: BLE001
        report["mlflow_logged"] = False
        report["mlflow_error"] = str(exc)


def run_step6_reranker(
    settings: Settings | None = None,
    scenarios_path: Path | None = None,
    epochs: int = 2,
    batch_size: int = 8,
    learning_rate: float = 2e-5,
    roles: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Pipeline complet : données -> split par doc -> train -> eval 3 voies -> MLflow."""
    settings = settings or get_settings()
    scenarios_path = scenarios_path or (settings.eval_dataset_path.parent / "scenarios.json")

    # Entraînement sur train+validation : les documents des deux splits sont
    # disjoints de ceux du test (split strict par document).
    train_pairs, train_stats = build_step6_training_data(settings, scenarios_path, split="train")
    val_pairs, val_stats = build_step6_training_data(settings, scenarios_path, split="validation")
    train_stats["total_pairs"] = len(train_pairs)
    val_stats["total_pairs"] = len(val_pairs)
    fit_pairs = train_pairs + val_pairs

    adapted_path: str | None = None
    if fit_pairs:
        from src.retrieval.reranker_adapter import fine_tune_cross_encoder
        adapted_path = str(fine_tune_cross_encoder(
            settings, fit_pairs, epochs=epochs, batch_size=batch_size,
            learning_rate=learning_rate,
        ))

    comparison = evaluate_reranker_variants(
        settings, scenarios_path, adapted_path, roles=roles,
    ) if adapted_path else {"summary": {}, "errors": [], "regressions": [], "num_test_questions": 0}

    report = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "step": "reranker_step6",
        "epochs": epochs,
        "batch_size": batch_size,
        "learning_rate": learning_rate,
        "train_stats": train_stats,
        "val_stats": val_stats,
        "fit_pairs": len(fit_pairs),
        "adapted_model_path": adapted_path,
        "comparison": comparison,
    }
    _log_mlflow_step6(report, settings)
    out = settings.eval_dataset_path.parent / "reports"
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"reranker_step6_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}.json"
    write_json(path, report)
    report["report_path"] = str(path)
    return report
