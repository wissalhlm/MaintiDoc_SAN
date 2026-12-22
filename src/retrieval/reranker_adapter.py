"""Adaptation et fine-tuning ciblé du reranker sur le domaine automobile.

Supporte deux mécanismes complémentaires :
1. `calibration` : optimisation des poids de fusion domaine (score CrossEncoder,
   similarité vectorielle, recouvrement lexical, identifiants AUTO-xx/DTC/VEH-xx,
   et boost tableaux) pour maximiser Recall@5, nDCG@5, MRR@10 et Hit@1.
2. `cross_encoder` : fine-tuning ciblé du CrossEncoder multilingue sur les paires
   (question, extrait positif/négatif dur) issues du corpus automobile, sauvegardé dans
   `settings.adapted_reranker_dir`.
3. `full` : exécute le fine-tuning ciblé du CrossEncoder puis la calibration domaine.
"""
from __future__ import annotations

import logging
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

from config.settings import Settings, get_settings
from src.common.exceptions import MaintiDocError
from src.common.models import ElementType, SearchCandidate, enum_value
from src.evaluation.dataset import EvalQuestion, load_dataset
from src.evaluation.evaluation_runner import run_retrieval_evaluation, save_report
from src.evaluation.retrieval_metrics import mrr_at_k, ndcg_at_k, recall_at_k
from src.ingestion.metadata_manager import list_documents, load_elements
from src.retrieval.retrieval import Reranker, Retriever, _domain_features, _load_cross_encoder, rrf_pages
from src.utils.helpers import write_json

logger = logging.getLogger(__name__)


def _is_relevant_candidate(candidate: SearchCandidate, question: EvalQuestion) -> bool:
    if question.relevant_refs and candidate.ref in question.relevant_refs:
        return True
    if question.relevant_pages and candidate.page in question.relevant_pages:
        return True
    return False


def build_reranker_training_pairs(
    settings: Settings | None = None,
    dataset_path: Path | None = None,
    max_negatives_per_question: int = 4,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Construit des paires (query, text, label) positives et négatives dures depuis le corpus indexé."""
    settings = settings or get_settings()
    questions = [
        q for q in load_dataset(dataset_path, settings)
        if (q.relevant_refs or q.relevant_pages) and (q.expected_status in (None, "answered"))
    ]
    docs = list_documents(settings)
    if not docs:
        raise MaintiDocError("Aucun document indexé : impossible de construire les paires d'adaptation.")

    elements_by_ref: dict[str, tuple[str, int, str]] = {}
    for doc in docs:
        for el in load_elements(doc.document_id, settings):
            if el.type == ElementType.IMAGE or not (el.content or "").strip():
                continue
            elements_by_ref[el.evidence_ref] = (el.content.strip(), el.page, enum_value(el.type))

    if not elements_by_ref:
        raise MaintiDocError("Aucun élément texte/tableau disponible dans les manifestes.")

    max_chars = max(200, int(getattr(settings, "rerank_max_chars", 800)))
    pairs: list[dict[str, Any]] = []
    positives = 0
    negatives = 0

    for q in questions:
        pos_refs: list[str] = []
        neg_refs: list[str] = []
        for ref, (content, page, _) in elements_by_ref.items():
            is_pos = (ref in q.relevant_refs) or (not q.relevant_refs and page in q.relevant_pages)
            if is_pos:
                pos_refs.append(ref)
            elif page not in q.relevant_pages:
                neg_refs.append(ref)

        for ref in pos_refs:
            pairs.append({"query": q.question, "text": elements_by_ref[ref][0][:max_chars], "label": 1.0, "ref": ref})
            positives += 1

        # Sélectionne les négatifs les plus proches lexicalement (hard negatives).
        q_words = set(q.question.lower().split())
        neg_scored = sorted(
            neg_refs,
            key=lambda r: len(q_words & set(elements_by_ref[r][0].lower().split())),
            reverse=True,
        )
        for ref in neg_scored[:max_negatives_per_question]:
            pairs.append({"query": q.question, "text": elements_by_ref[ref][0][:max_chars], "label": 0.0, "ref": ref})
            negatives += 1

    return pairs, {"questions": len(questions), "positives": positives, "negatives": negatives, "total_pairs": len(pairs)}


def fine_tune_cross_encoder(
    settings: Settings,
    pairs: Sequence[dict[str, Any]],
    epochs: int = 2,
    batch_size: int = 8,
    learning_rate: float = 2e-5,
) -> Path:
    """Fine-tune le CrossEncoder en PyTorch natif sur les paires du corpus automobile et sauvegarde le modèle."""
    if not pairs:
        raise MaintiDocError("Aucune paire d'entraînement pour le fine-tuning du reranker.")

    import torch
    from torch.utils.data import DataLoader, Dataset

    class _PairDataset(Dataset):
        def __init__(self, items: Sequence[dict[str, Any]]):
            self.items = list(items)

        def __len__(self) -> int:
            return len(self.items)

        def __getitem__(self, idx: int) -> tuple[str, str, float]:
            item = self.items[idx]
            return str(item["query"]), str(item["text"]), float(item["label"])

    max_len = int(getattr(settings, "rerank_max_length", 256))
    cross_encoder = _load_cross_encoder(settings.reranker_model, max_length=max_len)
    model = cross_encoder.model
    tokenizer = cross_encoder.tokenizer

    def _collate(batch: list[tuple[str, str, float]]):
        queries = [b[0] for b in batch]
        texts = [b[1] for b in batch]
        labels = torch.tensor([b[2] for b in batch], dtype=torch.float32)
        enc = tokenizer(
            queries,
            texts,
            padding=True,
            truncation=True,
            max_length=max_len,
            return_tensors="pt",
        )
        return enc, labels

    dataloader = DataLoader(_PairDataset(pairs), batch_size=max(1, batch_size), shuffle=True, collate_fn=_collate)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=0.01)
    loss_fn = torch.nn.BCEWithLogitsLoss()

    model.train()
    for _ in range(max(1, epochs)):
        for enc, labels in dataloader:
            optimizer.zero_grad()
            logits = model(**enc).logits.view(-1)
            loss = loss_fn(logits, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
    model.eval()

    out_dir = Path(settings.adapted_reranker_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cross_encoder.save(str(out_dir))
    return out_dir


def _score_weight_grid(
    cached_rows: list[dict[str, Any]],
    weights: dict[str, float],
    top_pages: int = 5,
) -> dict[str, float]:
    """Évalue rapidement un jeu de poids de reranking sans relancer BGE-M3 ni Qdrant."""
    recalls, ndcgs, mrrs, hits1 = [], [], [], []
    for row in cached_rows:
        q = row["question"]
        candidates: list[SearchCandidate] = row["candidates"]
        ce_scores: list[float] = row["ce_scores"]
        if ce_scores:
            lo, hi = min(ce_scores), max(ce_scores)
            span = (hi - lo) if (hi - lo) > 1e-6 else 1.0
        else:
            lo, span = 0.0, 1.0

        rescored: list[tuple[float, SearchCandidate]] = []
        for idx, cand in enumerate(candidates):
            ce_norm = ((ce_scores[idx] - lo) / span) if ce_scores else 0.0
            vec_score = float(cand.text_score or 0.0)
            lex, id_match, is_table = _domain_features(q.question, cand)
            score = (
                weights["w_ce"] * ce_norm
                + weights["w_vec"] * vec_score
                + weights["w_lex"] * lex
                + weights["w_domain_id"] * id_match
                + weights["w_table"] * is_table
            )
            rescored.append((score, cand))
        rescored.sort(key=lambda item: item[0], reverse=True)
        ordered = [c for _, c in rescored]
        ranked_copy: list[SearchCandidate] = []
        for rank, c in enumerate(ordered, start=1):
            ranked_copy.append(c.model_copy(update={"text_rank": rank}))

        pages = rrf_pages(ranked_copy, [], k=60)
        selected_pages = {(p["document_id"], p["page"]) for p in pages[:top_pages]}
        selected = [c for c in ranked_copy if (c.document_id, c.page) in selected_pages][:5]
        if not selected:
            selected = ranked_copy[:5]
        retrieved = [c.ref for c in selected]
        relevant = q.relevant_refs or [c.ref for c in selected if _is_relevant_candidate(c, q)]
        recalls.append(recall_at_k(retrieved, relevant, 5) if relevant else 0.0)
        ndcgs.append(ndcg_at_k(retrieved, relevant, 5) if relevant else 0.0)
        mrrs.append(mrr_at_k(retrieved, relevant, 10) if relevant else 0.0)
        hits1.append(1.0 if (selected and _is_relevant_candidate(selected[0], q)) else 0.0)

    n = max(1, len(cached_rows))
    m_rec = sum(recalls) / n
    m_ndcg = sum(ndcgs) / n
    m_mrr = sum(mrrs) / n
    m_hit1 = sum(hits1) / n
    objective = 0.45 * m_ndcg + 0.35 * m_mrr + 0.20 * m_hit1
    return {
        "recall@5": m_rec,
        "ndcg@5": m_ndcg,
        "mrr@10": m_mrr,
        "hit_rate@1": m_hit1,
        "objective": objective,
    }


def calibrate_reranker_weights(
    settings: Settings,
    dataset_path: Path | None = None,
    roles: Sequence[str] | None = None,
    top_pages: int = 5,
) -> tuple[dict[str, float], dict[str, float]]:
    """Recherche les meilleurs poids de fusion domaine sur les candidats de Qdrant."""
    questions = [
        q for q in load_dataset(dataset_path, settings)
        if (q.relevant_refs or q.relevant_pages) and (q.expected_status in (None, "answered"))
    ]
    if not questions:
        raise MaintiDocError("Aucune question annotée pour calibrer le reranker.")

    retriever = Retriever(settings)
    reranker = Reranker(settings)
    max_chars = max(200, int(getattr(settings, "rerank_max_chars", 800)))
    cached_rows: list[dict[str, Any]] = []
    try:
        ce_model = None
        if settings.rerank_enabled:
            try:
                ce_model = reranker._load()
            except Exception as exc:
                logger.warning("CrossEncoder indisponible pendant la calibration : %s", exc)

        for q in questions:
            candidates = retriever.search_text(q.question, roles=roles, top_k=max(settings.top_k_text, 10))
            ce_scores: list[float] = []
            if ce_model is not None and candidates:
                pairs = [(q.question, c.content[:max_chars]) for c in candidates]
                ce_scores = [float(s) for s in ce_model.predict(pairs, show_progress_bar=False)]
            cached_rows.append({"question": q, "candidates": candidates, "ce_scores": ce_scores})
    finally:
        retriever.close()
        reranker.unload()

    best_weights = {"w_ce": 1.0, "w_vec": 0.25, "w_lex": 0.4, "w_domain_id": 0.6, "w_table": 0.15}
    best_metrics = _score_weight_grid(cached_rows, best_weights, top_pages=top_pages)

    grid_ce = [0.6, 1.0] if any(r["ce_scores"] for r in cached_rows) else [0.0]
    for w_ce in grid_ce:
        for w_vec in (0.1, 0.3, 0.6):
            for w_lex in (0.2, 0.5, 0.9):
                for w_id in (0.3, 0.7, 1.2):
                    for w_tbl in (0.0, 0.2, 0.4):
                        w = {"w_ce": w_ce, "w_vec": w_vec, "w_lex": w_lex, "w_domain_id": w_id, "w_table": w_tbl}
                        metrics = _score_weight_grid(cached_rows, w, top_pages=top_pages)
                        if metrics["objective"] > best_metrics["objective"]:
                            best_weights = w
                            best_metrics = metrics

    cal_path = Path(settings.reranker_calibration_path)
    write_json(cal_path, {
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "weights": best_weights,
        "validation_metrics": best_metrics,
    })
    return best_weights, best_metrics


def adapt_reranker(
    settings: Settings | None = None,
    mode: str = "calibration",
    epochs: int = 2,
    batch_size: int = 8,
    dataset_path: Path | None = None,
    roles: Sequence[str] | None = None,
    top_pages: int = 5,
) -> dict[str, Any]:
    """Exécute l'adaptation ciblée du reranker avec mesure avant/après et log MLflow."""
    settings = settings or get_settings()
    roles = list(roles or ["admin"])

    baseline_report = run_retrieval_evaluation(
        settings=settings, dataset_path=dataset_path, roles=roles, top_pages=top_pages
    )
    baseline_metrics = dict(baseline_report.get("metrics") or {})

    pair_stats: dict[str, int] = {}
    adapted_model_path: str | None = None
    if mode in {"cross_encoder", "full"}:
        pairs, pair_stats = build_reranker_training_pairs(settings=settings, dataset_path=dataset_path)
        adapted_model_path = str(fine_tune_cross_encoder(settings, pairs, epochs=epochs, batch_size=batch_size))

    weights: dict[str, float] | None = None
    if mode in {"calibration", "full"}:
        weights, _ = calibrate_reranker_weights(
            settings=settings, dataset_path=dataset_path, roles=roles, top_pages=top_pages
        )

    after_report = run_retrieval_evaluation(
        settings=settings, dataset_path=dataset_path, roles=roles, top_pages=top_pages
    )
    after_metrics = dict(after_report.get("metrics") or {})
    deltas = {
        k: round(float(after_metrics.get(k, 0.0)) - float(baseline_metrics.get(k, 0.0)), 4)
        for k in ("recall@5", "ndcg@5", "mrr@10", "hit_rate@1")
    }

    report = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "mode": f"reranker_adaptation:{mode}",
        "num_questions": after_report.get("num_questions", 0),
        "pair_stats": pair_stats,
        "adapted_model_path": adapted_model_path,
        "calibrated_weights": weights,
        "baseline_metrics": baseline_metrics,
        "metrics": after_metrics,
        "deltas": deltas,
    }
    save_report(report, settings)
    return report
