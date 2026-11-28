from __future__ import annotations

import math
from typing import Iterable, Sequence


def recall_at_k(retrieved_refs: Sequence[str], relevant_refs: Sequence[str], k: int) -> float:
    rel = set(relevant_refs)
    if not rel:
        return 0.0
    hits = set(retrieved_refs[:k])
    return len(hits & rel) / len(rel)


def _dcg(gains: Sequence[float]) -> float:
    return sum(gain / math.log2(i + 2) for i, gain in enumerate(gains))


def ndcg_at_k(retrieved_refs: Sequence[str], relevant_refs: Sequence[str], k: int) -> float:
    rel = set(relevant_refs)
    if not rel:
        return 0.0
    gains = [1.0 if ref in rel else 0.0 for ref in retrieved_refs[:k]]
    ideal_gains = [1.0] * min(len(rel), k)
    ideal = _dcg(ideal_gains)
    return _dcg(gains) / ideal if ideal else 0.0


def mrr_at_k(retrieved_refs: Sequence[str], relevant_refs: Sequence[str], k: int) -> float:
    rel = set(relevant_refs)
    for i, ref in enumerate(retrieved_refs[:k], start=1):
        if ref in rel:
            return 1.0 / i
    return 0.0


def evaluate_retrieval(rows: Iterable[dict], k_values: Sequence[int] = (5, 10)) -> dict[str, float]:
    rows = list(rows)
    if not rows:
        return {}
    metrics: dict[str, float] = {}
    for k in k_values:
        metrics[f"recall@{k}"] = sum(r.get(f"recall@{k}", 0.0) for r in rows) / len(rows)
        metrics[f"ndcg@{k}"] = sum(r.get(f"ndcg@{k}", 0.0) for r in rows) / len(rows)
        metrics[f"mrr@{k}"] = sum(r.get(f"mrr@{k}", 0.0) for r in rows) / len(rows)
    metrics["hit_rate@1"] = sum(1.0 for r in rows if r.get("hit@1")) / len(rows)
    return metrics
