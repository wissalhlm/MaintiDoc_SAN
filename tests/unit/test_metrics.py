from src.evaluation.retrieval_metrics import evaluate_retrieval, mrr_at_k, ndcg_at_k, recall_at_k


def test_retrieval_metrics():
    retrieved = ["a", "b", "c"]
    relevant = ["c", "a"]
    assert recall_at_k(retrieved, relevant, 2) == 0.5
    assert recall_at_k(retrieved, relevant, 3) == 1.0
    assert mrr_at_k(retrieved, relevant, 10) == 1.0
    assert 0 < ndcg_at_k(retrieved, relevant, 3) < 1
    metrics = evaluate_retrieval([{"recall@5": 1.0, "ndcg@5": 1.0, "mrr@5": 1.0, "hit@1": True}])
    assert metrics["recall@5"] == 1.0
