"""Reranking léger multilingue (lexical, sans modèle lourd).

Combine le score RRF avec un recouvrement de tokens FR/EN entre la
question et le chunk. Une interface CrossEncoder est prévue si
sentence-transformers est installé et activé explicitement.
"""
from __future__ import annotations

from src.embeddings.text_embedder import tokenize


class LexicalReranker:
    """Rerank déterministe : RRF + bonus de recouvrement lexical."""

    def __init__(self, rrf_weight: float = 1.0, overlap_weight: float = 0.5):
        self.rrf_weight = rrf_weight
        self.overlap_weight = overlap_weight

    def rerank(self, query: str, evidence: list[dict]) -> list[dict]:
        q_tokens = set(tokenize(query))
        scored = []
        for ev in evidence:
            if ev.get("type") == "image":
                scored.append({**ev, "rerank_score": 0.0})
                continue
            e_tokens = set(tokenize(ev.get("content", "")))
            overlap = len(q_tokens & e_tokens) / max(len(q_tokens), 1)
            scored.append({**ev, "rerank_score": round(overlap, 4), "overlap": round(overlap, 4)})
        # Les images restent en fin (contexte visuel), le texte est trié par pertinence
        texts = sorted([s for s in scored if s.get("type") != "image"],
                       key=lambda s: -s["rerank_score"])
        images = [s for s in scored if s.get("type") == "image"]
        return texts + images


def try_cross_encoder_rerank(query: str, evidence: list[dict], model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"):
    """Rerank par cross-encoder si disponible (optionnel, non utilisé par défaut)."""
    from sentence_transformers import CrossEncoder

    model = CrossEncoder(model_name, device="cpu")
    pairs = [(query, ev.get("content", "")) for ev in evidence if ev.get("type") != "image"]
    scores = model.predict(pairs)
    for ev, s in zip([e for e in evidence if e.get("type") != "image"], scores):
        ev["rerank_score"] = float(s)
    return evidence
