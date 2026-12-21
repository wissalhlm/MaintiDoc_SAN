"""LLM extractif local (repli sans Ollama).

Compose une réponse à partir des phrases et lignes de tableaux des preuves
ayant le plus fort recouvrement avec la question. Déterministe, traçable, toujours cité.
"""
from __future__ import annotations

import re

from src.embeddings.text_embedder import tokenize


class ExtractiveLLM:
    name = "extractive-local"

    def generate(self, question: str, evidence: list[dict], images: list | None = None) -> dict:
        q_tokens = set(tokenize(question))
        candidates: list[tuple[float, dict, str]] = []
        for ev in evidence:
            if ev.get("type") == "image":
                continue
            content = ev.get("content", "")
            # Découper à la fois sur les sauts de ligne (tableaux !) et sur la ponctuation forte
            segments = re.split(r"\n+|(?<=[.!?])\s+", content)
            for seg in segments:
                seg = seg.strip()
                if len(seg) < 18:
                    continue
                s_tokens = set(tokenize(seg))
                overlap = len(q_tokens & s_tokens) / max(len(q_tokens), 1)
                # Bonus si un code technique (contenant un tiret) correspond exactement
                code_bonus = 0.25 if any("-" in t and t in s_tokens for t in q_tokens) else 0.0
                candidates.append((overlap + code_bonus, ev, seg))
        candidates.sort(key=lambda x: -x[0])
        if not candidates or candidates[0][0] <= 0:
            return {
                "status": "needs_clarification",
                "answer": "Aucune preuve suffisamment pertinente dans les documents juridiques pour répondre avec certitude. "
                          "Précisez la loi, l'article, le code ou le contexte.",
                "citations": [],
                "uncertainties": ["Preuves insuffisantes : abstention (mode extractif local)."],
            }
        top = [c for c in candidates if c[0] > 0][:3]
        answer = "\n".join(f"- {s}" for _, _, s in top)
        citations = []
        seen = set()
        for _, ev, _ in top:
            key = (ev["id"], ev["page"])
            if key not in seen:
                seen.add(key)
                citations.append({"id": ev["id"], "page": ev["page"]})
        return {
            "status": "answered",
            "answer": answer,
            "citations": citations,
            "uncertainties": ["Réponse extractive locale (Ollama indisponible) : vérifiez les citations humainement."],
        }
