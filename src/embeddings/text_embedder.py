"""Embeddings textuels : BGE-M3 si disponible, repli déterministe sinon.

Le repli « hashing » (sans téléchargement, sans torch) garantit que le
pipeline complet reste testable sur une machine sans GPU et en CI.
Il est explicitement étiqueté dans les métadonnées Qdrant.
"""
from __future__ import annotations

import hashlib
import re
import unicodedata

import numpy as np

from config.logging_config import get_logger

logger = get_logger(__name__)


def normalize_text(text: str) -> str:
    text = unicodedata.normalize("NFKD", text.lower())
    text = "".join(c for c in text if not unicodedata.combining(c))
    return text


STOPWORDS_FR = {
    "le", "la", "les", "un", "une", "des", "du", "de", "d", "et", "ou", "a", "au", "aux",
    "en", "dans", "sur", "pour", "par", "avec", "sans", "ce", "cet", "cette", "ces",
    "que", "qui", "quoi", "quel", "quelle", "quels", "quelles", "est", "sont", "il", "elle",
    "se", "son", "sa", "ses", "leur", "leurs", "nous", "vous", "je", "tu", "on", "ne", "pas",
    "plus", "peut", "faire", "comment", "signifie", "concerne",
}


def tokenize(text: str, drop_stopwords: bool = True) -> list[str]:
    norm = normalize_text(text)
    # Conserver les codes techniques avec tirets (ex: al-01, proc-san-01, inc-117, fig-02, vol-db)
    tech_codes = re.findall(r"\b[a-z]{2,6}-\d{2,4}(?:-\d{2})?\b|\bvol-[a-z0-9]+\b", norm)
    words = re.findall(r"[a-z0-9]+", norm)
    if drop_stopwords:
        words = [w for w in words if w not in STOPWORDS_FR and len(w) > 1]
    # Donner un poids fort aux codes techniques exacts
    return words + tech_codes * 2


class HashingTextEmbedder:
    """Embedding déterministe par hachage de tokens (léger, sans dépendance)."""

    name = "hashing-fr"

    def __init__(self, dim: int = 384):
        self.dim = dim

    def encode(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, text in enumerate(texts):
            tokens = tokenize(text)
            # n-grammes de mots pour capturer un peu de contexte
            feats = tokens + [f"{a}_{b}" for a, b in zip(tokens, tokens[1:])]
            for tok in feats:
                h = int(hashlib.md5(tok.encode("utf-8")).hexdigest(), 16)
                idx = h % self.dim
                sign = 1.0 if (h >> 8) % 2 == 0 else -1.0
                out[i, idx] += sign
            norm = np.linalg.norm(out[i])
            if norm > 0:
                out[i] /= norm
        return out


class BgeM3Embedder:
    """BGE-M3 via sentence-transformers (CPU, séquentiel)."""

    name = "bge-m3"

    def __init__(self, model_name: str = "BAAI/bge-m3"):
        from sentence_transformers import SentenceTransformer

        self._model = SentenceTransformer(model_name, device="cpu")
        self.dim = int(self._model.get_sentence_embedding_dimension())

    def encode(self, texts: list[str]) -> np.ndarray:
        return np.asarray(
            self._model.encode(texts, normalize_embeddings=True, show_progress_bar=False),
            dtype=np.float32,
        )


def build_text_embedder(preference: str = "auto", model_name: str = "BAAI/bge-m3", hash_dim: int = 384):
    """Construit l'embedder demandé. 'auto' tente BGE-M3 puis replie."""
    pref = (preference or "auto").lower()
    if pref in ("bge-m3", "bge", "sentence-transformers"):
        return BgeM3Embedder(model_name)
    if pref == "hashing":
        return HashingTextEmbedder(hash_dim)
    # auto
    try:
        import sentence_transformers  # noqa: F401

        logger.info("sentence-transformers disponible : tentative BGE-M3 (%s)", model_name)
        return BgeM3Embedder(model_name)
    except Exception as exc:
        logger.warning("BGE-M3 indisponible (%s) : repli hashing déterministe.", exc)
        return HashingTextEmbedder(hash_dim)
