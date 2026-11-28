"""Embeddings visuels : CLIP si disponible, repli déterministe sinon.

Le repli utilise un histogramme couleur + hachage des octets : il permet
de tester le plumbing (indexation, recherche, fusion) sans torch. Les
résultats en mode repli sont étiquetés « degraded » dans l'interface.
"""
from __future__ import annotations

import hashlib
import io

import numpy as np
from PIL import Image

from config.logging_config import get_logger
from src.embeddings.text_embedder import HashingTextEmbedder, tokenize

logger = get_logger(__name__)


class FallbackVisualEmbedder:
    """Embedding visuel léger : histogramme couleur + hachage."""

    name = "fallback-color-hash"
    dim = 512

    def encode_images(self, image_bytes_list: list[bytes]) -> np.ndarray:
        out = np.zeros((len(image_bytes_list), self.dim), dtype=np.float32)
        for i, raw in enumerate(image_bytes_list):
            im = Image.open(io.BytesIO(raw)).convert("RGB").resize((64, 64))
            arr = np.asarray(im, dtype=np.float32) / 255.0
            # histogramme 4x4x4 = 64 bins par canal -> 192 dims
            hist = []
            for c in range(3):
                h, _ = np.histogram(arr[:, :, c], bins=64, range=(0, 1))
                hist.extend((h / max(h.sum(), 1)).tolist())
            vec = np.asarray(hist, dtype=np.float32)
            out[i, : len(vec)] = vec
            # hachage des octets pour distinguer les images similaires
            digest = hashlib.sha256(raw).hexdigest()
            for j in range(0, 64, 4):
                idx = 192 + (int(digest[j:j + 4], 16) % (self.dim - 192))
                out[i, idx] += 0.5
            norm = np.linalg.norm(out[i])
            if norm > 0:
                out[i] /= norm
        return out

    def encode_text(self, texts: list[str]) -> np.ndarray:
        """Requête textuelle projetée dans le même espace (dégradé)."""
        hasher = HashingTextEmbedder(dim=self.dim)
        return hasher.encode(texts)


class ClipVisualEmbedder:
    """CLIP ViT-B/32 via sentence-transformers (CPU)."""

    name = "clip-vit-b-32"

    def __init__(self, model_name: str = "sentence-transformers/clip-ViT-B-32"):
        from sentence_transformers import SentenceTransformer

        self._model = SentenceTransformer(model_name, device="cpu")
        self.dim = int(self._model.get_sentence_embedding_dimension())

    def encode_images(self, image_bytes_list: list[bytes]) -> np.ndarray:
        ims = [Image.open(io.BytesIO(b)).convert("RGB") for b in image_bytes_list]
        return np.asarray(
            self._model.encode(ims, normalize_embeddings=True, show_progress_bar=False),
            dtype=np.float32,
        )

    def encode_text(self, texts: list[str]) -> np.ndarray:
        return np.asarray(
            self._model.encode(texts, normalize_embeddings=True, show_progress_bar=False),
            dtype=np.float32,
        )


def build_visual_embedder(preference: str = "auto", model_name: str = "sentence-transformers/clip-ViT-B-32"):
    pref = (preference or "auto").lower()
    if pref in ("clip", "clip-vit-b-32"):
        return ClipVisualEmbedder(model_name)
    if pref == "fallback":
        return FallbackVisualEmbedder()
    try:
        import sentence_transformers  # noqa: F401

        logger.info("sentence-transformers disponible : tentative CLIP (%s)", model_name)
        return ClipVisualEmbedder(model_name)
    except Exception as exc:
        logger.warning("CLIP indisponible (%s) : repli visuel dégradé.", exc)
        return FallbackVisualEmbedder()
