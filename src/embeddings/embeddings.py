from __future__ import annotations

import gc
from collections import OrderedDict
from pathlib import Path
from typing import Iterable

import numpy as np
import torch
from PIL import Image
from sentence_transformers import SentenceTransformer

from config.settings import Settings, get_settings
from src.common.exceptions import EmbeddingError


def _load_sentence_transformer(model_name: str) -> SentenceTransformer:
    """Charge d'abord depuis le cache local pour éviter la latence réseau HF."""
    try:
        return SentenceTransformer(model_name, device="cpu", local_files_only=True)
    except Exception:
        return SentenceTransformer(model_name, device="cpu")


class EmbeddingService:
    """Chargement paresseux et séquentiel des encodeurs BGE-M3 et CLIP (CPU)."""

    def __init__(self, settings: Settings | None = None):
        self.settings = settings or get_settings()
        self._text_model: SentenceTransformer | None = None
        self._image_model: SentenceTransformer | None = None
        self._text_query_cache: OrderedDict[str, list[float]] = OrderedDict()
        self._visual_query_cache: OrderedDict[str, list[float]] = OrderedDict()
        self._cache_limit = max(8, int(getattr(self.settings, "retrieval_cache_size", 64)))
        torch.set_num_threads(max(1, self.settings.torch_num_threads))

    # ---------- cycle de vie ----------
    def _load_text_model(self) -> SentenceTransformer:
        if self._text_model is None:
            self._text_model = _load_sentence_transformer(self.settings.text_embedding_model)
        return self._text_model

    def _load_image_model(self) -> SentenceTransformer:
        if self._image_model is None:
            self._image_model = _load_sentence_transformer(self.settings.image_embedding_model)
        return self._image_model

    def unload_text_model(self) -> None:
        self._text_model = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def unload_image_model(self) -> None:
        self._image_model = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def unload_all(self) -> None:
        self.unload_text_model()
        self.unload_image_model()

    def _cache_get(self, cache: OrderedDict[str, list[float]], key: str) -> list[float] | None:
        if key not in cache:
            return None
        cache.move_to_end(key)
        return list(cache[key])

    def _cache_put(self, cache: OrderedDict[str, list[float]], key: str, value: list[float]) -> None:
        cache[key] = list(value)
        cache.move_to_end(key)
        while len(cache) > self._cache_limit:
            cache.popitem(last=False)

    # ---------- encodage ----------
    def encode_texts(self, texts: Iterable[str], batch_size: int | None = None) -> list[list[float]]:
        items = [t for t in texts if t and t.strip()]
        if not items:
            return []
        if len(items) == 1:
            cache_key = f"{self.settings.text_embedding_model}::{items[0]}"
            cached = self._cache_get(self._text_query_cache, cache_key)
            if cached is not None:
                return [cached]
        model = self._load_text_model()
        vectors = model.encode(
            items,
            batch_size=batch_size or self.settings.embedding_batch_size,
            normalize_embeddings=True,
            show_progress_bar=False,
            convert_to_numpy=True,
        )
        arr = np.asarray(vectors, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        if arr.shape[1] != self.settings.text_embedding_dimension:
            raise EmbeddingError(
                f"Dimension inattendue pour {self.settings.text_embedding_model}: {arr.shape[1]} "
                f"(attendu {self.settings.text_embedding_dimension})"
            )
        out = arr.tolist()
        if len(items) == 1:
            self._cache_put(self._text_query_cache, f"{self.settings.text_embedding_model}::{items[0]}", out[0])
        return out

    def encode_image_paths(self, image_paths: Iterable[str | Path], batch_size: int | None = None) -> list[list[float]]:
        paths = [Path(p) for p in image_paths]
        if not paths:
            return []
        images = []
        for path in paths:
            try:
                with Image.open(path) as img:
                    images.append(img.convert("RGB"))
            except Exception as exc:
                raise EmbeddingError(f"Image illisible {path}: {exc}") from exc
        model = self._load_image_model()
        vectors = model.encode(
            images,
            batch_size=batch_size or self.settings.embedding_batch_size,
            normalize_embeddings=True,
            show_progress_bar=False,
            convert_to_numpy=True,
        )
        arr = np.asarray(vectors, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        if arr.shape[1] != self.settings.image_embedding_dimension:
            raise EmbeddingError(
                f"Dimension inattendue pour {self.settings.image_embedding_model}: {arr.shape[1]} "
                f"(attendu {self.settings.image_embedding_dimension})"
            )
        return arr.tolist()

    def encode_visual_query(self, query: str) -> list[float]:
        """Encode une requête texte pour la branche CLIP."""
        key = f"{self.settings.image_embedding_model}::{query}"
        cached = self._cache_get(self._visual_query_cache, key)
        if cached is not None:
            return cached
        vectors = self.encode_image_query_texts([query])
        self._cache_put(self._visual_query_cache, key, vectors[0])
        return vectors[0]

    def encode_image_query_texts(self, queries: Iterable[str], batch_size: int | None = None) -> list[list[float]]:
        items = [q for q in queries if q and q.strip()]
        if not items:
            return []
        model = self._load_image_model()
        vectors = model.encode(
            items,
            batch_size=batch_size or self.settings.embedding_batch_size,
            normalize_embeddings=True,
            show_progress_bar=False,
            convert_to_numpy=True,
        )
        arr = np.asarray(vectors, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        if arr.shape[1] != self.settings.image_embedding_dimension:
            raise EmbeddingError(
                f"Dimension inattendue pour {self.settings.image_embedding_model}: {arr.shape[1]} "
                f"(attendu {self.settings.image_embedding_dimension})"
            )
        return arr.tolist()
