from __future__ import annotations

import json
import logging
import time
from typing import Any, Sequence

import ollama

from config.settings import Settings, get_settings
from src.common.exceptions import LLMError

logger = logging.getLogger(__name__)

_AVAILABILITY_CACHE: dict[tuple[str, str], tuple[float, bool]] = {}


class OllamaService:
    """Client Ollama local avec sortie JSON robuste et think désactivable."""

    def __init__(self, settings: Settings | None = None, model: str | None = None,
                 num_ctx: int | None = None, num_predict: int | None = None):
        self.settings = settings or get_settings()
        self.model = model or self.settings.llm_model
        self.num_ctx = num_ctx or self.settings.llm_num_ctx
        self.num_predict = num_predict or self.settings.llm_num_predict
        self.client = ollama.Client(host=self.settings.ollama_host, timeout=self.settings.llm_timeout_seconds)
        probe_timeout = float(getattr(self.settings, "llm_probe_timeout_seconds", 2.5))
        self._probe_client = ollama.Client(host=self.settings.ollama_host, timeout=probe_timeout)

    def is_available(self, model: str | None = None, force: bool = False) -> bool:
        target = model or self.model
        cache_key = (self.settings.ollama_host, target)
        ttl = int(getattr(self.settings, "llm_availability_ttl_seconds", 30))
        now = time.monotonic()
        if not force and ttl > 0 and cache_key in _AVAILABILITY_CACHE:
            ts, cached = _AVAILABILITY_CACHE[cache_key]
            # Si indisponible, re-teste plus rapidement (5s) pour détecter un démarrage Ollama.
            effective_ttl = ttl if cached else min(ttl, 5)
            if (now - ts) < effective_ttl:
                return cached
        try:
            names = {getattr(m, "model", "") for m in self._probe_client.list().models}
            available = target in names or any(n.startswith(f"{target}:") for n in names)
        except Exception as exc:
            logger.warning("Ollama indisponible : %s", exc)
            available = False
        _AVAILABILITY_CACHE[cache_key] = (now, available)
        return available

    def warmup(self) -> bool:
        """Précharge le modèle dans Ollama (keep_alive) sans bloquer longtemps."""
        if not self.is_available():
            return False
        try:
            self._probe_client.chat(
                model=self.model,
                messages=[{"role": "user", "content": "ok"}],
                options={"num_predict": 1, "num_ctx": min(self.num_ctx, 512)},
                keep_alive=getattr(self.settings, "llm_keep_alive", "30m"),
            )
            return True
        except Exception:
            return False

    def list_models(self) -> list[str]:
        return [getattr(m, "model", "") for m in self.client.list().models]

    @staticmethod
    def _strip_json_fences(raw: str) -> str:
        raw = (raw or "").strip()
        if raw.startswith("```"):
            lines = raw.splitlines()
            if lines and lines[0].startswith("```"):
                lines = lines[1:]
            if lines and lines[-1].strip() == "```":
                lines = lines[:-1]
            raw = "\n".join(lines).strip()
        return raw

    @staticmethod
    def _extract_json_object(raw: str) -> dict[str, Any]:
        raw = OllamaService._strip_json_fences(raw)
        try:
            obj = json.loads(raw)
        except json.JSONDecodeError:
            start = raw.find("{")
            end = raw.rfind("}")
            if start == -1 or end == -1 or end <= start:
                raise
            obj = json.loads(raw[start:end + 1])
        if not isinstance(obj, dict):
            raise LLMError("La réponse Ollama n'est pas un objet JSON.")
        return obj

    def chat_json(
        self,
        messages: Sequence[dict[str, Any]],
        schema: dict[str, Any] | None = None,
        images: Sequence[bytes] | None = None,
    ) -> tuple[dict[str, Any], str]:
        """Retourne (objet JSON parsé, réponse brute)."""
        prepared = [dict(m) for m in messages]
        if images:
            # Ollama attend les images sur le dernier message utilisateur.
            for message in reversed(prepared):
                if message.get("role") == "user":
                    message["images"] = [bytes(img) for img in images]
                    break

        attempts = []
        if schema is not None:
            attempts.append({"format": schema, "num_predict": self.num_predict})
        attempts.append({"format": "json", "num_predict": self.num_predict})

        last_raw = ""
        last_error: Exception | None = None
        num_threads = max(1, int(getattr(self.settings, "torch_num_threads", 6)))
        for attempt, config in enumerate(attempts, start=1):
            kwargs: dict[str, Any] = {
                "model": self.model,
                "messages": prepared,
                "format": config["format"],
                "options": {
                    "temperature": self.settings.llm_temperature,
                    "num_ctx": self.num_ctx,
                    "num_predict": config["num_predict"],
                    "num_thread": num_threads,
                },
                "keep_alive": getattr(self.settings, "llm_keep_alive", "30m"),
            }
            try:
                kwargs["think"] = self.settings.llm_think
            except TypeError:
                pass
            try:
                result = self.client.chat(**kwargs)
            except TypeError:
                kwargs.pop("think", None)
                result = self.client.chat(**kwargs)
            except Exception as exc:
                _AVAILABILITY_CACHE.pop((self.settings.ollama_host, self.model), None)
                raise LLMError(f"Appel Ollama impossible : {exc}") from exc

            last_raw = getattr(result.message, "content", "") or ""
            try:
                parsed = self._extract_json_object(last_raw)
                return parsed, last_raw
            except Exception as exc:
                last_error = exc
                logger.warning("Tentative Ollama %s : JSON invalide (%s)", attempt, exc)

        raise LLMError(f"Ollama n'a pas produit de JSON valide : {last_error}") from last_error
