"""Fabrique LLM séquentielle (Ollama qwen3-vl:4b-instruct si joignable, sinon extractif local)."""
from __future__ import annotations

from config.logging_config import get_logger
from src.llm.fallback_llm import ExtractiveLLM
from src.llm.ollama_llm import OllamaLLM

logger = get_logger(__name__)


def build_llm(settings):
    backend = (settings.llm_backend or "auto").lower()
    if backend == "extractive":
        return ExtractiveLLM()
    ollama_llm = OllamaLLM(
        host=settings.ollama_host,
        model=settings.ollama_model,
        timeout=settings.ollama_timeout,
        num_ctx=settings.num_ctx,
        num_predict=settings.num_predict,
    )
    if backend == "ollama":
        return ollama_llm
    # auto
    if ollama_llm.is_available():
        logger.info("LLM actif : Ollama (%s)", settings.ollama_model)
        return ollama_llm
    logger.warning("Ollama (%s) non disponible : bascule sur ExtractiveLLM local.", settings.ollama_model)
    return ExtractiveLLM()
