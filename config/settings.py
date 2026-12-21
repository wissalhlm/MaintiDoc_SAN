"""Configuration centralisée de MaintiDoc.

Supporte à la fois l'architecture active (src/ + streamlit_app.py) et les
modules historiques conservés (app.py / services.runtime) en exposant tous
les champs nécessaires avec des valeurs par défaut compatibles .env.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

try:  # python-dotenv est requis par requirements.txt ; fallback silencieux si absent.
    from dotenv import load_dotenv
    load_dotenv(PROJECT_ROOT / ".env")
except Exception:
    pass


def _env(name: str, default: str) -> str:
    return os.environ.get(name, default)


def _env_int(name: str, default: int) -> int:
    try:
        return int(_env(name, str(default)))
    except ValueError:
        return default


def _env_float(name: str, default: float) -> float:
    try:
        return float(_env(name, str(default)))
    except ValueError:
        return default


def _env_bool(name: str, default: bool) -> bool:
    value = _env(name, "")
    if not value:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


@dataclass
class Settings:
    project_root: Path = PROJECT_ROOT
    environment: str = field(default_factory=lambda: _env("MAINTIDOC_ENVIRONMENT", "local"))
    log_level: str = field(default_factory=lambda: _env("MAINTIDOC_LOG_LEVEL", "INFO"))

    # Arborescence active
    data_dir: Path = field(default_factory=lambda: PROJECT_ROOT / "data")
    storage_dir: Path = field(default_factory=lambda: PROJECT_ROOT / "storage")
    documents_dir: Path = field(default_factory=lambda: Path(_env("MAINTIDOC_DOCUMENTS_DIR", "") or (PROJECT_ROOT / "data" / "documents")))
    domain_config_path: Path = field(default_factory=lambda: Path(_env("MAINTIDOC_DOMAIN_CONFIG_PATH", "") or (PROJECT_ROOT / "config" / "domain.yaml")))
    corpus_csv_path: Path = field(default_factory=lambda: Path(_env("MAINTIDOC_CORPUS_CSV_PATH", "") or (PROJECT_ROOT / "data" / "corpus.csv")))
    processed_dir: Path = field(default_factory=lambda: PROJECT_ROOT / "storage" / "processed")
    images_dir: Path = field(default_factory=lambda: PROJECT_ROOT / "storage" / "images")
    qdrant_path: Path = field(default_factory=lambda: Path(_env("MAINTIDOC_QDRANT_PATH", str(PROJECT_ROOT / "storage" / "qdrant"))))
    tickets_dir: Path = field(default_factory=lambda: PROJECT_ROOT / "storage" / "tickets")
    audit_log_path: Path = field(default_factory=lambda: PROJECT_ROOT / "storage" / "audit.jsonl")
    mlruns_dir: Path = field(default_factory=lambda: PROJECT_ROOT / "mlruns")
    eval_dataset_path: Path = field(default_factory=lambda: PROJECT_ROOT / "data" / "evaluation" / "questions.json")
    auth_users_path: Path = field(default_factory=lambda: PROJECT_ROOT / "storage" / "auth_users.json")
    mcp_data_dir: Path = field(default_factory=lambda: PROJECT_ROOT / "storage" / "mcp")

    # Arborescence historique (app.py / services.runtime)
    demo_db_dir: Path = field(default_factory=lambda: PROJECT_ROOT / "data" / "demo_maintenance")
    qdrant_url: str = field(default_factory=lambda: _env("MAINTIDOC_QDRANT_URL", ""))
    visual_collection: str = "maintidoc_visual"
    mcp_server_module: str = "src.mcp.server"

    # LLM actif
    ollama_host: str = field(default_factory=lambda: _env("MAINTIDOC_OLLAMA_HOST", "http://127.0.0.1:11434"))
    llm_model: str = field(default_factory=lambda: _env("MAINTIDOC_LLM_MODEL", "qwen3-vl:4b-instruct"))
    vision_llm_model: str = field(default_factory=lambda: _env("MAINTIDOC_VISION_LLM_MODEL", "qwen3-vl:4b-instruct"))
    vision_llm_enabled: bool = field(default_factory=lambda: _env_bool("MAINTIDOC_VISION_LLM_ENABLED", True))
    vision_llm_num_ctx: int = field(default_factory=lambda: _env_int("MAINTIDOC_VISION_LLM_NUM_CTX", 3072))
    vision_llm_num_predict: int = field(default_factory=lambda: _env_int("MAINTIDOC_VISION_LLM_NUM_PREDICT", 512))
    llm_timeout_seconds: int = field(default_factory=lambda: _env_int("MAINTIDOC_LLM_TIMEOUT_SECONDS", 900))
    llm_probe_timeout_seconds: float = field(default_factory=lambda: _env_float("MAINTIDOC_LLM_PROBE_TIMEOUT_SECONDS", 2.5))
    llm_availability_ttl_seconds: int = field(default_factory=lambda: _env_int("MAINTIDOC_LLM_AVAILABILITY_TTL_SECONDS", 30))
    llm_num_ctx: int = field(default_factory=lambda: _env_int("MAINTIDOC_LLM_NUM_CTX", 2048))
    llm_num_predict: int = field(default_factory=lambda: _env_int("MAINTIDOC_LLM_NUM_PREDICT", 320))
    llm_temperature: float = field(default_factory=lambda: _env_float("MAINTIDOC_LLM_TEMPERATURE", 0.0))
    llm_think: bool = field(default_factory=lambda: _env_bool("MAINTIDOC_LLM_THINK", False))
    llm_keep_alive: str = field(default_factory=lambda: _env("MAINTIDOC_LLM_KEEP_ALIVE", "30m"))
    llm_max_attempts: int = field(default_factory=lambda: _env_int("MAINTIDOC_LLM_MAX_ATTEMPTS", 2))

    # LLM historique
    llm_backend: str = field(default_factory=lambda: _env("MAINTIDOC_LLM_BACKEND", "auto"))
    ollama_model: str = field(default_factory=lambda: _env("MAINTIDOC_OLLAMA_MODEL", "qwen3-vl:4b-instruct"))
    ollama_timeout: int = field(default_factory=lambda: _env_int("MAINTIDOC_OLLAMA_TIMEOUT", 240))
    num_ctx: int = field(default_factory=lambda: _env_int("MAINTIDOC_NUM_CTX", 4096))
    num_predict: int = field(default_factory=lambda: _env_int("MAINTIDOC_NUM_PREDICT", 700))

    # Embeddings actifs
    text_embedding_model: str = field(default_factory=lambda: _env("MAINTIDOC_TEXT_EMBEDDING_MODEL", "BAAI/bge-m3"))
    image_embedding_model: str = field(default_factory=lambda: _env("MAINTIDOC_IMAGE_EMBEDDING_MODEL", "sentence-transformers/clip-ViT-B-32"))
    text_embedding_dimension: int = field(default_factory=lambda: _env_int("MAINTIDOC_TEXT_EMBEDDING_DIMENSION", 1024))
    image_embedding_dimension: int = field(default_factory=lambda: _env_int("MAINTIDOC_IMAGE_EMBEDDING_DIMENSION", 512))
    embedding_batch_size: int = field(default_factory=lambda: _env_int("MAINTIDOC_EMBEDDING_BATCH_SIZE", 8))
    torch_num_threads: int = field(default_factory=lambda: _env_int("MAINTIDOC_TORCH_NUM_THREADS", 6))

    # Embeddings historiques
    text_embedder: str = field(default_factory=lambda: _env("MAINTIDOC_TEXT_EMBEDDER", "auto"))
    visual_embedder: str = field(default_factory=lambda: _env("MAINTIDOC_VISUAL_EMBEDDER", "auto"))
    text_model: str = field(default_factory=lambda: _env("MAINTIDOC_TEXT_MODEL", "BAAI/bge-m3"))
    visual_model: str = field(default_factory=lambda: _env("MAINTIDOC_VISUAL_MODEL", "sentence-transformers/clip-ViT-B-32"))
    hash_dim: int = field(default_factory=lambda: _env_int("MAINTIDOC_HASH_DIM", 384))

    # Collections / Qdrant
    text_collection: str = field(default_factory=lambda: _env("MAINTIDOC_TEXT_COLLECTION", "maintidoc_text"))
    image_collection: str = field(default_factory=lambda: _env("MAINTIDOC_IMAGE_COLLECTION", "maintidoc_images"))
    qdrant_write_batch_size: int = field(default_factory=lambda: _env_int("MAINTIDOC_QDRANT_WRITE_BATCH_SIZE", 64))

    # Recherche active
    visual_search_enabled: bool = field(default_factory=lambda: _env_bool("MAINTIDOC_VISUAL_SEARCH_ENABLED", True))
    visual_search_on_demand: bool = field(default_factory=lambda: _env_bool("MAINTIDOC_VISUAL_SEARCH_ON_DEMAND", True))
    top_k_text: int = field(default_factory=lambda: _env_int("MAINTIDOC_TOP_K_TEXT", 6))
    top_k_image: int = field(default_factory=lambda: _env_int("MAINTIDOC_TOP_K_IMAGE", 3))
    rrf_k: int = field(default_factory=lambda: _env_int("MAINTIDOC_RRF_K", 60))
    max_context_chars: int = field(default_factory=lambda: _env_int("MAINTIDOC_MAX_CONTEXT_CHARS", 2600))
    max_context_images: int = field(default_factory=lambda: _env_int("MAINTIDOC_MAX_CONTEXT_IMAGES", 1))
    max_evidence_items: int = field(default_factory=lambda: _env_int("MAINTIDOC_MAX_EVIDENCE_ITEMS", 4))
    vision_max_context_chars: int = field(default_factory=lambda: _env_int("MAINTIDOC_VISION_MAX_CONTEXT_CHARS", 1600))
    max_operational_context_chars: int = field(default_factory=lambda: _env_int("MAINTIDOC_MAX_OPERATIONAL_CONTEXT_CHARS", 2000))
    max_prompt_tokens: int = field(default_factory=lambda: _env_int("MAINTIDOC_MAX_PROMPT_TOKENS", 2200))
    vision_image_max_px: int = field(default_factory=lambda: _env_int("MAINTIDOC_VISION_IMAGE_MAX_PX", 640))
    vision_image_quality: int = field(default_factory=lambda: _env_int("MAINTIDOC_VISION_IMAGE_QUALITY", 78))
    vision_image_token_estimate: int = field(default_factory=lambda: _env_int("MAINTIDOC_VISION_IMAGE_TOKEN_ESTIMATE", 900))
    rerank_enabled: bool = field(default_factory=lambda: _env_bool("MAINTIDOC_RERANK_ENABLED", True))
    reranker_model: str = field(default_factory=lambda: _env("MAINTIDOC_RERANKER_MODEL", "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"))
    rerank_top_k: int = field(default_factory=lambda: _env_int("MAINTIDOC_RERANK_TOP_K", 20))
    rerank_max_chars: int = field(default_factory=lambda: _env_int("MAINTIDOC_RERANK_MAX_CHARS", 800))
    rerank_max_length: int = field(default_factory=lambda: _env_int("MAINTIDOC_RERANK_MAX_LENGTH", 256))
    reranker_calibration_path: Path = field(default_factory=lambda: Path(_env("MAINTIDOC_RERANKER_CALIBRATION_PATH", str(PROJECT_ROOT / "storage" / "models" / "reranker_calibration.json"))))
    adapted_reranker_dir: Path = field(default_factory=lambda: Path(_env("MAINTIDOC_ADAPTED_RERANKER_DIR", str(PROJECT_ROOT / "storage" / "models" / "reranker_san"))))
    retrieval_cache_size: int = field(default_factory=lambda: _env_int("MAINTIDOC_RETRIEVAL_CACHE_SIZE", 64))
    answer_cache_size: int = field(default_factory=lambda: _env_int("MAINTIDOC_ANSWER_CACHE_SIZE", 64))

    # Recherche historique
    top_k_visual: int = field(default_factory=lambda: _env_int("MAINTIDOC_TOP_K_VISUAL", 6))
    top_pages: int = field(default_factory=lambda: _env_int("MAINTIDOC_TOP_PAGES", 3))
    max_images_to_llm: int = field(default_factory=lambda: _env_int("MAINTIDOC_MAX_IMAGES_TO_LLM", 1))
    max_tool_calls: int = field(default_factory=lambda: _env_int("MAINTIDOC_MAX_TOOL_CALLS", 3))

    # OCR
    ocr_enabled: bool = field(default_factory=lambda: _env_bool("MAINTIDOC_OCR_ENABLED", True))
    ocr_min_text_chars: int = field(default_factory=lambda: _env_int("MAINTIDOC_OCR_MIN_TEXT_CHARS", 80))
    ocr_scale: float = field(default_factory=lambda: _env_float("MAINTIDOC_OCR_SCALE", 2.0))

    # Sécurité / auth
    auth_enabled: bool = field(default_factory=lambda: _env_bool("MAINTIDOC_AUTH_ENABLED", True))
    session_ttl_minutes: int = field(default_factory=lambda: _env_int("MAINTIDOC_SESSION_TTL_MINUTES", 480))
    default_document_access_roles: list[str] = field(default_factory=lambda: ["admin", "technician"])
    approval_hmac_secret: str = field(default_factory=lambda: _env("MAINTIDOC_APPROVAL_HMAC_SECRET", ""))

    # MCP agentique
    mcp_max_tool_calls: int = field(default_factory=lambda: _env_int("MAINTIDOC_MCP_MAX_TOOL_CALLS", 3))
    agent_tools_enabled: bool = field(default_factory=lambda: _env_bool("MAINTIDOC_AGENT_TOOLS_ENABLED", True))
    fast_mcp_direct_answer: bool = field(default_factory=lambda: _env_bool("MAINTIDOC_FAST_MCP_DIRECT_ANSWER", True))
    controlled_rewrite_enabled: bool = field(default_factory=lambda: _env_bool("MAINTIDOC_CONTROLLED_REWRITE_ENABLED", True))

    # MLflow
    mlflow_enabled: bool = field(default_factory=lambda: _env_bool("MAINTIDOC_MLFLOW_ENABLED", True))
    mlflow_tracking_uri: str = field(default_factory=lambda: _env("MAINTIDOC_MLFLOW_TRACKING_URI", "file:./mlruns"))
    mlflow_experiment: str = field(default_factory=lambda: _env("MAINTIDOC_MLFLOW_EXPERIMENT", "maintidoc-rag"))

    # Limites
    max_question_chars: int = field(default_factory=lambda: _env_int("MAINTIDOC_MAX_QUESTION_CHARS", 2000))
    max_upload_mb: int = field(default_factory=lambda: _env_int("MAINTIDOC_MAX_UPLOAD_MB", 50))

    def ensure_dirs(self) -> None:
        for d in [
            self.project_root, self.data_dir, self.storage_dir, self.documents_dir,
            self.processed_dir, self.images_dir, self.qdrant_path, self.tickets_dir,
            self.mlruns_dir, self.eval_dataset_path.parent, self.auth_users_path.parent,
            self.mcp_data_dir, self.demo_db_dir,
        ]:
            try:
                Path(d).mkdir(parents=True, exist_ok=True)
            except Exception:
                pass


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    settings = Settings()
    settings.ensure_dirs()
    return settings
