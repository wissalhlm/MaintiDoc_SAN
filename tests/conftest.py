from __future__ import annotations

import os
from pathlib import Path

import pytest

from config.settings import Settings

os.environ.setdefault("MAINTIDOC_APPROVAL_HMAC_SECRET", "test-hmac-secret-dev-only")


@pytest.fixture(autouse=True)
def disable_langsmith_tracing(monkeypatch):
    """LangSmith désactivé par défaut dans toute la suite de tests."""
    monkeypatch.setenv("LANGSMITH_TRACING", "false")
    monkeypatch.delenv("LANGSMITH_API_KEY", raising=False)
    monkeypatch.delenv("LANGSMITH_AGENT_ID", raising=False)
    monkeypatch.delenv("LANGSMITH_AGENT_ENVIRONMENT", raising=False)
    monkeypatch.delenv("LANGSMITH_ENDPOINT", raising=False)


@pytest.fixture
def tmp_settings(tmp_path: Path) -> Settings:
    return Settings(
        data_dir=tmp_path / "data",
        storage_dir=tmp_path / "storage",
        processed_dir=tmp_path / "storage" / "processed",
        images_dir=tmp_path / "storage" / "images",
        qdrant_path=tmp_path / "storage" / "qdrant",
        tickets_dir=tmp_path / "storage" / "tickets",
        audit_log_path=tmp_path / "storage" / "audit.jsonl",
        auth_users_path=tmp_path / "storage" / "auth_users.json",
        mcp_data_dir=tmp_path / "storage" / "mcp",
        eval_dataset_path=tmp_path / "data" / "evaluation" / "questions.json",
        mlruns_dir=tmp_path / "mlruns",
        text_collection="test_text",
        image_collection="test_images",
        text_embedding_dimension=4,
        image_embedding_dimension=3,
        mlflow_enabled=False,
        auth_enabled=True,
        approval_hmac_secret="test-hmac-secret-dev-only",
    )
