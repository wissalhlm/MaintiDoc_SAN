from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config.settings import get_settings
from src.llm.ollama_client import OllamaService
from src.vectorstore.qdrant_store import QdrantStore


def main() -> int:
    settings = get_settings()
    try:
        store = QdrantStore(settings)
        stats = store.collection_stats()
        qdrant_ok = all(v >= 0 for v in stats.values())
        qdrant_error = None
    except Exception as exc:
        stats = {}
        qdrant_ok = False
        qdrant_error = str(exc)
    ollama = OllamaService(settings)
    vision = (
        OllamaService(settings, model=settings.vision_llm_model)
        if getattr(settings, "vision_llm_enabled", True)
        else None
    )
    text_ok = ollama.is_available()
    vision_ok = vision.is_available() if vision is not None else False
    checks = {
        "qdrant": {"ok": qdrant_ok, "collections": stats, "error": qdrant_error},
        "ollama": {
            "ok": text_ok,
            "text_model": settings.llm_model,
            "text_ok": text_ok,
            "vision_model": settings.vision_llm_model,
            "vision_enabled": bool(vision is not None),
            "vision_ok": vision_ok,
            "host": settings.ollama_host,
        },
        "auth_users": {"ok": settings.auth_users_path.exists(), "path": str(settings.auth_users_path)},
        "mcp_data": {"ok": settings.mcp_data_dir.exists(), "path": str(settings.mcp_data_dir)},
    }
    healthy = checks["qdrant"]["ok"] and checks["auth_users"]["ok"]
    checks["status"] = "ok" if healthy else "degraded"
    print(json.dumps(checks, ensure_ascii=False, indent=2))
    return 0 if healthy else 1


if __name__ == "__main__":
    raise SystemExit(main())
