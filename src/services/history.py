"""Historique des questions, un fichier par utilisateur (100 entrées, 30 jours)."""
from __future__ import annotations

import hashlib
import json
import os
import threading
from datetime import datetime, timedelta, timezone
from pathlib import Path

MAX_ENTRIES, MAX_DAYS = 100, 30
_LOCK = threading.Lock()


def _path(storage_dir: Path, username: str) -> Path:
    # Empreinte : le nom d'utilisateur ne devient jamais un chemin.
    return Path(storage_dir) / "history" / f"{hashlib.sha256(username.encode()).hexdigest()}.json"


def read_history(storage_dir: Path, username: str) -> list[dict]:
    try:
        entries = json.loads(_path(storage_dir, username).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    limit = (datetime.now(timezone.utc) - timedelta(days=MAX_DAYS)).isoformat()
    return [e for e in entries if e.get("at", "") >= limit][-MAX_ENTRIES:]


def add_question(storage_dir: Path, username: str, question: str) -> None:
    with _LOCK:
        entries = read_history(storage_dir, username)
        entries.append({"at": datetime.now(timezone.utc).isoformat(), "question": question.strip()})
        path = _path(storage_dir, username)
        path.parent.mkdir(parents=True, exist_ok=True)
        temp = path.with_suffix(".tmp")
        temp.write_text(json.dumps(entries[-MAX_ENTRIES:], ensure_ascii=False), encoding="utf-8")
        os.replace(temp, path)


def clear_history(storage_dir: Path, username: str) -> None:
    with _LOCK:
        _path(storage_dir, username).unlink(missing_ok=True)
