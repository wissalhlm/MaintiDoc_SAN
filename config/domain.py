"""Chargeur centralisé de la configuration métier (config/domain.yaml)."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DOMAIN_CONFIG_PATH = PROJECT_ROOT / "config" / "domain.yaml"


def _load_yaml(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    return data if isinstance(data, dict) else {}


@lru_cache(maxsize=4)
def load_domain_config(path: str | Path | None = None) -> dict[str, Any]:
    cfg_path = Path(path) if path else DEFAULT_DOMAIN_CONFIG_PATH
    return _load_yaml(cfg_path)


def clear_domain_config_cache() -> None:
    load_domain_config.cache_clear()


def get_allowed_axes(path: str | Path | None = None) -> list[str]:
    cfg = load_domain_config(path)
    return [str(a["id"]) for a in cfg.get("axes", []) if isinstance(a, dict) and a.get("id")]


def get_core_axes(path: str | Path | None = None) -> list[str]:
    cfg = load_domain_config(path)
    return [str(a["id"]) for a in cfg.get("axes", []) if isinstance(a, dict) and a.get("core")]


def get_excluded_dirs(path: str | Path | None = None) -> set[str]:
    cfg = load_domain_config(path)
    dirs = cfg.get("domain", {}).get("excluded_dirs", []) or []
    return {str(d).strip() for d in dirs if str(d).strip()}


def get_group_role_mapping(path: str | Path | None = None) -> dict[str, list[str]]:
    cfg = load_domain_config(path)
    raw = cfg.get("access_control", {}).get("group_role_mapping", {}) or {}
    return {str(k).strip().lower(): [str(r).strip().lower() for r in (v or [])] for k, v in raw.items()}


def map_groups_to_roles(groups: list[str], path: str | Path | None = None) -> list[str]:
    mapping = get_group_role_mapping(path)
    roles: list[str] = []
    for grp in groups:
        g = str(grp).strip().lower()
        if not g:
            continue
        mapped = mapping.get(g)
        if mapped:
            roles.extend(mapped)
        else:
            roles.append(g)
    return list(dict.fromkeys(roles))


def get_ingestion_config(path: str | Path | None = None) -> dict[str, Any]:
    return dict(load_domain_config(path).get("ingestion", {}) or {})


def get_tiling_config(path: str | Path | None = None) -> dict[str, Any]:
    return dict(get_ingestion_config(path).get("large_page_tiling", {}) or {})


def get_diagnostic_penalties(path: str | Path | None = None) -> dict[str, float]:
    raw = load_domain_config(path).get("document_types", {}).get("diagnostic_penalties", {}) or {}
    return {str(k): float(v) for k, v in raw.items()}


def get_system_prompt(path: str | Path | None = None) -> str:
    return str(load_domain_config(path).get("prompts", {}).get("system", "") or "")


def get_safety_config(path: str | Path | None = None) -> dict[str, Any]:
    return dict(load_domain_config(path).get("safety", {}) or {})


def get_retrieval_config(path: str | Path | None = None) -> dict[str, Any]:
    return dict(load_domain_config(path).get("retrieval", {}) or {})


def get_axes_config(path: str | Path | None = None) -> list[dict[str, Any]]:
    raw = load_domain_config(path).get("axes", []) or []
    return [dict(a) for a in raw if isinstance(a, dict) and a.get("id")]
