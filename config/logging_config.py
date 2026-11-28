"""Configuration du logging (console + fichier)."""
from __future__ import annotations

import logging
import sys
from pathlib import Path

_CONFIGURED = False


def setup_logging(level: str = "INFO", log_file: Path | None = None) -> logging.Logger:
    global _CONFIGURED
    logger = logging.getLogger("maintidoc")
    logger.setLevel(getattr(logging, level.upper(), logging.INFO))
    if not _CONFIGURED:
        fmt = logging.Formatter("%(asctime)s | %(levelname)-7s | %(name)s | %(message)s")
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(fmt)
        logger.addHandler(handler)
        if log_file is not None:
            log_file.parent.mkdir(parents=True, exist_ok=True)
            fh = logging.FileHandler(log_file, encoding="utf-8")
            fh.setFormatter(fmt)
            logger.addHandler(fh)
        logger.propagate = False
        _CONFIGURED = True
    return logger


def get_logger(name: str = "maintidoc") -> logging.Logger:
    return logging.getLogger(name)
