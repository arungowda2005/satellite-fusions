"""Structured logging setup (stdout + optional rotating file in logs/backend.log)."""

import logging
from logging.handlers import RotatingFileHandler
import os
from pathlib import Path
import sys

_FILE_HANDLER: RotatingFileHandler | None = None


def _get_file_handler() -> RotatingFileHandler | None:
    global _FILE_HANDLER
    if _FILE_HANDLER is not None:
        return _FILE_HANDLER
    enabled = os.environ.get("LOG_TO_FILE", "true").strip().lower() not in ("0", "false", "no")
    if not enabled:
        return None
    try:
        repo_root = Path(__file__).resolve().parents[3]
        env_logs = os.environ.get("LOGS_DIR", "").strip()
        logs_dir = Path(env_logs) if env_logs and Path(env_logs).is_absolute() else (
            (repo_root / env_logs).resolve() if env_logs else (repo_root / "logs")
        )
        logs_dir.mkdir(parents=True, exist_ok=True)
        handler = RotatingFileHandler(
            logs_dir / "backend.log",
            maxBytes=5 * 1024 * 1024,
            backupCount=3,
            encoding="utf-8",
        )
        handler.setFormatter(
            logging.Formatter(
                "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
                datefmt="%Y-%m-%d %H:%M:%S",
            )
        )
        _FILE_HANDLER = handler
        return handler
    except Exception:
        return None


def get_logger(name: str) -> logging.Logger:
    logger = logging.getLogger(name)
    if not logger.handlers:
        fmt = logging.Formatter(
            "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(fmt)
        logger.addHandler(handler)
        fh = _get_file_handler()
        if fh is not None:
            logger.addHandler(fh)
        logger.setLevel(logging.INFO)
        logger.propagate = False
    return logger
