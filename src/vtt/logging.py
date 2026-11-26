"""Logging: console + per-job/per-file log files under data/logs/."""

from __future__ import annotations

import logging
from pathlib import Path

_LOGGER_NAME = "vtt"
_configured = False


def get_logger(name: str | None = None) -> logging.Logger:
    logger = logging.getLogger(_LOGGER_NAME)
    if not _configured:
        _configure_console(logger)
    return logger.getChild(name) if name else logger


def _configure_console(logger: logging.Logger) -> None:
    global _configured
    logger.setLevel(logging.INFO)
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("%(levelname)s %(message)s"))
        logger.addHandler(handler)
    logger.propagate = False
    _configured = True


def file_logger(log_dir: Path, filename: str) -> logging.Logger:
    """Return a logger that also writes to log_dir/filename."""
    logger = logging.getLogger(f"{_LOGGER_NAME}.{filename}")
    logger.setLevel(logging.INFO)
    log_dir.mkdir(parents=True, exist_ok=True)
    target = log_dir / f"{filename}.log"
    # avoid duplicate file handlers on repeat calls
    for h in logger.handlers:
        if isinstance(h, logging.FileHandler) and Path(h.baseFilename) == target.resolve():
            return logger
    fh = logging.FileHandler(target, encoding="utf-8")
    fh.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    logger.addHandler(fh)
    logger.propagate = False
    return logger
