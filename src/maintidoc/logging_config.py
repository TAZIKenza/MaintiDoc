from __future__ import annotations

import logging
import os
from logging.handlers import RotatingFileHandler
from pathlib import Path

from .config import ROOT_DIR


LOGGER_NAME = "maintidoc"
MAX_LOG_BYTES = 1_000_000
BACKUP_COUNT = 3


def configure_logging(
    log_dir: str | Path | None = None,
    level: str | None = None,
) -> logging.Logger:
    """Configure la journalisation centralisée de MaintiDoc."""

    logger = logging.getLogger(LOGGER_NAME)

    configured_level = (
        level or os.getenv("MAINTIDOC_LOG_LEVEL", "INFO")
    ).upper()

    numeric_level = getattr(logging, configured_level, None)

    if not isinstance(numeric_level, int):
        raise ValueError("Niveau de journalisation invalide.")

    directory = Path(log_dir) if log_dir else ROOT_DIR / "logs"
    directory.mkdir(parents=True, exist_ok=True)

    # Évite d'ajouter plusieurs handlers lors des réinitialisations.
    for handler in list(logger.handlers):
        if getattr(handler, "_maintidoc_handler", False):
            logger.removeHandler(handler)
            handler.close()

    logger.setLevel(numeric_level)
    logger.propagate = False

    handler = RotatingFileHandler(
        directory / "maintidoc.log",
        maxBytes=MAX_LOG_BYTES,
        backupCount=BACKUP_COUNT,
        encoding="utf-8",
        delay=True,
    )

    handler._maintidoc_handler = True
    handler.setLevel(numeric_level)

    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)s | %(name)s | %(message)s"
    )
    handler.setFormatter(formatter)

    logger.addHandler(handler)

    return logger


def get_logger(name: str) -> logging.Logger:
    """Retourne un logger enfant de MaintiDoc."""

    base_logger = logging.getLogger(LOGGER_NAME)

    if not any(
        getattr(handler, "_maintidoc_handler", False)
        for handler in base_logger.handlers
    ):
        configure_logging()

    return logging.getLogger(f"{LOGGER_NAME}.{name}")
