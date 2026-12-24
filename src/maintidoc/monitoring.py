from __future__ import annotations

import logging
import os
import threading
import time
from urllib.error import URLError
from urllib.request import urlopen

from .config import QDRANT_URL, OLLAMA_URL
from .logging_config import get_logger

logger = get_logger("monitoring")

_lock = threading.Lock()

_stats = {
    "total_questions": 0,
    "successful_questions": 0,
    "failed_questions": 0,
    "total_latency_seconds": 0.0,
    "last_latency_seconds": None,
}


def record_question(duration: float, success: bool) -> None:
    """Enregistre les statistiques d'une question traitée."""

    with _lock:
        _stats["total_questions"] += 1
        _stats["total_latency_seconds"] += duration

        if success:
            _stats["successful_questions"] += 1
        else:
            _stats["failed_questions"] += 1

        _stats["last_latency_seconds"] = round(duration, 3)


def get_metrics() -> dict:
    """Retourne une copie des métriques disponibles."""

    with _lock:
        result = dict(_stats)

    total = result["total_questions"]

    result["average_latency_seconds"] = (
        round(result["total_latency_seconds"] / total, 3)
        if total else 0.0
    )

    result["success_rate"] = (
        round(result["successful_questions"] / total * 100, 2)
        if total else 0.0
    )

    result["error_rate"] = (
        round(result["failed_questions"] / total * 100, 2)
        if total else 0.0
    )

    return result


def _check_url(url: str, path: str = "/") -> dict:
    """Vérifie la disponibilité HTTP d'un service."""

    start = time.perf_counter()

    try:
        with urlopen(url.rstrip("/") + path, timeout=3) as response:
            latency = round(time.perf_counter() - start, 3)
            return {
                "status": "healthy" if response.status < 400 else "unhealthy",
                "latency_seconds": latency,
            }

    except (URLError, OSError, TimeoutError) as exc:
        logger.warning("Health check failed: %s", type(exc).__name__)
        return {
            "status": "unhealthy",
            "latency_seconds": round(time.perf_counter() - start, 3),
        }


def check_services() -> dict:
    """Vérifie la santé des services externes."""

    return {
        "qdrant": _check_url(QDRANT_URL, "/healthz"),
        "ollama": _check_url(OLLAMA_URL, "/api/tags"),
        "mlflow": _check_url(
            os.getenv("MLFLOW_URL", "http://localhost:5000"), "/health"
        ),
    }