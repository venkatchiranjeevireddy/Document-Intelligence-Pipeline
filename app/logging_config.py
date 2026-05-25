"""Centralized logging configuration for the application."""

from __future__ import annotations

import logging
import sys
from typing import Optional

_CONFIGURED = False


def setup_logging(
    level: str = "INFO",
    log_format: Optional[str] = None,
) -> None:
    """
    Configure root logging once for all application modules.

    Args:
        level: Log level name (DEBUG, INFO, WARNING, ERROR).
        log_format: Optional custom format string.
    """
    global _CONFIGURED
    if _CONFIGURED:
        return

    fmt = log_format or "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
    numeric_level = getattr(logging, level.upper(), logging.INFO)

    root = logging.getLogger()
    root.setLevel(numeric_level)

    if not root.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setLevel(numeric_level)
        handler.setFormatter(logging.Formatter(fmt, datefmt="%Y-%m-%d %H:%M:%S"))
        root.addHandler(handler)

    logging.getLogger("urllib3").setLevel(logging.WARNING)
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("transformers").setLevel(logging.WARNING)
    logging.getLogger("PIL").setLevel(logging.WARNING)

    _CONFIGURED = True
    logging.getLogger(__name__).info("Logging configured at level=%s", level.upper())
