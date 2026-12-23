"""Logging helpers.

Only the CLI configures global logging; importing library modules has no side effects.
"""

import logging
import threading

_LOG_ONCE_SEEN: set = set()
_LOG_ONCE_LOCK = threading.Lock()


def configure_logging() -> None:
    """Configure process-wide logging with the pipeline's standard format."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%H:%M:%S",
    )


def log_once(key) -> bool:
    """Return True the first time *key* is seen (thread-safe)."""
    with _LOG_ONCE_LOCK:
        if key in _LOG_ONCE_SEEN:
            return False
        _LOG_ONCE_SEEN.add(key)
        return True
