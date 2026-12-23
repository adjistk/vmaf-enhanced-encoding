"""Filesystem helpers."""

import os


def safe_remove(path: str) -> None:
    """Delete a file, silently ignoring errors (file already gone, permission, etc.)."""
    try:
        os.remove(path)
    except OSError:
        pass
