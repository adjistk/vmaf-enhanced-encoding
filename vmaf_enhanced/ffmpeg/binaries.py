"""FFmpeg / FFprobe binary resolution and version helpers."""

import logging
import os
import re
import subprocess

log = logging.getLogger(__name__)


def ffmpeg_version_tuple(ffmpeg_path: str) -> tuple:
    """Return (major, minor) FFmpeg version as integers, or (0, 0) on failure."""
    try:
        r = subprocess.run(
            [ffmpeg_path, "-version"],
            capture_output=True, text=True, timeout=10,
        )
        for line in r.stdout.splitlines():
            if line.startswith("ffmpeg version"):
                # "ffmpeg version 8.0.1 ...", "ffmpeg version n8.1.2 ..." or "N-12345-g..."
                parts = line.split()
                if len(parts) >= 3:
                    m = re.match(r"[nN]?(\d+)(?:\.(\d+))?", parts[2])
                    if m:
                        return (int(m.group(1)), int(m.group(2) or 0))
    except Exception:
        pass
    return (0, 0)


def resolve_ffmpeg_path(cli_ffmpeg: str = "") -> str:
    """Resolve FFmpeg binary: explicit CLI value → AVENC_FFMPEG env → 'ffmpeg'."""
    if cli_ffmpeg:
        return cli_ffmpeg
    return os.environ.get("AVENC_FFMPEG", "").strip() or "ffmpeg"


def resolve_ffprobe_path(cli_ffprobe: str = "", ffmpeg_path: str = "") -> str:
    """Resolve FFprobe binary: CLI → AVENC_FFPROBE env → sibling of ffmpeg → 'ffprobe'."""
    if cli_ffprobe:
        return cli_ffprobe
    env = os.environ.get("AVENC_FFPROBE", "").strip()
    if env:
        return env
    if ffmpeg_path and os.path.dirname(ffmpeg_path):
        stem, ext = os.path.splitext(os.path.basename(ffmpeg_path))
        if stem.lower() == "ffmpeg":
            for name in (f"ffprobe{ext}", "ffprobe"):
                candidate = os.path.join(os.path.dirname(ffmpeg_path), name)
                if os.path.isfile(candidate):
                    return candidate
    return "ffprobe"
