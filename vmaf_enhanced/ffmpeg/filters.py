"""FFmpeg filter-path escaping and HDR normalisation filter helpers."""


def build_normalise_chain() -> str:
    """Return the HDR PQ→linear→BT.709 zscale chain for inline use."""
    return (
        "zscale=t=linear:npl=203,"
        "format=gbrpf32le,"
        "zscale=tin=linear:t=bt709:p=bt709:m=bt709:r=tv,"
        "format=yuv420p"
    )


def filter_path(path: str) -> str:
    """Quote/escape a filesystem path for use as an FFmpeg filter option value."""
    escaped = path.replace("\\", "/").replace(":", r"\:")
    return f"'{escaped}'"
