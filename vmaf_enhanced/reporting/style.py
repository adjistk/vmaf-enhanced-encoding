"""Shared plotting palette and axis styling."""

BACKGROUND = "#0f172a"
PANEL = "#1e293b"
GRID = "#334155"
MUTED = "#94a3b8"
BORDER = "#334155"

CODEC_COLORS = [
    "#2563eb", "#ea580c", "#16a34a", "#9333ea",
    "#e11d48", "#0891b2", "#ca8a04", "#64748b",
]


def style_panel(ax, grid_width: float = 0.6, grid_alpha: float = 0.7) -> None:
    """Apply the dark panel style shared by all RD plots."""
    ax.set_facecolor(PANEL)
    ax.grid(color=GRID, linestyle="--", linewidth=grid_width, alpha=grid_alpha)
    ax.tick_params(colors=MUTED, labelsize=8)
    for spine in ax.spines.values():
        spine.set_edgecolor(BORDER)
