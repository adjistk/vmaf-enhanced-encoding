"""RD-curve and temporal quality plots for pipeline results."""

import logging
import os

from ..models import QualityResult
from .style import BACKGROUND, GRID, MUTED, PANEL

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.ticker as ticker
    HAS_MATPLOTLIB = True
except ImportError:
    matplotlib = None
    plt = None
    ticker = None
    HAS_MATPLOTLIB = False

log = logging.getLogger(__name__)

METRIC_META = {
    "vmaf":  {"label": "VMAF",  "color": "#2563eb", "ylim": (0, 100)},
    "psnr":  {"label": "PSNR (dB)", "color": "#16a34a", "ylim": (20, 50)},
    "ssim":  {"label": "SSIM", "color": "#9333ea", "ylim": (0, 1)},
    "avqt":  {"label": "AVQT", "color": "#ea580c", "ylim": (0, 100)},
}


def _rd_curve_data(results: list[QualityResult], metric: str):
    """Extract (bitrate, score) pairs, sorted by bitrate."""
    pairs = []
    for r in results:
        score = getattr(r, metric, None)
        if score is not None and r.bitrate_kbps > 0:
            pairs.append((r.bitrate_kbps, score, r.label))
    pairs.sort(key=lambda x: x[0])
    return pairs


def plot_rd_curves(
    results: list[QualityResult],
    output_dir: str,
    title_prefix: str = "",
    log_scale: bool = True,
):
    """
    Generate Rate-Distortion (bit distortion) curve plots.
    One combined multi-panel figure + individual per-metric PNGs.
    """
    if not HAS_MATPLOTLIB:
        log.error("matplotlib not installed. Cannot plot. Run: pip install matplotlib")
        return

    active_metrics = [
        m for m in ("vmaf", "psnr", "ssim", "avqt")
        if any(getattr(r, m) is not None for r in results)
    ]

    if not active_metrics:
        log.warning("No metric data available to plot.")
        return

    os.makedirs(output_dir, exist_ok=True)

    # ── Combined figure ──────────────────────────────────────────────────────
    ncols = min(2, len(active_metrics))
    nrows = (len(active_metrics) + 1) // 2
    fig, axes = plt.subplots(
        nrows, ncols,
        figsize=(7 * ncols, 5 * nrows),
        constrained_layout=True,
    )
    fig.patch.set_facecolor(BACKGROUND)

    if len(active_metrics) == 1:
        axes = [[axes]]
    elif nrows == 1:
        axes = [axes]

    prefix = f"{title_prefix} – " if title_prefix else ""
    fig.suptitle(
        f"{prefix}Rate–Distortion Curves",
        color="white", fontsize=16, fontweight="bold", y=1.01,
    )

    for idx, metric in enumerate(active_metrics):
        row, col = divmod(idx, ncols)
        ax = axes[row][col]
        _draw_single_rd(ax, results, metric, log_scale=log_scale)

    # Hide unused subplots
    total_cells = nrows * ncols
    for idx in range(len(active_metrics), total_cells):
        row, col = divmod(idx, ncols)
        axes[row][col].set_visible(False)

    combined_path = os.path.join(output_dir, "rd_curves_combined.png")
    fig.savefig(combined_path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    log.info("Combined RD plot → %s", combined_path)

    # ── Individual per-metric figures ────────────────────────────────────────
    for metric in active_metrics:
        fig2, ax2 = plt.subplots(figsize=(9, 5.5))
        fig2.patch.set_facecolor(BACKGROUND)
        _draw_single_rd(ax2, results, metric, log_scale=log_scale, big=True)
        fig2.suptitle(
            f"{prefix}{METRIC_META[metric]['label']} Rate–Distortion",
            color="white", fontsize=14, fontweight="bold",
        )
        single_path = os.path.join(output_dir, f"rd_{metric}.png")
        fig2.savefig(single_path, dpi=150, bbox_inches="tight",
                     facecolor=fig2.get_facecolor())
        plt.close(fig2)
        log.info("  RD plot [%s] → %s", metric.upper(), single_path)


def _draw_single_rd(ax, results, metric: str, log_scale: bool = True, big: bool = False):
    """Draw one Rate-Distortion panel onto ax."""
    meta = METRIC_META[metric]
    pairs = _rd_curve_data(results, metric)
    if not pairs:
        ax.set_visible(False)
        return

    bitrates = [p[0] for p in pairs]
    scores   = [p[1] for p in pairs]
    labels   = [p[2] for p in pairs]

    ax.set_facecolor(PANEL)
    ax.grid(color=GRID, linestyle="--", linewidth=0.6, alpha=0.7)

    # Line + markers
    ax.plot(
        bitrates, scores,
        color=meta["color"], linewidth=2.2,
        marker="o", markersize=7 if big else 5,
        markerfacecolor="white", markeredgecolor=meta["color"], markeredgewidth=1.5,
        zorder=5,
    )

    # Shade under curve
    ax.fill_between(bitrates, scores, alpha=0.10, color=meta["color"])

    # Data labels
    for br, sc, lbl in zip(bitrates, scores, labels):
        ax.annotate(
            f"{sc:.1f}",
            xy=(br, sc), xytext=(0, 9),
            textcoords="offset points",
            ha="center", fontsize=7.5 if big else 6.5,
            color="white", alpha=0.85,
        )

    if log_scale:
        ax.set_xscale("log")
        ax.xaxis.set_major_formatter(
            ticker.FuncFormatter(lambda x, _: f"{int(x):,}")
        )

    ax.set_xlabel("Bitrate (kbps)", color=MUTED, fontsize=10)
    ax.set_ylabel(meta["label"], color=MUTED, fontsize=10)
    ax.set_title(meta["label"], color="white", fontsize=11, fontweight="semibold")
    ax.tick_params(colors=MUTED, labelsize=8)
    for spine in ax.spines.values():
        spine.set_edgecolor(GRID)

    ymin, ymax = meta["ylim"]
    actual_min = min(scores)
    actual_max = max(scores)
    pad = (actual_max - actual_min) * 0.15 or 2
    ax.set_ylim(
        max(ymin, actual_min - pad),
        min(ymax, actual_max + pad) if ymax > 1 else min(ymax, actual_max + 0.02),
    )


def plot_temporal(results: list[QualityResult], output_dir: str, title_prefix: str = ""):
    """Per-frame temporal quality plot for each encoded variant."""
    if not HAS_MATPLOTLIB:
        return

    # Collect variants that have frame-level data
    frame_data = {}
    for r in results:
        if r.vmaf_frames:
            frame_data.setdefault("vmaf", []).append(r)
        if r.psnr_frames:
            frame_data.setdefault("psnr", []).append(r)
        if r.avqt_frames:
            frame_data.setdefault("avqt", []).append(r)

    for metric, variants in frame_data.items():
        meta = METRIC_META[metric]
        fig, ax = plt.subplots(figsize=(12, 4.5))
        fig.patch.set_facecolor(BACKGROUND)
        ax.set_facecolor(PANEL)
        ax.grid(color=GRID, linestyle="--", linewidth=0.5, alpha=0.6)

        cmap = plt.get_cmap("plasma", len(variants))
        for i, r in enumerate(variants):
            frames = getattr(r, f"{metric}_frames")
            ax.plot(
                range(len(frames)), frames,
                label=r.label, color=cmap(i), linewidth=1.2, alpha=0.85,
            )

        ax.set_xlabel("Frame", color=MUTED, fontsize=10)
        ax.set_ylabel(meta["label"], color=MUTED, fontsize=10)
        prefix = f"{title_prefix} – " if title_prefix else ""
        ax.set_title(
            f"{prefix}Per-Frame {meta['label']}",
            color="white", fontsize=12, fontweight="bold",
        )
        ax.tick_params(colors=MUTED, labelsize=8)
        for spine in ax.spines.values():
            spine.set_edgecolor(GRID)

        legend = ax.legend(
            loc="lower right", fontsize=8,
            facecolor=BACKGROUND, edgecolor=GRID, labelcolor="white",
        )

        out_path = os.path.join(output_dir, f"temporal_{metric}.png")
        fig.savefig(out_path, dpi=150, bbox_inches="tight",
                    facecolor=fig.get_facecolor())
        plt.close(fig)
        log.info("Temporal plot [%s] → %s", metric.upper(), out_path)
