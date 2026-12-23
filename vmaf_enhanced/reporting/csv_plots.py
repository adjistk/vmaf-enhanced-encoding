"""RD plotting and BD-rate comparison directly from results CSV files."""

import csv
import logging
import os
from dataclasses import dataclass, field

from .style import CODEC_COLORS, style_panel

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.ticker as ticker
    from matplotlib.lines import Line2D
    HAS_MATPLOTLIB = True
except ImportError:
    matplotlib = None
    plt = None
    ticker = None
    Line2D = None
    HAS_MATPLOTLIB = False

log = logging.getLogger(__name__)

METRIC_META = {
    "vmaf": {"label": "VMAF",      "color": "#2563eb", "ylim": (0, 100)},
    "psnr": {"label": "PSNR (dB)", "color": "#16a34a", "ylim": (20, 55)},
    "ssim": {"label": "SSIM",      "color": "#9333ea", "ylim": (0, 1)},
    "avqt": {"label": "AVQT",      "color": "#ea580c", "ylim": (0, 100)},
}


def _style_ax(ax):
    style_panel(ax, grid_width=0.6, grid_alpha=0.7)


@dataclass
class Series:
    """One codec/config's worth of results."""
    label: str
    bitrates: list = field(default_factory=list)          # all valid row bitrates, sorted
    scores: dict = field(default_factory=dict)            # metric → [float] sorted by bitrate
    bitrates_by_metric: dict = field(default_factory=dict)  # metric → [float] aligned to scores

    def points(self, metric: str) -> tuple:
        """Return (bitrates, scores) aligned for one metric, sorted by bitrate."""
        return (
            self.bitrates_by_metric.get(metric, []),
            self.scores.get(metric, []),
        )


def load_csv(path: str) -> list[dict]:
    rows = []
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            rows.append(row)
    return rows


def rows_to_series(rows: list[dict], label: str) -> Series:
    s = Series(label=label)
    metric_pairs: dict = {}
    for row in rows:
        try:
            br = float((row.get("bitrate_kbps") or "").strip())
        except (ValueError, AttributeError):
            continue
        s.bitrates.append(br)
        for m in METRIC_META:
            val = (row.get(m) or "").strip()
            if not val:
                continue
            try:
                score = float(val)
            except ValueError:
                continue
            metric_pairs.setdefault(m, []).append((br, score))

    s.bitrates.sort()
    for m, pairs in metric_pairs.items():
        pairs.sort(key=lambda p: p[0])
        s.bitrates_by_metric[m] = [b for b, _ in pairs]
        s.scores[m] = [v for _, v in pairs]
    return s


def plot_single_series(series: Series, output_dir: str, log_scale: bool = True):
    """Plot RD curves for a single codec/series."""
    active = [m for m in METRIC_META if m in series.scores]
    if not active:
        log.warning("No metric data in series '%s'", series.label)
        return

    ncols = min(2, len(active))
    nrows = (len(active) + 1) // 2
    fig, axes = plt.subplots(nrows, ncols, figsize=(7 * ncols, 5 * nrows),
                              constrained_layout=True)
    fig.patch.set_facecolor("#0f172a")

    if len(active) == 1:
        axes = [[axes]]
    elif nrows == 1:
        axes = [axes]

    fig.suptitle(f"{series.label}  –  Rate–Distortion Curves",
                 color="white", fontsize=14, fontweight="bold")

    for idx, metric in enumerate(active):
        row, col = divmod(idx, ncols)
        ax = axes[row][col]
        _style_ax(ax)
        meta = METRIC_META[metric]
        br, sc = series.points(metric)

        ax.plot(br, sc, color=meta["color"], linewidth=2.2,
                marker="o", markersize=6,
                markerfacecolor="white", markeredgecolor=meta["color"],
                markeredgewidth=1.5, zorder=5)
        ax.fill_between(br, sc, alpha=0.10, color=meta["color"])

        for b, s_val in zip(br, sc):
            ax.annotate(f"{s_val:.1f}", xy=(b, s_val), xytext=(0, 9),
                        textcoords="offset points", ha="center",
                        fontsize=7, color="white", alpha=0.85)

        if log_scale:
            ax.set_xscale("log")
            ax.xaxis.set_major_formatter(ticker.FuncFormatter(lambda x, _: f"{int(x):,}"))

        ax.set_xlabel("Bitrate (kbps)", color="#94a3b8", fontsize=10)
        ax.set_ylabel(meta["label"],    color="#94a3b8", fontsize=10)
        ax.set_title(meta["label"],     color="white",   fontsize=11, fontweight="semibold")

        ymin, ymax = meta["ylim"]
        pad = (max(sc) - min(sc)) * 0.15 or 2
        ax.set_ylim(max(ymin, min(sc) - pad), min(ymax, max(sc) + pad)
                    if ymax > 1 else min(ymax, max(sc) + 0.02))

    # hide empty cells
    for idx in range(len(active), nrows * ncols):
        row, col = divmod(idx, ncols)
        axes[row][col].set_visible(False)

    os.makedirs(output_dir, exist_ok=True)
    out = os.path.join(output_dir, "rd_curves.png")
    fig.savefig(out, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    log.info("Saved → %s", out)


def plot_comparison(series_list: list[Series], output_dir: str, log_scale: bool = True):
    """
    Overlay multiple codecs / configs on the same RD axes for direct comparison.
    One subplot per metric.
    """
    all_metrics = []
    for m in METRIC_META:
        if any(m in s.scores for s in series_list):
            all_metrics.append(m)

    if not all_metrics:
        log.warning("No metric data to compare.")
        return

    ncols = min(2, len(all_metrics))
    nrows = (len(all_metrics) + 1) // 2
    fig, axes = plt.subplots(nrows, ncols, figsize=(8 * ncols, 5.5 * nrows),
                              constrained_layout=True)
    fig.patch.set_facecolor("#0f172a")

    if len(all_metrics) == 1:
        axes = [[axes]]
    elif nrows == 1:
        axes = [axes]

    fig.suptitle("Codec Comparison – Rate–Distortion Curves",
                 color="white", fontsize=14, fontweight="bold")

    for idx, metric in enumerate(all_metrics):
        row, col = divmod(idx, ncols)
        ax = axes[row][col]
        _style_ax(ax)
        meta = METRIC_META[metric]
        ax.set_title(meta["label"], color="white", fontsize=11, fontweight="semibold")
        ax.set_xlabel("Bitrate (kbps)", color="#94a3b8", fontsize=10)
        ax.set_ylabel(meta["label"],    color="#94a3b8", fontsize=10)

        all_scores = []
        for i, s in enumerate(series_list):
            if metric not in s.scores:
                continue
            color = CODEC_COLORS[i % len(CODEC_COLORS)]
            br, sc = s.points(metric)
            ax.plot(br, sc,
                    color=color, linewidth=2.0, marker="o", markersize=5,
                    markerfacecolor="white", markeredgecolor=color,
                    markeredgewidth=1.5, zorder=5, label=s.label)
            all_scores.extend(sc)

        if log_scale:
            ax.set_xscale("log")
            ax.xaxis.set_major_formatter(ticker.FuncFormatter(lambda x, _: f"{int(x):,}"))

        if all_scores:
            ymin, ymax = meta["ylim"]
            pad = (max(all_scores) - min(all_scores)) * 0.12 or 2
            ax.set_ylim(max(ymin, min(all_scores) - pad),
                        min(ymax, max(all_scores) + pad)
                        if ymax > 1 else min(ymax, max(all_scores) + 0.02))

        ax.legend(facecolor="#0f172a", edgecolor="#334155", labelcolor="white",
                  fontsize=8, loc="lower right")

    for idx in range(len(all_metrics), nrows * ncols):
        row, col = divmod(idx, ncols)
        axes[row][col].set_visible(False)

    os.makedirs(output_dir, exist_ok=True)
    out = os.path.join(output_dir, "rd_comparison.png")
    fig.savefig(out, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    log.info("Comparison plot saved → %s", out)


def plot_bd_table(series_list: list[Series], output_dir: str):
    """
    Render a Bjøntegaard-Delta summary table as an image.
    (Requires numpy for interpolation.)
    """
    try:
        import numpy as np
    except ImportError:
        log.warning("numpy not available; skipping BD-rate table.")
        return

    if len(series_list) < 2:
        return

    def bd_rate(ref_br, ref_sc, tst_br, tst_sc):
        """Approximate BD-rate (%) via log-rate vs quality piecewise-linear interpolation."""
        ref_order = np.argsort(ref_sc)
        tst_order = np.argsort(tst_sc)
        log_ref_br = np.log(np.asarray(ref_br, dtype=float)[ref_order])
        log_tst_br = np.log(np.asarray(tst_br, dtype=float)[tst_order])
        ref_sc_sorted = np.asarray(ref_sc, dtype=float)[ref_order]
        tst_sc_sorted = np.asarray(tst_sc, dtype=float)[tst_order]
        min_sc = max(ref_sc_sorted[0], tst_sc_sorted[0])
        max_sc = min(ref_sc_sorted[-1], tst_sc_sorted[-1])
        if min_sc >= max_sc:
            return float("nan")
        sc_range = np.linspace(min_sc, max_sc, 100)
        ref_fit = np.interp(sc_range, ref_sc_sorted, log_ref_br)
        tst_fit = np.interp(sc_range, tst_sc_sorted, log_tst_br)
        avg = np.mean(tst_fit - ref_fit)
        return (np.exp(avg) - 1) * 100

    metrics_present = [m for m in ("vmaf", "psnr", "ssim", "avqt")
                       if any(m in s.scores for s in series_list)]
    ref = series_list[0]

    rows = []
    for tst in series_list[1:]:
        row = {"Codec": tst.label}
        for m in metrics_present:
            if m in ref.scores and m in tst.scores:
                rb, r = ref.points(m)
                tb, t = tst.points(m)
                if len(rb) >= 2 and len(tb) >= 2:
                    bd = bd_rate(rb, r, tb, t)
                    row[m.upper()] = f"{bd:+.1f}%" if not np.isnan(bd) else "N/A"
                else:
                    row[m.upper()] = "N/A"
            else:
                row[m.upper()] = "—"
        rows.append(row)

    if not rows:
        return

    cols = ["Codec"] + [m.upper() for m in metrics_present]
    fig, ax = plt.subplots(figsize=(max(6, len(cols) * 1.8), len(rows) * 0.6 + 1.2))
    fig.patch.set_facecolor("#0f172a")
    ax.set_facecolor("#0f172a")
    ax.axis("off")

    cell_data = [[r.get(c, "—") for c in cols] for r in rows]
    tbl = ax.table(
        cellText=cell_data,
        colLabels=cols,
        cellLoc="center",
        loc="center",
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(10)
    tbl.scale(1, 1.8)

    for (r, c), cell in tbl.get_celld().items():
        cell.set_facecolor("#1e293b" if r % 2 == 0 else "#0f172a")
        cell.set_text_props(color="white")
        cell.set_edgecolor("#334155")
        if r == 0:
            cell.set_facecolor("#1e3a5f")
            cell.set_text_props(color="white", fontweight="bold")

    ax.set_title(f"BD-Rate relative to '{ref.label}'",
                 color="white", fontsize=12, fontweight="bold", pad=12)

    os.makedirs(output_dir, exist_ok=True)
    out = os.path.join(output_dir, "bd_rate_table.png")
    fig.savefig(out, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    log.info("BD-rate table → %s", out)
