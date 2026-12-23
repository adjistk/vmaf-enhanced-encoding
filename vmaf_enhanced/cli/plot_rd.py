"""`plot-rd` subcommand: plot RD curves from results CSV files."""

import argparse
import logging
import os
import sys
from pathlib import Path

from ..reporting.csv_plots import (
    HAS_MATPLOTLIB,
    load_csv,
    plot_bd_table,
    plot_comparison,
    plot_single_series,
    rows_to_series,
)

log = logging.getLogger(__name__)


def build_parser(prog=None) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog=prog,
        description="Plot RD curves from results CSV(s)",
    )
    p.add_argument("csv", help="Primary results CSV (from pipeline command)")
    p.add_argument("--compare", nargs="+", metavar="CSV",
                   help="Additional CSV files to overlay for comparison")
    p.add_argument("--labels", nargs="+", metavar="LABEL",
                   help="Labels for each CSV (primary first)")
    p.add_argument("-o", "--output-dir", default="./graphs")
    p.add_argument("--linear-scale", action="store_true",
                   help="Use linear instead of log x-axis")
    p.add_argument("--bd-rate", action="store_true",
                   help="Compute and display approximate BD-rate table")
    return p


def main(argv=None):
    args = build_parser(
        prog="python -m vmaf_enhanced plot-rd"
    ).parse_args(argv)

    if not HAS_MATPLOTLIB:
        log.error("matplotlib is required: pip install matplotlib")
        sys.exit(1)

    log_scale = not args.linear_scale
    csv_files = [args.csv] + (args.compare or [])
    default_labels = [Path(f).stem for f in csv_files]
    labels = args.labels or default_labels
    labels += default_labels[len(labels):]  # pad if not enough labels

    series_list = []
    for csv_file, lbl in zip(csv_files, labels):
        rows = load_csv(csv_file)
        series_list.append(rows_to_series(rows, lbl))

    os.makedirs(args.output_dir, exist_ok=True)

    if len(series_list) == 1:
        plot_single_series(series_list[0], args.output_dir, log_scale=log_scale)
    else:
        plot_comparison(series_list, args.output_dir, log_scale=log_scale)

    if args.bd_rate and len(series_list) >= 2:
        plot_bd_table(series_list, args.output_dir)

    log.info("Done. Graphs in %s", args.output_dir)
