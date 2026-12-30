"""Top-level ``python -m vmaf_enhanced`` command dispatcher."""

import sys

from ..utils.logging import configure_logging
from . import cancel, ladder, pipeline, plot_rd

ROOT_HELP = """usage: python -m vmaf_enhanced <command> [options]

Content-aware video quality evaluation and encoding toolkit.

commands:
  pipeline   Video quality evaluation pipeline (sweep / dynamic optimizer / learned controller)
  ladder     Content-adaptive ABR bitrate ladder generator
  plot-rd    Generate RD-curve graphs from results CSV files
  cancel     Cancel a pending --after-complete shutdown or sleep

Run ``python -m vmaf_enhanced <command> --help`` for command options.
"""

COMMANDS = {
    "pipeline": pipeline.main,
    "ladder": ladder.main,
    "plot-rd": plot_rd.main,
    "cancel": cancel.main,
}


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    configure_logging()

    if not argv or argv[0] in ("-h", "--help"):
        print(ROOT_HELP, end="")
        return 0

    command, rest = argv[0], argv[1:]
    handler = COMMANDS.get(command)
    if handler is None:
        print(f"error: unknown command '{command}'\n", file=sys.stderr)
        print(ROOT_HELP, file=sys.stderr, end="")
        return 2
    handler(rest)
    return 0
