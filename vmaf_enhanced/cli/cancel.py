"""`cancel` subcommand: cancel a pending --after-complete shutdown/sleep."""

import argparse
import logging
import sys

from ..utils.power import cancel_after_complete

log = logging.getLogger(__name__)


def build_parser(prog=None) -> argparse.ArgumentParser:
    return argparse.ArgumentParser(
        prog=prog,
        description="Cancel a pending --after-complete shutdown or sleep scheduled "
                    "by the pipeline/ladder command.",
    )


def main(argv=None):
    build_parser(prog="python -m vmaf_enhanced cancel").parse_args(argv)
    cancelled, message = cancel_after_complete()
    if cancelled:
        log.info(message)
        return
    log.warning(message)
    sys.exit(1)
