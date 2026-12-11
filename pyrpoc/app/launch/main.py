"""pyrpoc's entry point: read the command line, start Qt, and run the mode it chose."""

from __future__ import annotations

import logging

from .cli import parse_launch
from .instrument import run_instrument
from .qt import start_qt
from .workbench import add_simulations, run_workbench


def main() -> int:
    logging.basicConfig(level=logging.INFO)
    launch = parse_launch()
    if launch.simulated:
        add_simulations()
    qt_app, theme_controller = start_qt(launch.qt_args)
    if launch.instrument is not None:
        return run_instrument(qt_app, launch.instrument)
    return run_workbench(qt_app, theme_controller)


if __name__ == "__main__":
    raise SystemExit(main())
