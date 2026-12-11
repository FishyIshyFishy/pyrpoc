"""pyrpoc's command line: its flags, and the instruments ``--instrument`` can open."""

from __future__ import annotations

import argparse
from dataclasses import dataclass

# Importing the plugins registers every real device and its panel; simulated ones register
# only later, with --simulated, so they are never instrument choices.
from pyrpoc.plugins import device_registry
from pyrpoc.utils.widgets.device_panel import device_panel_registry


@dataclass
class Launch:
    """What the command line asked for: the mode, and the arguments left for Qt."""

    simulated: bool
    instrument: str | None
    qt_args: list[str]


def instrument_keys() -> list[str]:
    """The devices that can be opened alone: those with a panel of their own."""
    return device_panel_registry.keys()


def instrument_listing() -> str:
    width = max(len(key) for key in instrument_keys())
    rows = [
        f"  {key:<{width}}  {device_registry.get(key).display_name}" for key in instrument_keys()
    ]
    return "instruments for --instrument:\n" + "\n".join(rows)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="pyrpoc",
        description="Real-time Precision Opto-Control Toolkit.",
        epilog=f"{instrument_listing()}\n\nAny other arguments are passed on to Qt.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument(
        "--simulated",
        action="store_true",
        help="add a simulated dish, its instruments and programs, for working without real ones",
    )
    modes.add_argument(
        "--instrument",
        metavar="NAME",
        choices=instrument_keys(),
        help="open only this instrument's controls, in a window of their own, with the "
        "settings the workbench last saved for it; NAME is one listed below",
    )
    return parser


def parse_launch() -> Launch:
    args, qt_args = build_parser().parse_known_args()
    return Launch(simulated=args.simulated, instrument=args.instrument, qt_args=qt_args)
