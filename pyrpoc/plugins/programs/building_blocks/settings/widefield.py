"""How the ZWO camera takes each frame, read from the widefield program inputs."""

from __future__ import annotations

from pyrpoc.core.program_input import InputReader
from pyrpoc.plugins.devices.zwo_camera.settings import FrameSettings
from pyrpoc.plugins.program_io.inputs import (
    WIDEFIELD_BINNING,
    WIDEFIELD_BIT_DEPTH,
    WIDEFIELD_EXPOSURE_MS,
    WIDEFIELD_GAIN,
    WIDEFIELD_HEIGHT,
    WIDEFIELD_HIGH_SPEED,
    WIDEFIELD_WIDTH,
)

# The label of the one channel a widefield frame has.
WIDEFIELD_CHANNEL = "widefield"

# Every input ``frame_settings`` reads, for a program to declare.
WIDEFIELD_FRAME_INPUTS = [
    WIDEFIELD_EXPOSURE_MS,
    WIDEFIELD_GAIN,
    WIDEFIELD_HIGH_SPEED,
    WIDEFIELD_BINNING,
    WIDEFIELD_BIT_DEPTH,
    WIDEFIELD_WIDTH,
    WIDEFIELD_HEIGHT,
]

# What sets the shape and type of each frame, so a repeating run cannot follow an edit to them.
WIDEFIELD_FRAME_SHAPE = [WIDEFIELD_BINNING, WIDEFIELD_BIT_DEPTH, WIDEFIELD_WIDTH, WIDEFIELD_HEIGHT]


def frame_settings(values: InputReader) -> FrameSettings:
    return FrameSettings(
        width=values[WIDEFIELD_WIDTH],
        height=values[WIDEFIELD_HEIGHT],
        # Choices read "2x2" and "16-bit".
        bins=int(values[WIDEFIELD_BINNING].split("x")[0]),
        bit_depth=int(values[WIDEFIELD_BIT_DEPTH].removesuffix("-bit")),
        exposure_us=round(values[WIDEFIELD_EXPOSURE_MS] * 1000),
        gain=values[WIDEFIELD_GAIN],
        high_speed=values[WIDEFIELD_HIGH_SPEED],
    )
