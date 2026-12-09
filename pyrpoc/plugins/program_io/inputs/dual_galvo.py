"""The program inputs of a dual galvo: which scanner scans or parks, where the secondary points
relative to the primary, the calibration file that came from, and where calibration centres the
secondary."""

from __future__ import annotations

from pyrpoc.core.program_input import declare
from pyrpoc.utils.value_rules import bool_input, choice_input, float_input

from .values.coregistration_file import CoregistrationFileField

PRIMARY = "Primary"
SECONDARY = "Secondary"
BOTH = "Both"

SCAN_SCANNERS = choice_input(
    "scan_scanners",
    "Scan With",
    PRIMARY,
    choices=(PRIMARY, SECONDARY, BOTH),
    tooltip="Which scanner sweeps, over the primary's volts below, the secondary through the "
    "coregistration; the other stays where it was parked",
)
PINPOINT_SCANNERS = choice_input(
    "pinpoint_scanners",
    "Park",
    BOTH,
    choices=(PRIMARY, SECONDARY, BOTH),
    tooltip="Which scanner is sent to the point, given in the primary's volts, the secondary "
    "through the coregistration",
)

# Above 0, since mapping back to the primary divides by it.
SECONDARY_SCALE_FAST = float_input(
    "secondary_scale_fast",
    "Scale Fast",
    1.0,
    minimum=0.0001,
    step=0.01,
    decimals=4,
    tooltip="Secondary volts per primary volt on its fast channel",
)
SECONDARY_SCALE_SLOW = float_input(
    "secondary_scale_slow",
    "Scale Slow",
    1.0,
    minimum=0.0001,
    step=0.01,
    decimals=4,
    tooltip="Secondary volts per primary volt on its slow channel",
)
SECONDARY_OFFSET_FAST_V = float_input(
    "secondary_offset_fast_v",
    "Offset Fast (V)",
    0.0,
    step=0.001,
    decimals=4,
    tooltip="The secondary's fast volts where the primary is at 0 V",
)
SECONDARY_OFFSET_SLOW_V = float_input(
    "secondary_offset_slow_v",
    "Offset Slow (V)",
    0.0,
    step=0.001,
    decimals=4,
    tooltip="The secondary's slow volts where the primary is at 0 V",
)
SECONDARY_FAST_LAG_US = float_input(
    "secondary_fast_lag_us",
    "Fast Lag (us)",
    0.0,
    step=10.0,
    decimals=1,
    tooltip="How much later the secondary follows the fast sweep than the primary",
)
SECONDARY_EXTRA_LEFT_FACTOR = float_input(
    "secondary_extra_left_factor",
    "Extra Left Factor",
    1.0,
    minimum=1.0,
    step=0.1,
    decimals=2,
    tooltip="The secondary's extra steps left, as a multiple of Extra Steps Left",
)
SECONDARY_FLIP_FAST = bool_input(
    "secondary_flip_fast",
    "Flip Fast",
    False,
    tooltip="The secondary's fast channel runs the other way",
)
SECONDARY_FLIP_SLOW = bool_input(
    "secondary_flip_slow",
    "Flip Slow",
    False,
    tooltip="The secondary's slow channel runs the other way",
)
SECONDARY_SWAP_AXES = bool_input(
    "secondary_swap_axes",
    "Swap Axes",
    False,
    tooltip="The secondary's fast channel follows the primary's slow axis",
)
COREGISTRATION_FILE = declare(
    "coregistration_file",
    CoregistrationFileField(
        "Calibration File",
        "Fill the values below from a calibration file, or type them in. Editing any of them "
        "clears this name, since they no longer match the file.",
        targets=(
            SECONDARY_SCALE_FAST,
            SECONDARY_SCALE_SLOW,
            SECONDARY_OFFSET_FAST_V,
            SECONDARY_OFFSET_SLOW_V,
            SECONDARY_FAST_LAG_US,
            SECONDARY_EXTRA_LEFT_FACTOR,
            SECONDARY_FLIP_FAST,
            SECONDARY_FLIP_SLOW,
            SECONDARY_SWAP_AXES,
        ),
    ),
    "",
)

SECONDARY_CENTRE_FAST_V = float_input(
    "secondary_centre_fast_v",
    "Centre Fast (V)",
    0.0,
    step=0.01,
    decimals=4,
    tooltip="Where the secondary's scan is centred, in its own volts, roughly over the "
    "primary's field",
)
SECONDARY_CENTRE_SLOW_V = float_input(
    "secondary_centre_slow_v",
    "Centre Slow (V)",
    0.0,
    step=0.01,
    decimals=4,
    tooltip="Where the secondary's scan is centred, in its own volts, roughly over the "
    "primary's field",
)
