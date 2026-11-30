"""The program inputs of widefield imaging with a ZWO camera: how each frame is taken, and when
frames are kept."""

from __future__ import annotations

from pyrpoc.utils.value_rules import bool_input, choice_input, float_input, int_input

# Program inputs rather than device configuration: they change with the sample. The camera
# refuses exposure and gain outside its own range when a run starts.
WIDEFIELD_EXPOSURE_MS = float_input(
    "widefield_exposure_ms",
    "Exposure (ms)",
    0.5,
    minimum=0.032,
    decimals=3,
    tooltip="Exposure per frame; the frame rate cannot pass 1 / exposure",
)
WIDEFIELD_GAIN = int_input(
    "widefield_gain",
    "Gain",
    120,
    minimum=0,
    tooltip="The camera's gain in 0.1 dB steps; 120 is about unity on the ASI294MM Pro",
)
WIDEFIELD_BINNING = choice_input(
    "widefield_binning",
    "Binning",
    "1x1",
    choices=("1x1", "2x2", "3x3", "4x4"),
    tooltip="Pixels summed on the sensor: fewer, brighter pixels and a faster frame rate",
)
WIDEFIELD_BIT_DEPTH = choice_input(
    "widefield_bit_depth",
    "Bit Depth",
    "8-bit",
    choices=("8-bit", "16-bit"),
    tooltip="8-bit moves half the data, for about twice the frame rate; 16-bit keeps every "
    "bit the ADC gives",
)
WIDEFIELD_WIDTH = int_input(
    "widefield_width",
    "Width (px)",
    2048,
    minimum=8,
    tooltip="Region width in binned pixels, centred; trimmed to the sensor and to a multiple of 8",
)
WIDEFIELD_HEIGHT = int_input(
    "widefield_height",
    "Height (px)",
    2048,
    minimum=2,
    tooltip="Region height in binned pixels, centred; trimmed to the sensor and to a multiple of 2",
)
WIDEFIELD_HIGH_SPEED = bool_input(
    "widefield_high_speed",
    "High-Speed Mode",
    True,
    tooltip="The camera's faster ADC mode, where it has one: more frames a second, a little "
    "more read noise",
)
WIDEFIELD_AUTO_GAIN = bool_input(
    "widefield_auto_gain",
    "Auto Gain",
    False,
    tooltip="Live view only: steer the gain so frames sit around 40% of full scale",
)
WIDEFIELD_INTERVAL_S = float_input(
    "widefield_interval_s",
    "Interval (s)",
    0.0,
    minimum=0.0,
    decimals=3,
    tooltip="Time between saved frames; 0 saves frames as fast as the camera delivers them",
)
WIDEFIELD_AVERAGE = int_input(
    "widefield_average",
    "Average",
    1,
    minimum=1,
    tooltip="Raw frames averaged into each saved frame; above 1 the frames are saved as "
    "32-bit floats",
)
WIDEFIELD_MAGNIFICATION = float_input(
    "widefield_magnification",
    "Magnification",
    1.0,
    minimum=0.001,
    decimals=3,
    tooltip="Total optical magnification, for the pixel size at the sample in the saved stack",
)
