"""``FrameSettings``: how the camera takes each frame, and the readout and timeouts they come to
on a given sensor."""

from __future__ import annotations

import logging
from dataclasses import dataclass

from .sdk import IMG_RAW8, IMG_RAW16, CameraInfo, Roi, ZwoError

log = logging.getLogger(__name__)

# The SDK wants a width in multiples of 8 and a height in multiples of 2.
WIDTH_STEP = 8
HEIGHT_STEP = 2
# USB2 cameras also want width x height in multiples of 1024.
USB2_PIXELS_STEP = 1024


@dataclass(frozen=True)
class FrameSettings:
    """How the camera takes each frame: a region centred on the sensor, in binned pixels, its
    binning and bit depth, the exposure and gain, and whether the faster ADC mode is on."""

    width: int
    height: int
    bins: int
    bit_depth: int
    exposure_us: int
    gain: int
    high_speed: bool


def fit_roi(info: CameraInfo, settings: FrameSettings) -> Roi:
    """The centred readout closest to ``settings`` that the sensor allows, refusing a binning or
    bit depth it does not offer."""
    if settings.bins not in info.bins:
        offered = ", ".join(f"{each}x{each}" for each in info.bins)
        raise ZwoError(f"binning {settings.bins}x{settings.bins} is not offered; try {offered}")
    if settings.bit_depth not in (8, 16):
        raise ZwoError(f"bit depth must be 8 or 16, not {settings.bit_depth}")
    max_w, max_h = info.max_width // settings.bins, info.max_height // settings.bins
    width = min(max(settings.width, WIDTH_STEP), max_w)
    height = min(max(settings.height, HEIGHT_STEP), max_h)
    width -= width % WIDTH_STEP
    height -= height % HEIGHT_STEP
    if not info.usb3_camera:
        while (width * height) % USB2_PIXELS_STEP and height > HEIGHT_STEP:
            height -= HEIGHT_STEP
    if (width, height) != (settings.width, settings.height):
        log.info("ZWO region fitted to %d x %d for the sensor", width, height)
    image_type = IMG_RAW8 if settings.bit_depth == 8 else IMG_RAW16
    return Roi(
        (max_w - width) // 2, (max_h - height) // 2, width, height, settings.bins, image_type
    )


def read_timeout_ms(exposure_us: int) -> int:
    """How long one read waits for a frame: past the exposure, yet short enough that commands
    run between reads."""
    exposure_ms = exposure_us / 1000
    return int(min(max(2 * exposure_ms + 100, 100), 1000))


def watchdog_s(exposure_us: int) -> float:
    """How long without a frame before the stream is declared stalled."""
    return max(3.0, 3 * exposure_us / 1e6 + 2.0)
