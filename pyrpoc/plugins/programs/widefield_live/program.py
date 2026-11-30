"""Widefield Live: the ZWO camera's newest frame, shown until the run is stopped, for focusing
and framing. Nothing is kept but the last frame, and only when saving."""

from __future__ import annotations

import time

import numpy as np

from pyrpoc.core.program import Program, RunContext, program_registry
from pyrpoc.plugins.devices import ZwoCamera
from pyrpoc.plugins.devices.zwo_camera.capture import Capture, Plan
from pyrpoc.plugins.devices.zwo_camera.settings import FrameSettings
from pyrpoc.plugins.program_io.inputs import (
    WIDEFIELD_AUTO_GAIN,
    WIDEFIELD_BINNING,
    WIDEFIELD_BIT_DEPTH,
    WIDEFIELD_EXPOSURE_MS,
    WIDEFIELD_GAIN,
    WIDEFIELD_HEIGHT,
    WIDEFIELD_HIGH_SPEED,
    WIDEFIELD_WIDTH,
)
from pyrpoc.plugins.program_io.outputs import LatestFrameOutput
from pyrpoc.plugins.programs.building_blocks.settings import (
    WIDEFIELD_CHANNEL,
    WIDEFIELD_FRAME_INPUTS,
    WIDEFIELD_FRAME_SHAPE,
    frame_settings,
)

from ..building_blocks.runners import Single

# How often the view is redrawn; the camera streams at its own pace and older frames are skipped.
PREVIEW_HZ = 20.0


@program_registry.register("widefield_live")
class WidefieldLive(Program):
    display_name = "Widefield Live"
    group = "Widefield"
    order = 59
    devices = [ZwoCamera]
    inputs = [*WIDEFIELD_FRAME_INPUTS, WIDEFIELD_AUTO_GAIN]
    cards = {
        "Camera": (
            WIDEFIELD_EXPOSURE_MS,
            WIDEFIELD_GAIN,
            WIDEFIELD_AUTO_GAIN,
            WIDEFIELD_HIGH_SPEED,
        ),
        "Region": (WIDEFIELD_BINNING, WIDEFIELD_BIT_DEPTH, WIDEFIELD_WIDTH, WIDEFIELD_HEIGHT),
    }
    # Auto gain is read once, as the stream starts.
    fixed = [*WIDEFIELD_FRAME_SHAPE, WIDEFIELD_AUTO_GAIN, WIDEFIELD_HIGH_SPEED]
    emits = {"live": LatestFrameOutput}
    runners = [Single()]

    def run(self, ctx: RunContext) -> None:
        camera = ctx.devices[ZwoCamera]
        frame = frame_settings(ctx.inputs)
        auto_gain = ctx.inputs[WIDEFIELD_AUTO_GAIN]
        view = ctx.output("live", LatestFrameOutput)
        capture = camera.start(frame, Plan(0.0, 1, None, auto_gain))
        try:
            show_frames(ctx, camera, capture, view, frame)
        finally:
            camera.stop()


def show_frames(
    ctx: RunContext,
    camera: ZwoCamera,
    capture: Capture,
    view: LatestFrameOutput,
    settings: FrameSettings,
) -> None:
    """Show the newest frame at up to ``PREVIEW_HZ`` until the run is stopped, following edits
    to the exposure and gain."""
    exposure_us, gain = settings.exposure_us, settings.gain
    next_shown = 0.0
    while (frame := capture.newest(ctx.sleep)) is not None:
        now = time.monotonic()
        if now >= next_shown:
            next_shown = now + 1 / PREVIEW_HZ
            view.add(frame.pixels.astype(np.float32)[None], [WIDEFIELD_CHANNEL])
            # Each live input is read once per redraw, so an edit takes effect on the next.
            wanted = round(ctx.inputs[WIDEFIELD_EXPOSURE_MS] * 1000), ctx.inputs[WIDEFIELD_GAIN]
            if wanted != (exposure_us, gain):
                exposure_us, gain = wanted
                camera.adjust(exposure_us, None if capture.plan.auto_gain else gain)
            ctx.status(live_status(camera))
        capture.release(frame)


def live_status(camera: ZwoCamera) -> str:
    reading = camera.telemetry()
    parts = [f"{reading.fps:.1f} fps"]
    if reading.gain is not None:
        parts.append(f"gain {reading.gain}")
    if reading.temperature_c is not None:
        parts.append(f"sensor {reading.temperature_c:.1f} °C")
    return ", ".join(parts)
