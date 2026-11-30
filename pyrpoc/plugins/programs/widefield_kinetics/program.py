"""Widefield Kinetics: frames from the ZWO camera as fast as it delivers them, or one at each time
point, each saved to disk as it arrives."""

from __future__ import annotations

from dataclasses import asdict
from typing import Any

import numpy as np

from pyrpoc.core.program import PreflightContext, Program, RunContext, program_registry
from pyrpoc.plugins.devices import ZwoCamera, ZwoError
from pyrpoc.plugins.devices.zwo_camera.capture import Capture, Frame, Plan
from pyrpoc.plugins.devices.zwo_camera.settings import FrameSettings, fit_roi
from pyrpoc.plugins.program_io.inputs import (
    NUM_FRAMES,
    WIDEFIELD_AVERAGE,
    WIDEFIELD_BINNING,
    WIDEFIELD_BIT_DEPTH,
    WIDEFIELD_EXPOSURE_MS,
    WIDEFIELD_GAIN,
    WIDEFIELD_HEIGHT,
    WIDEFIELD_HIGH_SPEED,
    WIDEFIELD_INTERVAL_S,
    WIDEFIELD_MAGNIFICATION,
    WIDEFIELD_WIDTH,
)
from pyrpoc.plugins.program_io.outputs import CameraStackOutput, FrameTiming, StackLayout
from pyrpoc.plugins.programs.building_blocks.settings import (
    WIDEFIELD_CHANNEL,
    WIDEFIELD_FRAME_INPUTS,
    WIDEFIELD_FRAME_SHAPE,
    frame_settings,
)

from ..building_blocks.runners import Single


@program_registry.register("widefield_kinetics")
class WidefieldKinetics(Program):
    display_name = "Widefield Kinetics"
    group = "Widefield"
    order = 60
    devices = [ZwoCamera]
    inputs = [
        *WIDEFIELD_FRAME_INPUTS,
        NUM_FRAMES,
        WIDEFIELD_INTERVAL_S,
        WIDEFIELD_AVERAGE,
        WIDEFIELD_MAGNIFICATION,
    ]
    cards = {
        "Camera": (WIDEFIELD_EXPOSURE_MS, WIDEFIELD_GAIN, WIDEFIELD_HIGH_SPEED),
        "Region": (WIDEFIELD_BINNING, WIDEFIELD_BIT_DEPTH, WIDEFIELD_WIDTH, WIDEFIELD_HEIGHT),
        "Frames": (NUM_FRAMES, WIDEFIELD_INTERVAL_S, WIDEFIELD_AVERAGE, WIDEFIELD_MAGNIFICATION),
    }
    # Averaging sets the frames' type as the region sets their shape.
    fixed = [*WIDEFIELD_FRAME_SHAPE, WIDEFIELD_AVERAGE]
    emits = {"frames": CameraStackOutput}
    runners = [Single()]

    def preflight(self, ctx: PreflightContext) -> list[str]:
        return [] if ctx.folder is not None else ["a save folder, since frames stream to disk"]

    def run(self, ctx: RunContext) -> None:
        camera = ctx.devices[ZwoCamera]
        frame = frame_settings(ctx.inputs)
        frames = ctx.inputs[NUM_FRAMES]
        plan = Plan(ctx.inputs[WIDEFIELD_INTERVAL_S], ctx.inputs[WIDEFIELD_AVERAGE], frames, False)
        magnification = ctx.inputs[WIDEFIELD_MAGNIFICATION]
        stack = ctx.output("frames", CameraStackOutput)
        # Begun before the camera starts, so a run that is not saving stops here.
        stack.begin(stack_layout(camera, frame, plan, magnification), frames)
        capture = camera.start(frame, plan)
        try:
            details = {"frame": asdict(frame), "plan": asdict(plan), "magnification": magnification}
            stack.note("start", {**details, **capture_details(camera, capture)})
            save_frames(ctx, capture, stack, frames)
        finally:
            camera.stop()
            results = run_results(capture, stack)
            stack.note("results", results)
            ctx.status(summary(results))


def stack_layout(
    camera: ZwoCamera, frame: FrameSettings, plan: Plan, magnification: float
) -> StackLayout:
    roi = fit_roi(camera.info, frame)
    pixel_um = camera.info.pixel_um * roi.bins / magnification
    # A mean of raw frames keeps the precision averaging gains.
    dtype = np.dtype(roi.dtype).name if plan.average == 1 else "float32"
    return StackLayout(
        WIDEFIELD_CHANNEL, roi.height, roi.width, dtype, pixel_um or None, plan.interval_s
    )


def capture_details(camera: ZwoCamera, capture: Capture) -> dict[str, Any]:
    return {"roi": asdict(capture.roi), "buffer_frames": capture.buffers, **camera.metadata()}


def save_frames(ctx: RunContext, capture: Capture, stack: CameraStackOutput, frames: int) -> None:
    """Save ``frames`` frames, each the mean of the plan's group of raw frames."""
    for index in range(frames):
        group = [take_frame(ctx, capture) for _ in range(capture.plan.average)]
        timing = FrameTiming(group[0].t_s, group[-1].t_s, len(group))
        if len(group) == 1:
            stack.add_frame(group[0].pixels, timing)
        else:
            total = np.zeros(group[0].pixels.shape, np.float32)
            for frame in group:
                total += frame.pixels
            stack.add_frame(total / len(group), timing)
        for frame in group:
            capture.release(frame)
        # Measured from the frames saved, so it is right from the second frame on.
        rate = index / timing.t_first_s if timing.t_first_s > 0 else 0.0
        ctx.status(
            f"frame {index + 1}/{frames}, {rate:.1f} fps, buffer {capture.pool_used:.0%} full"
        )


def take_frame(ctx: RunContext, capture: Capture) -> Frame:
    frame = capture.take(ctx.sleep)
    if frame is None:
        raise ZwoError("the camera stopped before the run's frames were in")
    return frame


def run_results(capture: Capture, stack: CameraStackOutput) -> dict[str, Any]:
    """How the run went: frames kept and lost, the rates reached, and the cooler as it went."""
    duration = capture_duration(capture)
    gaps = np.diff([timing.t_first_s for timing in stack.timings])
    return {
        "saved_frames": len(stack),
        "raw_frames_kept": capture.frames_kept,
        "raw_frames_planned": capture.plan.frames,
        "capture_duration_s": round(duration, 4),
        "raw_fps": round(capture.frames_kept / duration, 3) if duration > 0 else None,
        "interval_mean_s": round(float(gaps.mean()), 6) if gaps.size else None,
        "interval_std_s": round(float(gaps.std()), 6) if gaps.size else None,
        "buffer_overruns": capture.overruns,
        "late_time_points": capture.late_points,
        "camera_dropped_frames": capture.camera_dropped,
        "temperature_log": [
            {"t_s": t, "temperature_c": celsius, "cooler_power_pct": power}
            for t, celsius, power in capture.temperatures
        ],
    }


def capture_duration(capture: Capture) -> float:
    """Seconds from the first frame kept to the capture's end; 0 when no frame came."""
    if capture.t0 is None or capture.finished_at is None:
        return 0.0
    return capture.finished_at - capture.t0


def summary(results: dict[str, Any]) -> str:
    """The results as one status line, naming every frame lost or late."""
    text = f"{results['saved_frames']} frames saved"
    if results["raw_fps"]:
        text += f" at {results['raw_fps']:.1f} fps"
    problems = {
        "buffer_overruns": "lost to a full buffer (disk too slow)",
        "camera_dropped_frames": "dropped by the camera or USB",
        "late_time_points": "time points late (interval shorter than a frame)",
    }
    for key, what in problems.items():
        if results[key]:
            text += f"; {results[key]} {what}"
    return text
