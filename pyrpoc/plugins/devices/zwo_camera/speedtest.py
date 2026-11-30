"""The speed test: the frame rate the camera reaches in several readouts, how fast a folder
takes frames, and what the two mean for a run."""

# The exposure is held at the camera's minimum, so the rates show the sensor and USB limit; a
# run's own rate cannot pass 1 / exposure on top of that.

from __future__ import annotations

import os
import threading
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from .capture import Capture, Plan
from .sdk import ZwoError
from .session import ZwoSession
from .settings import FrameSettings

# Frames are skipped this long after each change, while the stream settles.
SETTLE_S = 0.7
MEASURE_S = 2.0
DISK_TEST_BYTES = 1_500_000_000
# About one 16-bit frame of the ASI294MM Pro's full sensor, written at a time.
DISK_BLOCK_BYTES = 1 << 24
GIB = 1 << 30


class SpeedTestStopped(Exception):
    """The user stopped the test."""


@dataclass(frozen=True)
class SpeedCase:
    label: str
    settings: FrameSettings


@dataclass(frozen=True)
class SpeedResult:
    """What one readout reached: its frame size and type, frames and megabytes a second, and
    frames the camera or USB dropped."""

    label: str
    width: int
    height: int
    bits: int
    bins: int
    fps: float
    mb_per_s: float
    dropped: int


def speed_cases(session: ZwoSession) -> list[SpeedCase]:
    """The readouts to try: the full sensor and common regions in 8 and 16 bits, then
    binning and the slower ADC mode where the camera has them."""
    backend = session.backend
    info, controls = backend.info, backend.controls
    full = FrameSettings(
        info.max_width,
        info.max_height,
        1,
        8,
        controls["Exposure"].minimum,
        controls["Gain"].default,
        True,
    )
    cases = [
        SpeedCase("Full sensor", full),
        SpeedCase("Full sensor", replace(full, bit_depth=16)),
        SpeedCase("Half height", replace(full, height=full.height // 2)),
        SpeedCase("Half width", replace(full, width=full.width // 2)),
        SpeedCase("2048 x 2048", replace(full, width=2048, height=2048)),
        SpeedCase("2048 x 2048", replace(full, width=2048, height=2048, bit_depth=16)),
        SpeedCase("1024 x 1024", replace(full, width=1024, height=1024)),
    ]
    if 2 in info.bins:
        binned = replace(full, bins=2, width=full.width // 2, height=full.height // 2)
        cases.append(SpeedCase("2x2 binning", binned))
    if "HighSpeedMode" in controls:
        cases.append(SpeedCase("Full sensor, high-speed off", replace(full, high_speed=False)))
    return cases


def run_camera_test(
    session: ZwoSession,
    bandwidth_pct: int,
    stopped: threading.Event,
    on_result: Callable[[SpeedResult], None],
) -> list[SpeedResult]:
    """Measure every case in turn, handing each result to ``on_result`` as it comes."""
    results = []
    for case in speed_cases(session):
        result = measure(session, case, bandwidth_pct, stopped)
        on_result(result)
        results.append(result)
    return results


def measure(
    session: ZwoSession, case: SpeedCase, bandwidth_pct: int, stopped: threading.Event
) -> SpeedResult:
    # A buffer of 0 bytes gets the fewest buffers; frames are handed back as soon as counted.
    capture = session.start(case.settings, Plan(0.0, 1, None, False), bandwidth_pct, 0)
    try:
        count_frames(capture, SETTLE_S, stopped)
        started = time.perf_counter()
        frames = count_frames(capture, MEASURE_S, stopped)
        elapsed = time.perf_counter() - started
    finally:
        session.stop()
    roi = capture.roi
    fps = frames / elapsed
    return SpeedResult(
        case.label,
        roi.width,
        roi.height,
        case.settings.bit_depth,
        roi.bins,
        fps,
        fps * roi.frame_bytes / 1e6,
        capture.camera_dropped,
    )


def count_frames(capture: Capture, seconds: float, stopped: threading.Event) -> int:
    """How many frames the camera delivers in ``seconds``."""
    ends = time.perf_counter() + seconds
    count = 0
    while time.perf_counter() < ends:
        if stopped.is_set():
            raise SpeedTestStopped
        frame = capture.take(lambda _seconds: None)
        if frame is None:
            raise ZwoError("the stream ended during the speed test")
        capture.release(frame)
        count += 1
    return count


def disk_speed(folder: Path, stopped: threading.Event) -> float:
    """Megabytes a second ``folder`` takes frame-sized writes at, timed until they are on the
    disk itself rather than in Windows' cache."""
    blocks = DISK_TEST_BYTES // DISK_BLOCK_BYTES
    # Random, so nothing on the way can shrink it.
    block = np.random.default_rng().integers(0, 255, DISK_BLOCK_BYTES, dtype=np.uint8).tobytes()
    path = folder / f"pyrpoc_speed_test_{uuid.uuid4().hex[:8]}.tmp"
    started = time.perf_counter()
    try:
        with path.open("wb") as file:
            for _ in range(blocks):
                if stopped.is_set():
                    raise SpeedTestStopped
                file.write(block)
            file.flush()
            os.fsync(file.fileno())
        elapsed = time.perf_counter() - started
    finally:
        path.unlink(missing_ok=True)
    return blocks * DISK_BLOCK_BYTES / 1e6 / elapsed


def camera_advice(results: list[SpeedResult]) -> list[str]:
    """What the rates say limits the camera, in plain words."""
    by_label = {(each.label, each.bits): each for each in results}
    full, full16 = by_label.get(("Full sensor", 8)), by_label.get(("Full sensor", 16))
    half_h, half_w = by_label.get(("Half height", 8)), by_label.get(("Half width", 8))
    advice = []
    if full and half_h and half_w:
        if half_h.fps > 1.5 * full.fps and half_w.fps < 1.25 * full.fps:
            advice.append("Speed follows the number of rows: lower the height, not the width.")
        elif half_h.fps > 1.5 * full.fps and half_w.fps > 1.5 * full.fps:
            advice.append(
                "Speed follows the pixel count (USB limit): a smaller region or 8-bit "
                "helps either way."
            )
    if full and full16 and full.fps > 1.6 * full16.fps:
        advice.append("8-bit is much faster than 16-bit: the USB link is the bottleneck.")
    if full and full.mb_per_s < 150:
        advice.append(
            "The data rate is low (under 150 MB/s): plug the camera into a USB3 port "
            "on the PC itself, with no hub or extension."
        )
    if any(each.dropped for each in results):
        advice.append("Frames were dropped: try USB Bandwidth at 80-90%, or another USB3 port.")
    return advice


def disk_advice(disk_mb_per_s: float, results: list[SpeedResult], buffer_gb: float) -> list[str]:
    """Whether the folder keeps up with each full-sensor rate, and how long the RAM buffer
    lasts when it does not."""
    advice = [f"The folder takes {disk_mb_per_s:.0f} MB/s."]
    buffer_mb = buffer_gb * GIB / 1e6
    for result in results:
        if result.label != "Full sensor":
            continue
        name = f"Full sensor {result.bits}-bit ({result.mb_per_s:.0f} MB/s)"
        behind = result.mb_per_s - disk_mb_per_s
        if behind <= 0:
            advice.append(f"{name}: saving keeps up, so runs of any length are safe.")
            continue
        lasts_s = buffer_mb / behind
        frames = lasts_s * result.fps
        advice.append(
            f"{name}: saving falls behind; the {buffer_gb:g} GB buffer fills after about "
            f"{lasts_s:.0f} s ({frames:.0f} frames), then frames are lost."
        )
    return advice
