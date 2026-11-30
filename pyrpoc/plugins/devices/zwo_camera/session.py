"""``ZwoSession``: one open camera and the one thread that calls it. Commands run between frames, a
capture streams into its pool, the cooler is read every second, and a warm-up raises the set
point step by step."""

# One thread owns the camera so nothing else calls the SDK while a frame is read, and a slow USB
# call never holds up the GUI: the GUI reads ``telemetry``, which that thread keeps current.

from __future__ import annotations

import concurrent.futures
import logging
import queue
import threading
import time
from collections.abc import Callable
from concurrent.futures import Future
from dataclasses import dataclass
from typing import Any, TypeVar

import numpy as np

from .capture import Capture, Plan
from .sdk import Backend, ZwoError
from .settings import FrameSettings, fit_roi, read_timeout_ms, watchdog_s

log = logging.getLogger(__name__)

T = TypeVar("T")

# How long an idle thread waits for a command before it reads the cooler again.
IDLE_WAIT_S = 0.2
POLL_S = 1.0
CAPTURE_POLL_S = 2.0
COMMAND_TIMEOUT_S = 30.0
# A capture always has a few buffers, however small its RAM budget.
MIN_BUFFERS = 4
AUTO_GAIN_PERIOD_S = 0.3
AUTO_GAIN_MAX = 400
WARM_UP_TARGET_C = 15.0
# A warm-up is done once the sensor is this close to its target.
WARM_UP_MARGIN_C = 3.0


@dataclass(frozen=True)
class Telemetry:
    """What the camera last reported: the sensor temperature, the cooler, the gain, the frame
    rate, how full a running capture's buffer is (0 to 1), a warm-up's set point while one
    runs, and the last fault."""

    temperature_c: float | None
    cooler_power_pct: int | None
    cooler_on: bool
    target_c: int | None
    gain: int | None
    fps: float
    buffer_used: float | None
    warming_to_c: float | None
    fault: str


NO_TELEMETRY = Telemetry(None, None, False, None, None, 0.0, None, None, "")


@dataclass
class WarmUp:
    """A warm-up under way: the set point it has reached, how fast it rises, and when it gives
    up waiting for the sensor."""

    setpoint_c: float
    rate_c_per_min: float
    stepped_at: float
    deadline: float


class ZwoSession:
    """One open camera, called only from its own thread."""

    def __init__(self, backend: Backend, target_c: int):
        self.backend = backend
        self.commands: queue.Queue[tuple[Callable[[], Any], Future[Any]]] = queue.Queue()
        self.capture: Capture | None = None
        self.warm_up: WarmUp | None = None
        self.quitting = False
        # Replaced whole, never changed in place, so the GUI reads it without a lock.
        self.telemetry = NO_TELEMETRY
        self.timeout_ms = read_timeout_ms(0)
        self.watchdog = watchdog_s(0)
        self.last_frame_at = 0.0
        self.next_poll = 0.0
        self.next_gain_step = 0.0
        self.fps_count = 0
        self.fps_since = 0.0
        self.fps = 0.0
        self.dropped_at_start = 0
        if "CoolerOn" in backend.controls:
            self.cool_to(target_c)
        self.thread = threading.Thread(target=self.loop, name="zwo-camera", daemon=True)
        self.thread.start()

    # Called from other threads.

    def call(self, command: Callable[[], T]) -> T:
        """Run ``command`` on the camera's thread, between frames, and return its result."""
        if not self.thread.is_alive():
            raise ZwoError("the camera's thread has stopped; disconnect and reconnect the camera")
        done: Future[T] = Future()
        self.commands.put((command, done))
        try:
            return done.result(timeout=COMMAND_TIMEOUT_S)
        except concurrent.futures.TimeoutError:
            raise ZwoError(f"the camera did not answer within {COMMAND_TIMEOUT_S:g} s") from None

    def start(
        self, settings: FrameSettings, plan: Plan, bandwidth_pct: int, buffer_bytes: int
    ) -> Capture:
        """Apply ``settings`` and stream, keeping what ``plan`` asks for in a pool of about
        ``buffer_bytes``."""
        return self.call(lambda: self.begin(settings, plan, bandwidth_pct, buffer_bytes))

    def stop(self) -> None:
        """End the capture, if one is running, and stop streaming."""
        self.call(lambda: self.end_capture("") if self.capture is not None else None)

    def close(self) -> None:
        """End any capture, switch the cooler off, close the camera and end the thread."""
        self.call(self.shut)
        self.thread.join(timeout=COMMAND_TIMEOUT_S)

    # The camera's thread.

    def loop(self) -> None:
        while not self.quitting:
            self.run_commands()
            if self.capture is not None:
                self.stream_step(self.capture)
            now = time.perf_counter()
            if not self.quitting and now >= self.next_poll:
                self.poll(now)

    def next_command(self, block: bool) -> tuple[Callable[[], Any], Future[Any]] | None:
        try:
            if block:
                return self.commands.get(timeout=IDLE_WAIT_S)
            return self.commands.get_nowait()
        except queue.Empty:
            return None

    def run_commands(self) -> None:
        command = self.next_command(block=self.capture is None)
        while command is not None:
            action, done = command
            # Forwarded, not raised: the caller waiting on ``done`` raises it on its own thread.
            try:
                done.set_result(action())
            except Exception as exc:
                done.set_exception(exc)
            command = self.next_command(block=False)

    def shut(self) -> None:
        if self.capture is not None:
            self.end_capture("the camera was disconnected")
        self.warm_up = None
        if "CoolerOn" in self.backend.controls:
            self.backend.set("CoolerOn", 0)
        self.quitting = True
        self.backend.close()

    def begin(
        self, settings: FrameSettings, plan: Plan, bandwidth_pct: int, buffer_bytes: int
    ) -> Capture:
        if self.capture is not None:
            raise ZwoError("the camera is already capturing")
        if self.warm_up is not None:
            raise ZwoError("the sensor is warming up; set a temperature to stop the warm-up")
        roi = fit_roi(self.backend.info, settings)
        self.apply(settings, bandwidth_pct)
        self.backend.set_roi(roi)
        buffers = max(MIN_BUFFERS, buffer_bytes // roi.frame_bytes)
        if plan.frames is not None:
            buffers = min(buffers, plan.frames + 2)
        capture = Capture(roi, plan, buffers)
        self.dropped_at_start = self.backend.dropped_frames()
        self.backend.start_video()
        self.last_frame_at = self.fps_since = time.perf_counter()
        self.fps_count = 0
        self.capture = capture
        return capture

    def apply(self, settings: FrameSettings, bandwidth_pct: int) -> None:
        """Set the exposure, gain and USB link, refusing values outside the camera's range."""
        controls = self.backend.controls
        self.set_exposure(settings.exposure_us)
        self.set_in_range("Gain", settings.gain)
        if "BandWidth" in controls:
            self.backend.set("BandWidth", controls["BandWidth"].clamp(bandwidth_pct))
        if "HighSpeedMode" in controls:
            self.backend.set("HighSpeedMode", int(settings.high_speed))

    def adjust(self, exposure_us: int, gain: int | None) -> None:
        """Change the exposure, and the gain unless it is None, while streaming."""

        def change() -> None:
            self.set_exposure(exposure_us)
            if gain is not None:
                self.set_in_range("Gain", gain)

        self.call(change)

    def set_exposure(self, exposure_us: int) -> None:
        self.set_in_range("Exposure", exposure_us)
        self.timeout_ms = read_timeout_ms(exposure_us)
        self.watchdog = watchdog_s(exposure_us)

    def set_in_range(self, name: str, value: int) -> None:
        control = self.backend.controls[name]
        if not control.minimum <= value <= control.maximum:
            raise ZwoError(
                f"{name.lower()} must be {control.minimum}-{control.maximum}, not {value}"
            )
        self.backend.set(name, value)

    def stream_step(self, capture: Capture) -> None:
        # The hardware is a boundary: a failed read ends the capture with its reason.
        try:
            self.read_one(capture)
        except ZwoError as exc:
            self.end_capture(str(exc))

    def read_one(self, capture: Capture) -> None:
        buffer = capture.target()
        arrived = self.backend.read_frame(buffer, self.timeout_ms)
        now = time.perf_counter()
        if not arrived:
            capture.give_back(buffer)
            if now - self.last_frame_at > self.watchdog:
                stalled = now - self.last_frame_at
                raise ZwoError(f"no frame for {stalled:.1f} s; is the USB cable loose?")
            return
        self.last_frame_at = now
        self.count_frame(now)
        if capture.plan.auto_gain and now >= self.next_gain_step:
            self.next_gain_step = now + AUTO_GAIN_PERIOD_S
            self.steer_gain(buffer)
        capture.offer(buffer, now)
        if capture.ended.is_set():
            self.end_capture("")

    def end_capture(self, fault: str) -> None:
        capture = self.capture
        if capture is None:
            return
        self.capture = None
        self.fps = 0.0
        # Counted before the fault is passed on, so a failed run still reports them.
        try:
            self.backend.stop_video()
            capture.camera_dropped = self.backend.dropped_frames() - self.dropped_at_start
        except ZwoError as exc:
            fault = fault or str(exc)
        capture.finished_at = time.perf_counter()
        if fault:
            capture.fail(fault)
        else:
            capture.ended.set()

    def count_frame(self, now: float) -> None:
        self.fps_count += 1
        if now - self.fps_since >= 1.0:
            self.fps = self.fps_count / (now - self.fps_since)
            self.fps_count, self.fps_since = 0, now

    def steer_gain(self, frame: np.ndarray) -> None:
        """Nudge the gain toward a frame about 40% of full scale."""
        full = 255.0 if frame.dtype == np.uint8 else 65535.0
        level = float(frame[::8, ::8].mean()) / full
        gain = self.backend.get("Gain")
        if level < 0.25:
            wanted = gain + max(5, int(15 * (0.4 - level) / 0.4))
        elif level > 0.55:
            wanted = gain - max(5, int(15 * (level - 0.4) / 0.6))
        else:
            return
        control = self.backend.controls["Gain"]
        wanted = int(min(max(wanted, control.minimum), min(control.maximum, AUTO_GAIN_MAX)))
        if wanted != gain:
            self.backend.set("Gain", wanted)

    def poll(self, now: float) -> None:
        self.next_poll = now + (POLL_S if self.capture is None else CAPTURE_POLL_S)
        # The hardware is a boundary: a failed read is shown, and tried again next time.
        try:
            self.telemetry = self.read_telemetry(now)
        except ZwoError as exc:
            self.telemetry = Telemetry(None, None, False, None, None, 0.0, None, None, str(exc))

    def read_telemetry(self, now: float) -> Telemetry:
        backend, controls = self.backend, self.backend.controls
        temperature = backend.get("Temperature") / 10 if "Temperature" in controls else None
        power = backend.get("CoolerPowerPerc") if "CoolerPowerPerc" in controls else None
        if self.warm_up is not None:
            self.step_warm_up(self.warm_up, now, temperature)
        capture = self.capture
        if capture is not None and capture.t0 is not None:
            capture.temperatures.append((round(now - capture.t0, 3), temperature, power))
        return Telemetry(
            temperature_c=temperature,
            cooler_power_pct=power,
            cooler_on="CoolerOn" in controls and bool(backend.get("CoolerOn")),
            target_c=backend.get("TargetTemp") if "TargetTemp" in controls else None,
            gain=backend.get("Gain"),
            fps=self.fps,
            buffer_used=None if capture is None else capture.pool_used,
            warming_to_c=None if self.warm_up is None else self.warm_up.setpoint_c,
            fault="",
        )

    # The cooler, on the camera's thread.

    def cool_to(self, target_c: int) -> None:
        """Switch the cooler on toward ``target_c``, ending any warm-up."""
        controls = self.backend.controls
        if "CoolerOn" not in controls:
            raise ZwoError(f"{self.backend.info.name} has no cooler")
        self.warm_up = None
        self.backend.set("TargetTemp", controls["TargetTemp"].clamp(target_c))
        self.backend.set("CoolerOn", 1)

    def cooler_off(self) -> None:
        self.warm_up = None
        if "CoolerOn" in self.backend.controls:
            self.backend.set("CoolerOn", 0)

    def begin_warm_up(self, rate_c_per_min: float) -> str:
        """Raise the set point gradually to ``WARM_UP_TARGET_C``, then switch the cooler off;
        say what it will do."""
        if self.capture is not None:
            raise ZwoError("a run is capturing; stop it before warming up")
        backend = self.backend
        if "CoolerOn" not in backend.controls:
            return f"{backend.info.name} has no cooler"
        temperature = backend.get("Temperature") / 10
        if not backend.get("CoolerOn") or temperature >= WARM_UP_TARGET_C - WARM_UP_MARGIN_C:
            self.cooler_off()
            return "No warm-up needed; the cooler is off"
        now = time.perf_counter()
        expected_s = (WARM_UP_TARGET_C - temperature) / rate_c_per_min * 60
        self.warm_up = WarmUp(temperature, rate_c_per_min, now, now + 2 * expected_s + 120)
        self.next_poll = 0.0
        return (
            f"Warming from {temperature:.1f} °C at {rate_c_per_min:g} °C/min, "
            f"about {expected_s / 60:.0f} min, then the cooler goes off"
        )

    def step_warm_up(self, warm_up: WarmUp, now: float, temperature: float | None) -> None:
        rise = warm_up.rate_c_per_min * (now - warm_up.stepped_at) / 60
        warm_up.setpoint_c = min(WARM_UP_TARGET_C, warm_up.setpoint_c + rise)
        warm_up.stepped_at = now
        control = self.backend.controls["TargetTemp"]
        self.backend.set("TargetTemp", control.clamp(round(warm_up.setpoint_c)))
        reached = warm_up.setpoint_c >= WARM_UP_TARGET_C and (
            temperature is not None and temperature >= WARM_UP_TARGET_C - WARM_UP_MARGIN_C
        )
        if reached or now > warm_up.deadline:
            if not reached:
                log.warning("ZWO warm-up timed out at %s °C; cooler off anyway", temperature)
            self.cooler_off()

    def control_values(self) -> dict[str, int]:
        """Every control's value now, leaving out any the camera will not report."""
        values: dict[str, int] = {}
        for name in self.backend.controls:
            # The hardware is a boundary: some models refuse to read some read-only controls.
            try:
                values[name] = self.backend.get(name)
            except ZwoError:
                log.debug("ZWO control %s could not be read", name)
        return values
