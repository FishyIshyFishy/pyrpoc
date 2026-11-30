"""The Simulated ZWO Camera: a ZWO camera whose frames are drifting, flickering cells drawn at
the pace a real ASI294MM Pro would deliver them over USB3, with its cooler."""

# Self-contained rather than drawn from the simulated dish: it is for trying the ZWO programs
# and their speed without the camera, not for imaging a sample.

from __future__ import annotations

import threading
import time
from dataclasses import dataclass

import numpy as np

from pyrpoc.core.device import device_registry
from pyrpoc.plugins.devices.zwo_camera.device import ZwoCamera
from pyrpoc.plugins.devices.zwo_camera.sdk import (
    IMG_RAW16,
    Backend,
    CameraInfo,
    ControlRange,
    Roi,
    ZwoError,
)

USB3_BYTES_PER_S = 380e6
# Frames the simulated SDK holds before it starts dropping them, as the real one does.
SDK_RING_DEPTH = 3
# The frames drawn per setting, cycled through, and the memory they may take.
BANK_BYTES = 256e6
MAX_BANK = 12
ADC_BITS = 14
AMBIENT_C = 22.0
# How far below ambient the cooler can pull, and how fast the sensor follows it.
COOLER_DELTA_C = 38.0
COOLER_TAU_S = 20.0
CELLS = 70

INFO = CameraInfo(
    name="ZWO ASI294MM Pro (simulated)",
    serial="SIMULATED",
    max_width=4144,
    max_height=2822,
    pixel_um=4.63,
    bins=(1, 2, 3, 4),
    bit_depth=ADC_BITS,
    electrons_per_adu=1.0,
    color=False,
    cooled=True,
    usb3_camera=True,
    usb3_host=True,
    trigger_modes=(),
)


def control(minimum: int, maximum: int, default: int, writable: bool) -> ControlRange:
    # Each control's SDK id is its place in the table; nothing here looks it up.
    return ControlRange(0, minimum, maximum, default, writable)


CONTROLS = {
    "Gain": control(0, 570, 120, True),
    "Exposure": control(32, 2_000_000_000, 10_000, True),
    "Offset": control(0, 80, 8, True),
    "BandWidth": control(40, 100, 50, True),
    "HighSpeedMode": control(0, 1, 0, True),
    "Temperature": control(-500, 1000, 220, False),
    "CoolerPowerPerc": control(0, 100, 0, False),
    "TargetTemp": control(-40, 30, 0, True),
    "CoolerOn": control(0, 1, 0, True),
}


@dataclass(frozen=True)
class Cells:
    """Gaussian cells across the whole sensor: where each sits, how big and bright it is, how
    far it drifts and when it flickers."""

    x: np.ndarray
    y: np.ndarray
    sigma: np.ndarray
    amplitude: np.ndarray
    drift_x: np.ndarray
    drift_y: np.ndarray
    phase: np.ndarray

    @classmethod
    def scattered(cls, rng: np.random.Generator) -> Cells:
        return cls(
            rng.uniform(0, INFO.max_width, CELLS),
            rng.uniform(0, INFO.max_height, CELLS),
            rng.uniform(10, 35, CELLS),
            rng.uniform(0.3, 1.0, CELLS),
            rng.normal(0, 6, CELLS),
            rng.normal(0, 6, CELLS),
            rng.uniform(0, 2 * np.pi, CELLS),
        )


class SimulatedBackend(Backend):
    """The ``Backend`` of a simulated camera: frame timing set by exposure and the USB link,
    frames dropped when read too slowly, and a cooler that settles with a time constant."""

    def __init__(self) -> None:
        self.info = INFO
        self.controls = dict(CONTROLS)
        self.values = {name: each.default for name, each in CONTROLS.items()}
        self.rng = np.random.default_rng(1)
        self.cells = Cells.scattered(self.rng)
        self.roi = Roi(0, 0, INFO.max_width, INFO.max_height, 1, IMG_RAW16)
        self.lock = threading.Lock()
        self.streaming = False
        self.bank: list[np.ndarray] = []
        self.bank_key: tuple[object, ...] = ()
        self.started_at = 0.0
        self.period_s = 1.0
        self.next_index = 0
        self.dropped = 0
        self.sensor_c = AMBIENT_C
        self.sensor_at = time.perf_counter()

    def get(self, name: str) -> int:
        if name == "Temperature":
            return round(self.settle_sensor() * 10)
        if name == "CoolerPowerPerc":
            if not self.values["CoolerOn"]:
                return 0
            return int(np.clip((AMBIENT_C - self.settle_sensor()) / 40 * 100 + 5, 0, 100))
        return self.values[name]

    def set(self, name: str, value: int) -> None:
        if not self.controls[name].writable:
            raise ZwoError(f"{name} is read-only")
        self.settle_sensor()
        self.values[name] = self.controls[name].clamp(value)

    def settle_sensor(self) -> float:
        now = time.perf_counter()
        elapsed, self.sensor_at = now - self.sensor_at, now
        floor = AMBIENT_C - COOLER_DELTA_C
        goal = max(self.values["TargetTemp"], floor) if self.values["CoolerOn"] else AMBIENT_C
        self.sensor_c = goal + (self.sensor_c - goal) * float(np.exp(-elapsed / COOLER_TAU_S))
        return self.sensor_c

    def set_roi(self, roi: Roi) -> None:
        if self.streaming:
            raise ZwoError("video mode active")
        self.roi = roi

    def frame_period_s(self) -> float:
        bandwidth = self.values["BandWidth"] / 100
        speed = 1.0 if self.values["HighSpeedMode"] else 0.8
        readout = self.roi.frame_bytes / (USB3_BYTES_PER_S * bandwidth * speed) + 0.0008
        return max(self.values["Exposure"] / 1e6, readout)

    def start_video(self) -> None:
        with self.lock:
            self.draw_bank()
            self.streaming = True
            self.started_at = time.perf_counter()
            self.period_s = self.frame_period_s()
            self.next_index = 0

    def stop_video(self) -> None:
        self.streaming = False

    def read_frame(self, out: np.ndarray, timeout_ms: int) -> bool:
        if not self.streaming:
            raise ZwoError("could not read a frame: video capture not started")
        now = time.perf_counter()
        newest = int((now - self.started_at) / self.period_s) - 1
        if newest - self.next_index >= SDK_RING_DEPTH:
            skipped = newest - self.next_index - SDK_RING_DEPTH + 1
            self.dropped += skipped
            self.next_index += skipped
        wait = self.started_at + (self.next_index + 1) * self.period_s - now
        if wait > timeout_ms / 1000:
            time.sleep(timeout_ms / 1000)
            return False
        time.sleep(max(wait, 0.0))
        np.copyto(out, self.bank[self.next_index % len(self.bank)])
        self.next_index += 1
        return True

    def dropped_frames(self) -> int:
        return self.dropped

    def close(self) -> None:
        self.streaming = False

    def draw_bank(self) -> None:
        """Draw the frames for the current settings, once per change of them."""
        key = (self.roi, self.values["Exposure"], self.values["Gain"], self.values["Offset"])
        if key == self.bank_key:
            return
        count = int(np.clip(BANK_BYTES // self.roi.frame_bytes, 2, MAX_BANK))
        self.bank = [self.draw_frame(index / count) for index in range(count)]
        self.bank_key = key

    def draw_frame(self, phase: float) -> np.ndarray:
        """One frame at ``phase`` (0 to 1) of the cells' drift and flicker, with shot and read
        noise, digitised as the camera would."""
        roi = self.roi
        signal = self.light(phase)
        electrons = signal * (self.values["Exposure"] / 1000) * roi.bins**2
        noise = self.rng.standard_normal(electrons.shape, np.float32)
        electrons = electrons + noise * np.sqrt(electrons + 9.0)
        electrons_per_adu = 4.0 / 10 ** (self.values["Gain"] / 200)
        top = 2**ADC_BITS - 1
        adu = np.clip(electrons / electrons_per_adu + self.values["Offset"] * 4, 0, top)
        if roi.image_type == IMG_RAW16:
            # The camera left-aligns its ADC's bits in 16-bit frames.
            return adu.astype(np.uint16) << (16 - ADC_BITS)
        return (adu / 2 ** (ADC_BITS - 8)).astype(np.uint8)

    def light(self, phase: float) -> np.ndarray:
        """Electrons per millisecond reaching each binned pixel of the region."""
        roi, cells = self.roi, self.cells
        ys = (roi.start_y + np.arange(roi.height)) * roi.bins
        xs = (roi.start_x + np.arange(roi.width)) * roi.bins
        signal = np.full((roi.height, roi.width), 40.0, np.float32)
        turn = 2 * np.pi * phase
        for i in range(CELLS):
            cx = cells.x[i] + cells.drift_x[i] * np.sin(turn)
            cy = cells.y[i] + cells.drift_y[i] * np.cos(turn)
            sigma = cells.sigma[i]
            near_x = np.nonzero(np.abs(xs - cx) < 4 * sigma)[0]
            near_y = np.nonzero(np.abs(ys - cy) < 4 * sigma)[0]
            if near_x.size == 0 or near_y.size == 0:
                continue
            brightness = 800.0 * cells.amplitude[i] * (0.7 + 0.3 * np.sin(turn + cells.phase[i]))
            gx = np.exp(-0.5 * ((xs[near_x] - cx) / sigma) ** 2)
            gy = np.exp(-0.5 * ((ys[near_y] - cy) / sigma) ** 2)
            rows = slice(near_y[0], near_y[-1] + 1)
            columns = slice(near_x[0], near_x[-1] + 1)
            signal[rows, columns] += brightness * np.outer(gy, gx)
        return signal


@device_registry.register("simulated_zwo_camera")
class SimulatedZwoCamera(ZwoCamera):
    display_name = "Simulated ZWO Camera"

    def open_backend(self) -> Backend:
        return SimulatedBackend()
