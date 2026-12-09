"""``RigMicroscope``: one scanner's AO channels, the DAQ and the Prior stage, as a Microscope."""

from __future__ import annotations

import time

import numpy as np

from pyrpoc.core.program import RunContext
from pyrpoc.plugins.devices import DAQ, PriorStage
from pyrpoc.plugins.program_io.inputs import AI_CHANNELS
from pyrpoc.plugins.programs.building_blocks.settings import AiRange, ScanGeometry, rate_hz

from ...functions.galvo_raster import Raster, ai_labels, pixel_samples, raster_waveform
from ..interfaces.microscope import DigitalLine


class RigMicroscope:
    """The rig a run claimed: rasters are built once per scan geometry and kept."""

    def __init__(self, ctx: RunContext, ao_channels: tuple[int, ...]):
        self.ctx = ctx
        self.daq = ctx.devices[DAQ]
        self.ao_channels = ao_channels
        self.stage = ctx.devices[PriorStage]
        self.sample_rate_hz = rate_hz(ctx.inputs)
        self.ai_range = AiRange.from_inputs(ctx.inputs)
        self.channels = ctx.inputs[AI_CHANNELS]
        self.rasters: dict[tuple[ScanGeometry, tuple[DigitalLine, ...]], Raster] = {}

    @property
    def channel_labels(self) -> list[str]:
        return ai_labels(self.channels)

    def raster(self, scan: ScanGeometry, lines: tuple[DigitalLine, ...]) -> Raster:
        key = (scan, lines)
        if key not in self.rasters:
            samples = pixel_samples(scan.dwell_time_us, self.sample_rate_hz)
            waveform = raster_waveform(scan, samples)
            device = self.daq.config.device_name
            high = np.ones(waveform.shape[1], dtype=bool)
            ttl = {f"{device}/port{each.port}/line{each.line}": high for each in lines}
            self.rasters[key] = Raster(
                self.daq,
                self.ao_channels,
                self.channels,
                scan,
                self.sample_rate_hz,
                self.ai_range,
                samples,
                waveform,
                ttl,
            )
        return self.rasters[key]

    def scan(self, scan: ScanGeometry, lines: tuple[DigitalLine, ...]) -> np.ndarray:
        return self.raster(scan, lines).frame()

    def xy(self) -> tuple[float, float]:
        return self.stage.xy_position()

    def z(self) -> float:
        return self.stage.z_position()

    def move_xy(self, x_um: float, y_um: float) -> None:
        self.stage.move_xy_to(x_um, y_um)
        self.stage.wait_until_stopped("xy", self.ctx.sleep)

    def move_z(self, z_um: float) -> None:
        self.stage.move_z_to(z_um)
        self.stage.wait_until_stopped("z", self.ctx.sleep)

    def now(self) -> float:
        # Wall time, not monotonic: a loop carried on after the computer restarts must find its
        # due times still meaning the same moments.
        return time.time()

    def wait(self, seconds: float) -> None:
        self.ctx.sleep(seconds)

    def stop(self) -> None:
        self.stage.stop_smoothly()
