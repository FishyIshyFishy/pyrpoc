"""``SpectrumOutput``: intensity per wavelength bin, one spectrum per channel, and the exposure
the detector actually used."""

from __future__ import annotations

from typing import Any

from pyrpoc.core.program_output import program_output_registry
from pyrpoc.core.recording import Recording

from .building_blocks.array_stack import ArrayStack


@program_output_registry.register("spectrum")
class SpectrumOutput(ArrayStack):
    """``(channel, wavelength)`` spectra. Bins carry no units: that is the spectrometer's
    calibration."""

    axes = ("channel", "wavelength")

    def __init__(self, *, name: str, recording: Recording):
        super().__init__(name=name, recording=recording)
        # Seconds per frame as the detector rounded it, which may differ from what was asked.
        self.exposure_s: float | None = None

    def set_exposure(self, seconds: float) -> None:
        with self.lock:
            self.exposure_s = seconds
            self.keep_facts()

    def facts(self) -> dict[str, Any]:
        return {**super().facts(), "exposure_s": self.exposure_s}

    def take(self, facts: dict[str, Any]) -> None:
        super().take(facts)
        exposure = facts["exposure_s"]
        self.exposure_s = None if exposure is None else float(exposure)
