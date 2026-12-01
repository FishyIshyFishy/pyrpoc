"""``SpectrumSeriesOutput``: spectra taken one after another, each with when it was taken."""

from __future__ import annotations

from pyrpoc.core.program_output import program_output_registry
from pyrpoc.core.recording import Recording

from .spectrum import SpectrumOutput


@program_output_registry.register("spectrum_series")
class SpectrumSeriesOutput(SpectrumOutput):
    """A ``SpectrumOutput`` whose spectrum ``i`` was read from ``times_s[i][0]`` to
    ``times_s[i][1]`` seconds after the series began."""

    def __init__(self, *, name: str, recording: Recording):
        super().__init__(name=name, recording=recording)
        self.times_s: list[tuple[float, float]] = []

    def mark_time(self, start_s: float, end_s: float) -> None:
        """When the spectrum just added was read."""
        # A line each, not a fact: a series may run to many thousands.
        with self.lock:
            self.times_s.append((start_s, end_s))
            self.storage.extend(self.name, [[start_s, end_s]])

    def reopen(self) -> None:
        super().reopen()
        lines = self.storage.lines(self.name)
        self.times_s = [(float(start), float(end)) for start, end in lines]
