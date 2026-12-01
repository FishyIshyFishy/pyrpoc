"""``HyperspectralOutput``: images taken one per delay of a delay sweep, each with the delay stage
position it was taken at."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from pyrpoc.core.program_output import program_output_registry
from pyrpoc.core.recording import Recording

from .image import ImageOutput


@program_output_registry.register("hyperspectral")
class HyperspectralOutput(ImageOutput):
    """An ``ImageOutput`` whose image ``i`` was taken with the delay stage at ``delays_um[i]``.
    The delays are kept after every image, so a sweep cut short still says where each image
    was taken."""

    def __init__(self, *, name: str, recording: Recording):
        super().__init__(name=name, recording=recording)
        self.delays_um: list[float] = []

    def add_at(self, delay_um: float, array: np.ndarray, channels: Sequence[str]) -> None:
        """Add the ``(C, H, W)`` image taken with the delay stage at ``delay_um``."""
        # Under one lock, so a reader never finds an image without its delay.
        with self.lock:
            self.delays_um.append(delay_um)
            self.put(array, channels)
            self.keep_facts()
        self.changed()

    def delays(self) -> tuple[float, ...]:
        """The delay of every image so far, in the order taken."""
        with self.lock:
            return tuple(self.delays_um)

    def facts(self) -> dict[str, Any]:
        return {**super().facts(), "delays_um": self.delays_um}

    def take(self, facts: dict[str, Any]) -> None:
        super().take(facts)
        self.delays_um = [float(each) for each in facts["delays_um"]]
