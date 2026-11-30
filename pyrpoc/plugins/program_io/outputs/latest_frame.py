"""``LatestFrameOutput``: the newest image of a stream, replacing the one before."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np

from pyrpoc.core.program_output import program_output_registry
from pyrpoc.core.recording import Recording

from .building_blocks.pacing import ReadPacer
from .image import ImageOutput

# The longest panels go without hearing of a new image while they are still drawing an old one.
PATIENCE_S = 2.0


@program_output_registry.register("latest_frame")
class LatestFrameOutput(ImageOutput):
    """An ``ImageOutput`` holding only its newest image, for watching a stream without filling
    memory, and telling subscribers no faster than they read it. A run that saves keeps the
    last image, written as the output closes."""

    def __init__(self, *, name: str, recording: Recording, root: Path | None):
        super().__init__(name=name, recording=recording, root=root)
        self.pacer = ReadPacer(PATIENCE_S)

    def add(self, array: np.ndarray, channels: Sequence[str]) -> None:
        """Replace the image held, then tell subscribers if they have read the last one."""
        frozen = self.checked(array)
        labels = self.labels_for(frozen, channels)
        with self.lock:
            self.channels = labels
            self.arrays = [frozen]
            tell = self.pacer.should_tell()
        if tell:
            self.changed()

    def __getitem__(self, index: int) -> np.ndarray:
        with self.lock:
            self.pacer.note_read()
            return self.arrays[index]

    def close(self) -> None:
        with self.lock:
            if self.root is not None and self.arrays:
                self.write(self.root, self.arrays[0])
        # So panels show the last image, which pacing may have left untold.
        self.changed()
