"""``UnitFramesOutput``: the frames a loop took of its units, each centred on where its unit was
tracked to."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass

import numpy as np

from pyrpoc.core.program_output import program_output_registry
from pyrpoc.core.recording import Recording
from pyrpoc.core.storage import Stack

from .building_blocks.array_stack import stored
from .image import ImageOutput


@dataclass(frozen=True)
class FrameTag:
    """Whose frame it is, by the number the loop gave the unit, in which routine, and the dish
    position of its top-left pixel."""

    unit: int
    routine: str
    left_um: float
    top_um: float

    @property
    def series(self) -> str:
        """The name of the stack its frame is kept in: its unit's frames in its routine."""
        return f"{self.routine}_unit{self.unit}"


@program_output_registry.register("unit_frames")
class UnitFramesOutput(ImageOutput):
    """An ``ImageOutput`` of every frame in the order taken, frame ``i`` tagged ``tags[i]``.
    Each unit's frames in each routine are kept as a stack of their own, so saved, a unit opens
    elsewhere held still. The tags are kept one a line as the frames are added."""

    def __init__(self, *, name: str, recording: Recording):
        super().__init__(name=name, recording=recording)
        self.tags: list[FrameTag] = []
        # Where frame ``i`` lies in the stack of its unit and routine.
        self.places: list[int] = []
        # How many frames each stack holds, by its name.
        self.counts: dict[str, int] = {}

    def series(self, tag: FrameTag) -> Stack:
        return self.storage.pictures(self.name, tag.series, self.channels)

    def add_frame(self, array: np.ndarray, channels: Sequence[str], tag: FrameTag) -> None:
        self.check(array)
        with self.lock:
            first = self.begin(self.labels_for(array, channels))
            series = self.series(tag)
            series.append(stored(array))
            self.note(tag)
            self.storage.extend(self.name, [asdict(tag)])
            if first:
                self.keep_facts()
        self.changed()

    def note(self, tag: FrameTag) -> None:
        """Take ``tag`` as the next frame's, which lies after its unit's earlier ones."""
        place = self.counts.get(tag.series, 0)
        self.counts[tag.series] = place + 1
        self.places.append(place)
        self.tags.append(tag)

    def __len__(self) -> int:
        with self.lock:
            return len(self.tags)

    def __getitem__(self, index: int) -> np.ndarray:
        with self.lock:
            tag, place = self.tags[index], self.places[index]
        return self.series(tag)[place].astype(np.float32, copy=False)

    def tags_since(self, start: int) -> list[FrameTag]:
        """The tags of the frames from the ``start``-th on, oldest first."""
        with self.lock:
            return self.tags[start:]

    def reopen(self) -> None:
        for raw in self.storage.lines(self.name):
            tag = FrameTag(
                int(raw["unit"]), str(raw["routine"]), float(raw["left_um"]), float(raw["top_um"])
            )
            self.note(tag)
        for tag in {tag.series: tag for tag in self.tags}.values():
            self.series(tag)
