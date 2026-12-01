"""``UnitFramesOutput``: the frames a loop took of its units, each centred on where its unit was
tracked to."""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from pyrpoc.core.program_output import program_output_registry
from pyrpoc.core.recording import Recording
from pyrpoc.utils.file_formats.tiff import Page, append_planes, index_pages

from .building_blocks.tiff_pages import SavedPages
from .image import ImageOutput

# The ``paths`` keys of the frames' tags and channels, beside one key per unit and routine.
TAGS_KEY = "tags"
CHANNELS_KEY = "channels"


@dataclass(frozen=True)
class FrameTag:
    """Whose frame it is, by the number the loop gave the unit, in which routine, and the dish
    position of its top-left pixel."""

    unit: int
    routine: str
    left_um: float
    top_um: float


def stack_key(unit: int, routine: str) -> str:
    return f"{unit}:{routine}"


class UnitStacks(SavedPages):
    """Arrays added onto ``<folder>/<routine>/unit<number>.tiff``, a page per channel, the
    file chosen by the tag in ``tags`` of the array being added. Each tag is appended to
    ``<root>_<name>_tags.jsonl`` with which of its file's arrays it is, and every file written
    is recorded in ``paths``."""

    def __init__(
        self,
        root: Path,
        name: str,
        channels: tuple[str, ...],
        tags: list[FrameTag],
        paths: dict[str, Path],
    ):
        super().__init__([])
        self.root, self.name, self.channels = root, name, channels
        self.tags, self.paths = tags, paths
        self.stacks: dict[tuple[int, str], Path] = {}
        # The index the next array of each stack takes in its file.
        self.next_frame: dict[tuple[int, str], int] = {}

    def append(self, array: np.ndarray) -> None:
        tag = self.tags[len(self.pages)]
        if not self.stacks:
            self.write_channels()
        key = (tag.unit, tag.routine)
        if key not in self.stacks:
            self.open_stack(key)
        index = self.next_frame[key]
        self.next_frame[key] = index + 1
        self.pages.append(append_planes(self.stacks[key], array))
        tags = self.root.with_name(f"{self.root.name}_{self.name}_tags.jsonl")
        with tags.open("a", encoding="utf-8") as log:
            log.write(json.dumps({**asdict(tag), "frame": index}) + "\n")
        self.paths[TAGS_KEY] = tags

    def open_stack(self, key: tuple[int, str]) -> None:
        unit, routine = key
        path = self.root.parent / routine / f"unit{unit}.tiff"
        path.parent.mkdir(exist_ok=True)
        # A file already there is added to, so its arrays so far come first.
        pages = len(index_pages(path)) if path.exists() else 0
        self.next_frame[key] = pages // len(self.channels)
        self.stacks[key] = path
        self.paths[stack_key(*key)] = path

    def write_channels(self) -> None:
        path = self.root.with_name(f"{self.root.name}_{self.name}_channels.json")
        path.write_text(json.dumps(list(self.channels)), encoding="utf-8")
        self.paths[CHANNELS_KEY] = path


@program_output_registry.register("unit_frames")
class UnitFramesOutput(ImageOutput):
    """An ``ImageOutput`` of every frame in the order taken, frame ``i`` tagged ``tags[i]``.
    Each unit's frames in each routine go onto one file, ``<folder>/<routine>/unit<number>.tiff``,
    a page per channel of each frame, so a unit opens elsewhere held still. A file already
    there is added to, never replaced: each tag, appended to ``<root>_<name>_tags.jsonl``, says
    which of its file's frames is this output's. The channels are named in
    ``<root>_<name>_channels.json``."""

    def __init__(self, *, name: str, recording: Recording, root: Path | None):
        super().__init__(name=name, recording=recording, root=root)
        self.tags: list[FrameTag] = []

    def add_frame(self, array: np.ndarray, channels: Sequence[str], tag: FrameTag) -> None:
        with self.lock:
            self.tags.append(tag)
            self.add(array, channels)

    def store_in(self, root: Path) -> UnitStacks:
        return UnitStacks(root, self.name, self.channels, self.tags, self.paths)

    def of_unit(self, unit: int, routine: str) -> list[np.ndarray]:
        """The frames of one unit and routine, oldest first."""
        with self.lock:
            tags = list(self.tags[: len(self.store)])
        wanted = (unit, routine)
        return [self[index] for index, tag in enumerate(tags) if (tag.unit, tag.routine) == wanted]

    def since(self, start: int) -> list[tuple[np.ndarray, FrameTag]]:
        """The frames from the ``start``-th on, each with its tag, oldest first."""
        with self.lock:
            tags = self.tags[start : len(self.store)]
        return [(self[start + offset], tag) for offset, tag in enumerate(tags)]

    @classmethod
    def load(cls, *, name: str, recording: Recording, files: dict[str, Path]) -> UnitFramesOutput:
        output = cls(name=name, recording=recording, root=None)
        if TAGS_KEY not in files:
            return output
        lines = files[TAGS_KEY].read_text(encoding="utf-8").splitlines()
        raw = [json.loads(line) for line in lines if line]
        channels = tuple(str(label) for label in json.loads(files[CHANNELS_KEY].read_text("utf-8")))
        tags = [FrameTag(r["unit"], r["routine"], r["left_um"], r["top_um"]) for r in raw]
        stacks = {
            key: index_pages(files[stack_key(*key)])
            for key in {(tag.unit, tag.routine) for tag in tags}
        }
        count = len(channels)
        pages: list[tuple[Page, ...]] = [
            tuple(stacks[(tag.unit, tag.routine)][r["frame"] * count : (r["frame"] + 1) * count])
            for tag, r in zip(tags, raw, strict=True)
        ]
        output.channels = channels
        output.store = SavedPages(pages)
        output.tags = tags
        return output
