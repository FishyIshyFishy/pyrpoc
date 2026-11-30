"""``CameraStackOutput``: camera frames saved as they arrive, in the camera's own bit depth, and
read back from disk rather than held in memory."""

from __future__ import annotations

import csv
import json
from collections.abc import Sequence
from dataclasses import astuple, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import tifffile

from pyrpoc.core.program_output import program_output_registry
from pyrpoc.core.recording import Recording

from .building_blocks.pacing import ReadPacer
from .image import ImageOutput

# Under the 4 GB a classic TIFF, and so ImageJ, can open.
MAX_PART_BYTES = 3_800_000_000
TIMINGS_KEY = "frames"
DETAILS_KEY = "camera"
PART_PREFIX = "part"
# The longest panels go without hearing of new frames while they are still drawing an old one.
PATIENCE_S = 2.0


@dataclass(frozen=True)
class FrameTiming:
    """When a saved frame's first and last raw frames came in, in seconds from the run's first
    frame, and how many raw frames it is the mean of."""

    t_first_s: float
    t_last_s: float
    averaged: int


@dataclass(frozen=True)
class StackLayout:
    """What every frame of a stack is: its one channel's label, its size and pixel type, the
    pixel size at the sample in µm (None when unknown), and the interval between frames in
    seconds (0 for as fast as the camera goes)."""

    channel: str
    height: int
    width: int
    dtype: str
    pixel_um: float | None
    interval_s: float

    @property
    def frame_bytes(self) -> int:
        return self.height * self.width * np.dtype(self.dtype).itemsize


@program_output_registry.register("camera_stack")
class CameraStackOutput(ImageOutput):
    """An ``ImageOutput`` of one channel whose frames go straight to ImageJ stacks
    ``<root>_<name>.tif``, or ``_part001.tif`` on when a run passes 3.8 GB, and are read back
    from there, so a run's length is bounded by the disk rather than RAM. Each frame's timing
    goes to ``<root>_<name>_frames.csv`` and the camera's account of the run to
    ``<root>_<name>_camera.json``. A run filling one must save."""

    def __init__(self, *, name: str, recording: Recording, root: Path | None):
        super().__init__(name=name, recording=recording, root=root)
        self.layout: StackLayout | None = None
        # Where each frame's pixels start, so a frame is read without parsing its file.
        self.spots: list[tuple[Path, int]] = []
        self.timings: list[FrameTiming] = []
        self.details: dict[str, Any] = {}
        self.writer: tifffile.TiffWriter | None = None
        self.parts: list[Path] = []
        self.in_part = 0
        self.split = False
        # A copy of the newest frame as it came, so a live view never waits on the disk.
        self.newest: np.ndarray | None = None
        self.pacer = ReadPacer(PATIENCE_S)

    def begin(self, layout: StackLayout, frames: int) -> None:
        """Set what the ``frames`` frames to come will be, refusing a run that does not save."""
        if self.root is None:
            raise ValueError(
                f"{self.name} streams frames to disk: turn saving on in the Acquisition panel"
            )
        with self.lock:
            self.layout = layout
            self.channels = (layout.channel,)
            self.split = frames * layout.frame_bytes > MAX_PART_BYTES
            self.write_details(self.root)

    def note(self, key: str, value: Any) -> None:
        """Add ``value`` to the camera's account of the run under ``key``. It is written when
        the stack closes, and into each stack file begun after it."""
        with self.lock:
            self.details[key] = value

    def add(self, array: np.ndarray, channels: Sequence[str]) -> None:
        del array, channels
        raise TypeError(f"{self.name} takes frames with their timing: use add_frame")

    def add_frame(self, frame: np.ndarray, timing: FrameTiming) -> None:
        """Write one ``(H, W)`` frame to disk, then tell subscribers."""
        layout, root = self.require_layout(), self.root
        if root is None or frame.shape != (layout.height, layout.width):
            raise ValueError(f"{self.name} expects frames of {layout.height}x{layout.width}")
        with self.lock:
            spot = self.write_frame(root, layout, frame)
            self.spots.append(spot)
            self.timings.append(timing)
            self.newest = frame.copy()
            tell = self.pacer.should_tell()
        if tell:
            self.changed()

    def write_frame(self, root: Path, layout: StackLayout, frame: np.ndarray) -> tuple[Path, int]:
        writer = self.writer
        if writer is None or self.in_part * layout.frame_bytes >= MAX_PART_BYTES:
            writer = self.open_part(root, layout)
        first = {} if self.in_part else self.first_page_tags(layout)
        written = writer.write(
            frame.astype(layout.dtype, copy=False), contiguous=True, returnoffset=True, **first
        )
        # Narrows for the type checker: tifffile gives the offset whenever it is asked for.
        if written is None:
            raise RuntimeError(f"{self.name} was not told where its frame was written")
        # Flushed so a reader sees the frame at once.
        writer.filehandle.flush()
        self.in_part += 1
        return self.parts[-1], written[0]

    def open_part(self, root: Path, layout: StackLayout) -> tifffile.TiffWriter:
        self.close_part(layout)
        number = len(self.parts) + 1
        suffix = f"_{PART_PREFIX}{number:03d}" if self.split else ""
        path = root.with_name(f"{root.name}_{self.name}{suffix}.tif")
        self.parts.append(path)
        self.paths[f"{PART_PREFIX}{number}"] = path
        self.writer = tifffile.TiffWriter(path, imagej=True)
        self.in_part = 0
        return self.writer

    def first_page_tags(self, layout: StackLayout) -> dict[str, Any]:
        """ImageJ's Info and pixel size, written once at the start of each file."""
        tags: dict[str, Any] = {"metadata": {"Info": json.dumps(self.details, default=str)}}
        if layout.pixel_um:
            tags["resolution"] = (1 / layout.pixel_um, 1 / layout.pixel_um)
        return tags

    def close_part(self, layout: StackLayout) -> None:
        """Finish the open file, naming its frames as time points for ImageJ."""
        if self.writer is None:
            return
        self.writer.close()
        self.writer = None
        labels: dict[str, Any] = {"axes": "TYX"}
        if layout.interval_s > 0:
            labels["finterval"] = layout.interval_s
        if layout.pixel_um:
            labels["unit"] = "um"
        shape = (self.in_part, layout.height, layout.width)
        tifffile.tiffcomment(self.parts[-1], tifffile.imagej_description(shape, **labels))

    def close(self) -> None:
        with self.lock:
            if self.layout is None or self.root is None:
                return
            self.close_part(self.layout)
            self.write_timings(self.root)
            self.write_details(self.root)
        # So panels show the last frame, which pacing may have left untold.
        self.changed()

    def write_timings(self, root: Path) -> None:
        path = root.with_name(f"{root.name}_{self.name}_frames.csv")
        with path.open("w", newline="", encoding="utf-8") as file:
            rows = csv.writer(file)
            rows.writerow(["frame", "t_first_s", "t_last_s", "raw_frames_averaged"])
            for index, timing in enumerate(self.timings):
                rows.writerow([index, *astuple(timing)])
        self.paths[TIMINGS_KEY] = path

    def write_details(self, root: Path) -> None:
        path = root.with_name(f"{root.name}_{self.name}_camera.json")
        layout = self.require_layout()
        payload = {"layout": layout.__dict__, **self.details}
        path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
        self.paths[DETAILS_KEY] = path

    def save_to(self, root: Path) -> None:
        # Its frames exist only on disk, so a stack never saved holds nothing to write.
        with self.lock:
            self.root = root

    def require_layout(self) -> StackLayout:
        if self.layout is None:
            raise RuntimeError(f"{self.name} was not begun")
        return self.layout

    def __getitem__(self, index: int) -> np.ndarray:
        with self.lock:
            self.pacer.note_read()
            position = range(len(self.spots))[index]
            newest = self.newest if position == len(self.spots) - 1 else None
            spot, layout = self.spots[position], self.require_layout()
        if newest is not None:
            return as_image(newest)
        # Read outside the lock, so the run is never held up writing the next frame.
        path, offset = spot
        count = layout.height * layout.width
        pixels = np.fromfile(path, layout.dtype, count=count, offset=offset)
        return as_image(pixels.reshape(layout.height, layout.width))

    def __len__(self) -> int:
        with self.lock:
            return len(self.spots)

    @property
    def nbytes(self) -> int:
        with self.lock:
            return 0 if self.newest is None else self.newest.nbytes

    @classmethod
    def load(cls, *, name: str, recording: Recording, files: dict[str, Path]) -> CameraStackOutput:
        output = cls(name=name, recording=recording, root=None)
        if DETAILS_KEY not in files:
            return output
        raw = json.loads(files[DETAILS_KEY].read_text(encoding="utf-8"))
        output.layout = StackLayout(**raw["layout"])
        output.details = {key: value for key, value in raw.items() if key != "layout"}
        output.channels = (output.layout.channel,)
        parts = sorted(
            (key for key in files if key.startswith(PART_PREFIX)),
            key=lambda key: int(key.removeprefix(PART_PREFIX)),
        )
        for key in parts:
            output.spots += frame_spots(files[key], output.layout)
        if TIMINGS_KEY in files:
            output.timings = read_timings(files[TIMINGS_KEY])
        return output


def as_image(frame: np.ndarray) -> np.ndarray:
    """A ``(H, W)`` frame as the read-only ``(1, H, W)`` float32 image panels read."""
    image = frame.astype(np.float32)[None]
    image.setflags(write=False)
    return image


def frame_spots(path: Path, layout: StackLayout) -> list[tuple[Path, int]]:
    """Where each frame of a stack file starts."""
    with tifffile.TiffFile(path) as tif:
        series = tif.series[0]
        start, frames = (
            series.dataoffset,
            int(np.prod(series.shape)) // (layout.height * layout.width),
        )
    if start is None:
        raise ValueError(f"{path.name} is not one contiguous stack")
    return [(path, start + index * layout.frame_bytes) for index in range(frames)]


def read_timings(path: Path) -> list[FrameTiming]:
    with path.open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    return [
        FrameTiming(
            float(row["t_first_s"]), float(row["t_last_s"]), int(row["raw_frames_averaged"])
        )
        for row in rows
    ]
