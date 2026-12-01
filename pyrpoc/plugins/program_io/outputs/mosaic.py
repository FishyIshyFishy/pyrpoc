"""``MosaicOutput``: dish-oriented images taken across a stage grid and stitched into one
overview, with ``MosaicTile``, one stop of the grid, and ``Placement``, where an image lies on
the dish."""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TypeVar

import numpy as np

from pyrpoc.core.program_output import program_output_registry
from pyrpoc.core.recording import Recording
from pyrpoc.utils.file_formats.tiff import channel_paths

from .building_blocks.array_stack import ArrayStore, HeldArrays, stored
from .building_blocks.tiff_pages import ChannelPages, pages_of_channels
from .image import ImageOutput

# The ``paths`` keys of the grid and of each overview channel, beside one key per channel.
GRID_KEY = "grid"
OVERVIEW_PREFIX = "overview:"

M = TypeVar("M", bound="MosaicOutput")


@dataclass(frozen=True)
class MosaicTile:
    """One stop of a mosaic's stage grid: ``row`` grows along stage y and ``col`` along x, and
    (``x_um``, ``y_um``) is the stage position that centres the field on it."""

    row: int
    col: int
    x_um: float
    y_um: float


@dataclass(frozen=True)
class Placement:
    """Where an image lies on the dish: its top-left pixel's position and its pixel size,
    in µm."""

    left_um: float
    top_um: float
    um_per_px: float


@program_output_registry.register("mosaic")
class MosaicOutput(ImageOutput):
    """An ``ImageOutput`` of square, dish-oriented tiles ``um_per_px`` µm a pixel: ``tiles`` is
    the whole grid in order, and image ``i`` was taken at ``tiles[i]``. Once finished it holds
    the overview the tiles were stitched into. The grid is saved as
    ``<root>_<name>_grid.json`` before the first image, so a mosaic cut short still says where
    its images belong; the overview as ``<root>_<name>_overview_<channel>.tiff``."""

    def __init__(self, *, name: str, recording: Recording, root: Path | None):
        super().__init__(name=name, recording=recording, root=root)
        self.tiles: tuple[MosaicTile, ...] = ()
        self.um_per_px = 0.0
        # The side of one field in pixels, set by the first tile.
        self.field_pixels = 0
        # Holds the overview alone, once stitched; kept where the tiles are.
        self.overview_store: ArrayStore = HeldArrays()
        self.placement: Placement | None = None

    def plan(self, tiles: tuple[MosaicTile, ...], um_per_px: float) -> None:
        """Set the grid and the pixel size, before any image is added."""
        with self.lock:
            if len(self.store):
                raise ValueError(f"{self.name} already holds images; plan it first")
            self.tiles, self.um_per_px = tiles, um_per_px
            self.write_grid()
        self.changed()

    def add(self, array: np.ndarray, channels: Sequence[str]) -> None:
        with self.lock:
            if len(self) >= len(self.tiles):
                raise ValueError(f"{self.name} has {len(self.tiles)} tiles, all imaged")
            if not len(self):
                self.field_pixels = array.shape[-1]
        super().add(array, channels)

    def stitched(self, overview: np.ndarray, placement: Placement) -> None:
        """Take the ``(C, H, W)`` overview the tiles were stitched into, lying at
        ``placement``."""
        with self.lock:
            if self.root is not None:
                self.overview_store = self.overview_in(self.root)
            self.overview_store.append(stored(overview))
            # Its only array, so its files are finished at once.
            self.overview_store.close()
            self.placement = placement
            self.write_grid()
        self.changed()

    @property
    def is_stitched(self) -> bool:
        return self.placement is not None

    def overview(self) -> tuple[np.ndarray, Placement]:
        """The overview and where it lies, which a finished mosaic always holds."""
        with self.lock:
            if self.placement is None:
                raise ValueError(f"{self.name} was not finished, so it has no overview")
            store, placement = self.overview_store, self.placement
        return store[0].astype(np.float32, copy=False), placement

    def tile_corner(self, index: int) -> tuple[float, float]:
        """The dish position (left, top) of tile ``index``'s top-left pixel, where the stage
        put it."""
        tile = self.tiles[index]
        half = self.field_um / 2.0
        return tile.x_um - half, tile.y_um - half

    @property
    def field_um(self) -> float:
        """The side of one field, in µm."""
        return self.field_pixels * self.um_per_px

    @property
    def nbytes(self) -> int:
        with self.lock:
            return super().nbytes + self.overview_store.nbytes

    def save_to(self, root: Path) -> None:
        with self.lock:
            # The grid first, as a run writes it before any image.
            self.root = root
            self.write_grid()
            super().save_to(root)
            if self.placement is not None:
                saved = self.overview_in(root)
                saved.append(self.overview_store[0])
                saved.close()
                self.overview_store = saved

    def overview_in(self, root: Path) -> ChannelPages:
        stem = root.with_name(f"{root.name}_{self.name}_overview")
        pages = ChannelPages(channel_paths(stem, self.channels))
        self.paths |= {f"{OVERVIEW_PREFIX}{label}": path for label, path in pages.files.items()}
        return pages

    def write_grid(self) -> None:
        if self.root is None:
            return
        path = self.root.with_name(f"{self.root.name}_{self.name}_grid.json")
        grid = {
            "um_per_px": self.um_per_px,
            "tiles": [asdict(tile) for tile in self.tiles],
            "placement": None if self.placement is None else asdict(self.placement),
        }
        path.write_text(json.dumps(grid, indent=2), encoding="utf-8")
        self.paths[GRID_KEY] = path

    @classmethod
    def load(cls: type[M], *, name: str, recording: Recording, files: dict[str, Path]) -> M:
        output = cls(name=name, recording=recording, root=None)
        grid = json.loads(files[GRID_KEY].read_text(encoding="utf-8"))
        output.um_per_px = float(grid["um_per_px"])
        output.tiles = tuple(
            MosaicTile(int(t["row"]), int(t["col"]), float(t["x_um"]), float(t["y_um"]))
            for t in grid["tiles"]
        )
        overview = {
            key.removeprefix(OVERVIEW_PREFIX): path
            for key, path in files.items()
            if key.startswith(OVERVIEW_PREFIX)
        }
        if overview:
            output.overview_store = pages_of_channels(overview)
            output.placement = Placement(**grid["placement"])
        channels = {key: path for key, path in files.items() if cls.names_channel(key)}
        if channels:
            output.restore(channels)
            output.field_pixels = output[0].shape[-1]
        return output

    @classmethod
    def names_channel(cls, key: str) -> bool:
        """Whether ``key``, among a saved mosaic's files, names a channel of its tiles."""
        return key != GRID_KEY and not key.startswith(OVERVIEW_PREFIX)
