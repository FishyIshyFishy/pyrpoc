"""``MosaicOutput``: dish-oriented images taken across a stage grid and stitched into one
overview, with ``MosaicTile``, one stop of the grid, and ``Placement``, where an image lies on
the dish."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from pyrpoc.core.program_output import program_output_registry
from pyrpoc.core.recording import Recording
from pyrpoc.core.storage import Stack

from .building_blocks.array_stack import stored
from .image import ImageOutput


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
    the overview the tiles were stitched into, a picture of its own. The grid is kept before
    the first image, so a mosaic cut short still says where its images belong."""

    def __init__(self, *, name: str, recording: Recording):
        super().__init__(name=name, recording=recording)
        self.tiles: tuple[MosaicTile, ...] = ()
        self.um_per_px = 0.0
        # The side of one field, in pixels: one tile's width, 0 until the first is added.
        self.field_pixels = 0
        self.placement: Placement | None = None

    def plan(self, tiles: tuple[MosaicTile, ...], um_per_px: float) -> None:
        """Set the grid and the pixel size, before any image is added."""
        with self.lock:
            if self.begun:
                raise ValueError(f"{self.name} already holds images; plan it first")
            self.tiles, self.um_per_px = tiles, um_per_px
            self.keep_facts()
        self.changed()

    def put(self, array: np.ndarray, channels: Sequence[str]) -> None:
        if len(self) >= len(self.tiles):
            raise ValueError(f"{self.name} has {len(self.tiles)} tiles, all imaged")
        self.field_pixels = array.shape[-1]
        super().put(array, channels)

    def stitched(self, overview: np.ndarray, placement: Placement) -> None:
        """Take the ``(C, H, W)`` overview the tiles were stitched into, lying at
        ``placement``."""
        with self.lock:
            self.overview_stack().append(stored(overview))
            self.placement = placement
            self.keep_facts()
        self.changed()

    def overview_stack(self) -> Stack:
        """Where its overview is kept: a stack of pictures holding the one."""
        return self.storage.pictures(self.name, "overview", self.channels)

    @property
    def is_stitched(self) -> bool:
        return self.placement is not None

    def overview(self) -> tuple[np.ndarray, Placement]:
        """The overview and where it lies, which a finished mosaic always holds. It is read
        from where it is kept each time, so a caller showing it keeps what it is given."""
        placement = self.placement
        if placement is None:
            raise ValueError(f"{self.name} was not finished, so it has no overview")
        return self.overview_stack()[0].astype(np.float32, copy=False), placement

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

    def facts(self) -> dict[str, Any]:
        return {
            **super().facts(),
            "um_per_px": self.um_per_px,
            "field_pixels": self.field_pixels,
            "tiles": [asdict(tile) for tile in self.tiles],
            "placement": None if self.placement is None else asdict(self.placement),
        }

    def take(self, facts: dict[str, Any]) -> None:
        super().take(facts)
        self.um_per_px = float(facts["um_per_px"])
        self.field_pixels = int(facts["field_pixels"])
        self.tiles = tuple(
            MosaicTile(int(t["row"]), int(t["col"]), float(t["x_um"]), float(t["y_um"]))
            for t in facts["tiles"]
        )
        placement = facts["placement"]
        self.placement = None if placement is None else Placement(**placement)

    def reopen(self) -> None:
        super().reopen()
        if self.is_stitched:
            self.overview_stack()
