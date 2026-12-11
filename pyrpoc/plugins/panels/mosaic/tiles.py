"""The mosaic on the dish: each tile where the stage put it while the mosaic is taken, then the
stitched overview once it is done."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from PyQt6.QtCore import QRectF, Qt
from PyQt6.QtGui import QImage, QPixmap
from PyQt6.QtWidgets import QGraphicsItem, QGraphicsPixmapItem, QGraphicsScene

from pyrpoc.plugins.program_io.outputs import MosaicOutput

from .channels import ChannelLevels

# Colours a ``(C, H, W)`` image as ``(H, W, 3)`` in 0..1.
Colouring = Callable[[np.ndarray], np.ndarray]


def pixmap_of(rgb: np.ndarray) -> QPixmap:
    data = np.ascontiguousarray(np.clip(rgb * 255.0, 0, 255).astype(np.uint8))
    height, width, _ = data.shape
    image = QImage(data.tobytes(), width, height, 3 * width, QImage.Format.Format_RGB888)
    # The copy owns its pixels; the bytes it was made from go when this returns.
    return QPixmap.fromImage(image.copy())


@dataclass
class LaidImage:
    """One image on the dish, the planes it is coloured from, and the levels it was coloured
    with."""

    item: QGraphicsPixmapItem
    planes: np.ndarray
    levels: ChannelLevels


class TileLayer:
    def __init__(self, scene: QGraphicsScene):
        self.scene = scene
        self.laid: list[LaidImage] = []
        self.source: MosaicOutput | None = None
        self.stitched = False

    def show(self, mosaic: MosaicOutput, colour: Colouring, levels: ChannelLevels) -> None:
        """Lay what ``mosaic`` holds that is not laid yet, coloured with ``levels``: its
        overview once stitched, which takes the place of the tiles, or else each new tile."""
        if mosaic is not self.source or mosaic.is_stitched != self.stitched:
            self.clear()
            self.source, self.stitched = mosaic, mosaic.is_stitched
        if self.stitched:
            if not self.laid:
                planes, placement = mosaic.overview()
                corner = (placement.left_um, placement.top_um)
                self.lay(planes, corner, placement.um_per_px, colour, levels)
            return
        for index in range(len(self.laid), min(len(mosaic), len(mosaic.tiles))):
            corner = mosaic.tile_corner(index)
            self.lay(np.asarray(mosaic[index]), corner, mosaic.um_per_px, colour, levels)

    def lay(
        self,
        planes: np.ndarray,
        corner_um: tuple[float, float],
        um_per_px: float,
        colour: Colouring,
        levels: ChannelLevels,
    ) -> None:
        item = QGraphicsPixmapItem(pixmap_of(colour(planes)))
        item.setTransformationMode(Qt.TransformationMode.SmoothTransformation)
        # Scaled once per zoom, not on every redraw of the regions over it.
        item.setCacheMode(QGraphicsItem.CacheMode.DeviceCoordinateCache)
        item.setPos(*corner_um)
        item.setScale(um_per_px)
        self.scene.addItem(item)
        self.laid.append(LaidImage(item, planes, levels))

    def recolour_stale(self, colour: Colouring, levels: ChannelLevels, count: int) -> bool:
        """Recolour up to ``count`` images not coloured with ``levels``; whether any are
        left."""
        stale = [laid for laid in self.laid if laid.levels != levels]
        for laid in stale[:count]:
            laid.item.setPixmap(pixmap_of(colour(laid.planes)))
            laid.levels = levels
        return len(stale) > count

    def bounds(self) -> QRectF:
        """What is laid, in µm; empty with nothing laid."""
        rect = QRectF()
        for laid in self.laid:
            rect = rect.united(laid.item.sceneBoundingRect())
        return rect

    def clear(self) -> None:
        for laid in self.laid:
            self.scene.removeItem(laid.item)
        self.laid = []
        self.source, self.stitched = None, False
