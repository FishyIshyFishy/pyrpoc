"""A view box that draws a freehand outline while lasso drawing is on: press, drag round the
region, release."""

from __future__ import annotations

from PyQt6.QtCore import QPointF, Qt, pyqtSignal
from PyQt6.QtGui import QColor, QPainterPath, QPen
from PyQt6.QtWidgets import QGraphicsPathItem
from pyqtgraph.graphicsItems.ViewBox import ViewBox
from pyqtgraph.GraphicsScene.mouseEvents import MouseDragEvent

# An outline needs three corners to enclose anything.
MIN_POINTS = 3


class LassoViewBox(ViewBox):
    """Pans and zooms as usual, except that a left drag draws an outline while ``drawing``."""

    # The finished outline, as (x, y) image coordinates.
    drawn = pyqtSignal(list)

    def __init__(self) -> None:
        super().__init__()
        self.drawing = False
        self.points: list[tuple[float, float]] = []
        self.path = QGraphicsPathItem()
        line = QPen(QColor(255, 255, 255), 1.5, Qt.PenStyle.DashLine)
        line.setCosmetic(True)
        self.path.setPen(line)
        self.path.setZValue(20)
        self.addItem(self.path, ignoreBounds=True)

    def mouseDragEvent(self, ev: MouseDragEvent, axis: int | None = None) -> None:
        if not self.drawing or ev.button() != Qt.MouseButton.LeftButton:
            super().mouseDragEvent(ev, axis)
            return
        ev.accept()
        if ev.isStart():
            self.points = []
        point = self.mapSceneToView(ev.scenePos())
        self.points.append((point.x(), point.y()))
        self.trace()
        if ev.isFinish():
            outline, self.points = self.points, []
            self.path.setPath(QPainterPath())
            if len(outline) >= MIN_POINTS:
                self.drawn.emit(outline)

    def trace(self) -> None:
        path = QPainterPath(QPointF(*self.points[0]))
        for x, y in self.points[1:]:
            path.lineTo(x, y)
        path.closeSubpath()
        self.path.setPath(path)
