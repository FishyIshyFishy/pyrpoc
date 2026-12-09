"""``EmptyBackdrop``: a faint picture from ``utils/assets/`` with one line of text over it,
filling the space where a view has nothing yet."""

from __future__ import annotations

from PyQt6.QtCore import QByteArray, QRectF, Qt
from PyQt6.QtGui import QPainter, QPaintEvent, QPalette
from PyQt6.QtSvg import QSvgRenderer
from PyQt6.QtWidgets import QSizePolicy, QWidget

from .icons import ASSETS

# Faint enough to read as background rather than as something to click.
PICTURE_OPACITY = 0.35
# The picture's share of the shorter side, leaving room for the text below it.
PICTURE_SCALE = 0.6
MAX_PICTURE = 240.0


class EmptyBackdrop(QWidget):
    """Draws ``<asset>.svg`` in the theme's accent, faded, with ``text`` beneath it."""

    def __init__(self, text: str, asset: str, parent: QWidget):
        super().__init__(parent)
        self.text = text
        self.svg = (ASSETS / f"{asset}.svg").read_bytes()
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setMinimumHeight(120)

    def paintEvent(self, a0: QPaintEvent | None) -> None:
        del a0
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        palette = self.palette()
        line = self.fontMetrics().height()
        side = min(MAX_PICTURE, PICTURE_SCALE * min(self.width(), self.height() - 2 * line))
        # The picture and the text below it, centred together.
        top = (self.height() - side - 2 * line) / 2
        picture = QRectF((self.width() - side) / 2, top, side, side)
        # Recoloured on every paint so a theme change shows at once.
        accent = palette.color(QPalette.ColorRole.Highlight).name().encode()
        painter.setOpacity(PICTURE_OPACITY)
        QSvgRenderer(QByteArray(self.svg.replace(b"currentColor", accent))).render(painter, picture)
        painter.setOpacity(1.0)
        painter.setPen(palette.color(QPalette.ColorRole.Mid))
        text_box = QRectF(0, picture.bottom() + line / 2, self.width(), line)
        painter.drawText(text_box, Qt.AlignmentFlag.AlignCenter, self.text)
        painter.end()
