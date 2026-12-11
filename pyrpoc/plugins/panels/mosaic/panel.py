"""The Mosaic panel: a mosaic laid on the dish, each tile where the stage put it and then the
stitched overview, with every channel overlaid in its own colour. Regions marked on it are kept
here to come back to: right-click one to send the stage there, or to delete it."""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any

from PyQt6.QtCore import QPoint, Qt, QTimer
from PyQt6.QtGui import QAction
from PyQt6.QtWidgets import QLabel, QMenu, QSizePolicy, QSplitter, QToolButton, QVBoxLayout

from pyrpoc.core.library import Library
from pyrpoc.core.program_input import ProgramInputs
from pyrpoc.plugins.program_io.outputs import MosaicOutput
from pyrpoc.utils.widgets.data_panel import DataPanel, data_panel_registry
from pyrpoc.utils.widgets.icons import asset_icon
from pyrpoc.utils.widgets.stage_link import StageLink

from .canvas import MosaicCanvas
from .channels import ChannelStrip
from .regions import Regions

# How long a note, such as where the stage was sent, stays in place of the status line, in s.
NOTICE_S = 6.0
# A run reports every tile, so changes within this many ms are drawn once.
REDRAW_MS = 250
# Images coloured with old levels are recoloured this many at a time, this many ms apart, so
# the window never stalls however many tiles a mosaic holds.
RECOLOUR_BATCH = 5
RECOLOUR_GAP_MS = 20


def action(menu: QMenu, text: str, enabled: bool, does: Callable[[], None]) -> None:
    item = QAction(text, menu)
    item.setEnabled(enabled)
    item.triggered.connect(lambda _checked=False: does())
    menu.addAction(item)


@data_panel_registry.register("mosaic")
class MosaicPanel(DataPanel[MosaicOutput]):
    display_name = "Mosaic"
    group = "Images"
    order = 22
    renders = MosaicOutput

    def __init__(self, library: Library, inputs: ProgramInputs, stage: StageLink):
        super().__init__(library, inputs, stage)
        self.regions = Regions()
        self.notice: tuple[str, float] | None = None
        self.build_buttons()
        root = QVBoxLayout(self.body)
        root.setContentsMargins(0, 0, 0, 0)
        self.status = QLabel("", self.body)
        # One line, and never widening the panel: a wrapping label gives the layout a height for
        # each width, which the dock's scroll area sizes to the canvas's preferred height, not
        # to the room it has.
        self.status.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        root.addWidget(self.status)
        splitter = QSplitter(Qt.Orientation.Horizontal, self.body)
        splitter.setChildrenCollapsible(False)
        self.canvas = MosaicCanvas(splitter, self.regions)
        self.channels = ChannelStrip(splitter)
        splitter.addWidget(self.canvas)
        splitter.addWidget(self.channels)
        splitter.setStretchFactor(0, 1)
        splitter.setSizes([800, 300])
        root.addWidget(splitter, 1)
        self.connect_canvas()
        # The note in place of the status line expires on its own.
        self.clock = QTimer(self)
        self.clock.setInterval(1000)
        self.clock.timeout.connect(self.show_status)
        self.clock.start()
        self.redraw_timer = QTimer(self)
        self.redraw_timer.setSingleShot(True)
        self.redraw_timer.setInterval(REDRAW_MS)
        self.redraw_timer.timeout.connect(self.redraw)
        self.recolour_timer = QTimer(self)
        self.recolour_timer.setInterval(RECOLOUR_GAP_MS)
        self.recolour_timer.timeout.connect(self.recolour_some)
        self.connect_source()

    def build_buttons(self) -> None:
        self.draw_button = self.tool_button(
            "draw",
            "Mark a region: drag on the mosaic round what to come back to. The region kept is the "
            "dotted square one field across. Esc stops",
        )
        self.draw_button.setCheckable(True)
        self.fit_button = self.tool_button("fit", "Show the whole mosaic and every region")

    def tool_button(self, icon: str, tip: str) -> QToolButton:
        """A small icon button beside the source picker."""
        button = QToolButton(self)
        button.setAutoRaise(True)
        button.setIcon(asset_icon(icon))
        button.setToolTip(tip)
        self.source.row.addWidget(button)
        return button

    def connect_canvas(self) -> None:
        canvas = self.canvas
        self.draw_button.toggled.connect(canvas.set_drawing)
        self.fit_button.clicked.connect(canvas.fit_all)
        canvas.drawing_changed.connect(self.draw_button.setChecked)
        canvas.chose.connect(canvas.select)
        canvas.drawn.connect(self.add_region)
        canvas.refused.connect(self.note)
        canvas.menu_asked.connect(self.show_menu)
        self.channels.changed.connect(self.recolour)

    def refresh(self) -> None:
        if not self.redraw_timer.isActive():
            self.redraw_timer.start()

    def redraw(self) -> None:
        super().refresh()

    def draw(self, program_output: MosaicOutput) -> None:
        if not len(program_output):
            self.show_status()
            return
        if program_output.is_stitched:
            planes, _placement = program_output.overview()
        else:
            planes = program_output[len(program_output) - 1]
        # Levels are judged on the overview once there is one, else on the newest tile.
        self.channels.set_planes(list(planes), list(program_output.channels))
        self.canvas.show_mosaic(program_output, self.channels.colour, self.channels.levels())
        self.recolour()
        self.show_status()

    def recolour(self) -> None:
        """Start recolouring what was coloured with other levels, a few images at a time."""
        if self.channels.planes and not self.recolour_timer.isActive():
            self.recolour_timer.start()

    def recolour_some(self) -> None:
        levels = self.channels.levels()
        if not self.canvas.recolour_stale(self.channels.colour, levels, RECOLOUR_BATCH):
            self.recolour_timer.stop()

    def clear(self) -> None:
        self.channels.clear_planes()
        self.canvas.clear_mosaic()
        self.show_status()

    def show_status(self) -> None:
        if self.notice is not None and time.monotonic() - self.notice[1] < NOTICE_S:
            self.status.setText(self.notice[0])
            return
        self.status.setText(self.progress())

    def progress(self) -> str:
        mosaic = self.shown_output
        if mosaic is None or not mosaic.tiles:
            return ""
        taken = f"{len(mosaic)}/{len(mosaic.tiles)} tiles"
        if mosaic.is_stitched:
            return f"{taken}, blended · {mosaic.field_um:.0f} µm fields"
        if mosaic.recording.finished:
            return f"{taken}, cut short: each where the stage put it"
        return f"{taken}, each where the stage put it, blended once the last is taken"

    def note(self, text: str) -> None:
        self.notice = (text, time.monotonic())
        self.show_status()

    def add_region(self, x_um: float, y_um: float) -> None:
        if self.canvas.field_um is None:
            return
        region = self.regions.add(x_um, y_um, self.canvas.field_um)
        self.canvas.select(region.number)

    def delete_region(self, number: int) -> None:
        self.regions.remove(number)
        self.canvas.select(None)

    def move_stage_to(self, number: int) -> None:
        region = self.regions.get(number)
        refusal = self.stage.move_to(region.x_um, region.y_um)
        if refusal is None:
            self.note(f"Stage moving to region {number} ({region.x_um:.1f}, {region.y_um:.1f} µm)")
        else:
            self.note(f"Stage not moved: {refusal}")

    def show_menu(self, number: int | None, at: QPoint) -> None:
        menu = QMenu(self)
        if number is None:
            action(menu, "Mark a region", self.canvas.field_um is not None, self.start_marking)
            action(menu, "Show whole mosaic", True, self.canvas.fit_all)
        else:
            self.region_menu(menu, number)
        menu.exec(at)

    def region_menu(self, menu: QMenu, number: int) -> None:
        region = self.regions.get(number)
        # A title line, since not every style draws a menu's section titles.
        action(
            menu, f"Region {number} ({region.x_um:.1f}, {region.y_um:.1f} µm)", False, lambda: None
        )
        menu.addSeparator()
        blocked = self.stage.blocked()
        move = "Move stage here" if blocked is None else f"Move stage here ({blocked})"
        action(menu, move, blocked is None, lambda: self.move_stage_to(number))
        action(menu, "Delete region", True, lambda: self.delete_region(number))

    def start_marking(self) -> None:
        self.draw_button.setChecked(True)

    def export_persistence_state(self) -> dict[str, Any]:
        return {"regions": self.regions.export_state(), "channels": self.channels.export_state()}

    def import_persistence_state(self, state: dict[str, Any]) -> None:
        """Take saved settings from session JSON; a malformed entry keeps its default."""
        self.regions.import_state(state.get("regions"))
        self.canvas.show_regions()
        self.channels.import_state(state.get("channels"))
        self.refresh()
