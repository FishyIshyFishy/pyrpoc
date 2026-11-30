"""The Z-axis Profile panel: mean intensity per frame of each region and of the control, one
line per region and channel, like ImageJ's Plot Z-axis Profile."""

from __future__ import annotations

import itertools
from enum import Enum
from pathlib import Path

import numpy as np
import pyqtgraph as pg
from PyQt6.QtCore import Qt
from PyQt6.QtGui import QColor
from PyQt6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPushButton,
    QSlider,
    QSplitter,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from pyrpoc.core.library import Library
from pyrpoc.core.program_input import ProgramInputs
from pyrpoc.plugins.program_io.inputs import MASKS, Mask
from pyrpoc.plugins.program_io.outputs import ImageOutput
from pyrpoc.utils.widgets.colors import color_for_index
from pyrpoc.utils.widgets.data_panel import DataPanel, data_panel_registry
from pyrpoc.utils.widgets.stage_link import StageLink

from .analysis import CONTROL, Profile, Region, polygon_area
from .export import write_csv
from .lasso import LassoViewBox

CONTROL_COLOUR = (180, 180, 180)
# Regions are told apart by colour, channels by line style.
LINE_STYLES = (
    Qt.PenStyle.SolidLine,
    Qt.PenStyle.DashLine,
    Qt.PenStyle.DotLine,
    Qt.PenStyle.DashDotLine,
)
OVERLAY_ALPHA = 90


class Mode(Enum):
    MASKS = "Masks"
    LASSO = "Lasso"


@data_panel_registry.register("z_profile")
class ZProfilePanel(DataPanel[ImageOutput]):
    """Intensity over frames inside the Mask Editor's masks, or this window's own lasso regions,
    against the control."""

    display_name = "Z-axis Profile"
    group = "Analysis"
    order = 50
    renders = ImageOutput

    def __init__(self, library: Library, inputs: ProgramInputs, stage: StageLink):
        super().__init__(library, inputs, stage)
        pg.setConfigOptions(imageAxisOrder="row-major")
        self.mode = Mode.MASKS
        # Drawn in this window only, and gone when it closes.
        self.lassoed: list[Region] = []
        self.regions: list[Region] = []
        self.profile = Profile()
        self.followed: ImageOutput | None = None
        self.shape: tuple[int, int] = (0, 0)
        self.channels: tuple[str, ...] = ()
        self.curves: dict[tuple[int, int], pg.PlotDataItem] = {}
        self.channel_boxes: list[QCheckBox] = []
        self.unticked: set[str] = set()
        self.build_toolbar()
        splitter = QSplitter(Qt.Orientation.Horizontal, self.body)
        splitter.addWidget(self.build_image_column())
        splitter.addWidget(self.build_plot_column())
        layout = QVBoxLayout(self.body)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(splitter)
        inputs.subscribe(self.on_input_changed)
        self.set_mode(0)
        self.connect_source()

    def build_toolbar(self) -> None:
        """Beside the source picker: the region mode, lasso drawing and saving."""
        self.mode_box = QComboBox(self)
        self.mode_box.addItems([mode.value for mode in Mode])
        self.mode_box.setToolTip(
            "Masks: the Mask Editor's masks. Lasso: regions drawn in this window."
        )
        self.mode_box.currentIndexChanged.connect(self.set_mode)
        self.draw_button = QToolButton(self)
        self.draw_button.setText("Draw")
        self.draw_button.setCheckable(True)
        self.draw_button.setToolTip("Drag round a region on the image to add it")
        self.draw_button.toggled.connect(self.on_draw_toggled)
        save_button = QPushButton("Save...", self)
        save_button.setToolTip("Save the profile as CSV, and the plot beside it as PNG")
        save_button.clicked.connect(self.save)
        for widget in (self.mode_box, self.draw_button, save_button):
            self.source.row.addWidget(widget)

    def build_image_column(self) -> QWidget:
        column = QWidget(self.body)
        layout = QVBoxLayout(column)
        layout.setContentsMargins(0, 0, 0, 0)
        self.view = LassoViewBox()
        self.view.setAspectLocked(True)
        self.view.invertY(True)
        self.view.drawn.connect(self.add_lasso)
        self.image_plot = pg.PlotWidget(column, viewBox=self.view)
        self.image_plot.setMenuEnabled(False)
        self.image_item = pg.ImageItem()
        self.overlay_item = pg.ImageItem()
        self.overlay_item.setZValue(10)
        self.view.addItem(self.image_item)
        self.view.addItem(self.overlay_item)
        self.channel_pick = QComboBox(column)
        self.channel_pick.setToolTip("The channel shown on the image")
        self.channel_pick.currentIndexChanged.connect(lambda _index: self.show_frame())
        self.frame_slider = QSlider(Qt.Orientation.Horizontal, column)
        self.frame_slider.valueChanged.connect(lambda _value: self.show_frame())
        self.frame_label = QLabel("", column)
        self.note = QLabel("", column)
        self.note.setWordWrap(True)
        row = QHBoxLayout()
        row.addWidget(self.channel_pick)
        row.addWidget(self.frame_slider, 1)
        row.addWidget(self.frame_label)
        layout.addWidget(self.image_plot, 1)
        layout.addLayout(row)
        layout.addWidget(self.note)
        return column

    def build_plot_column(self) -> QWidget:
        column = QWidget(self.body)
        layout = QVBoxLayout(column)
        layout.setContentsMargins(0, 0, 0, 0)
        self.profile_plot = pg.PlotWidget(column)
        self.profile_plot.setMenuEnabled(False)
        self.profile_plot.showGrid(x=True, y=True, alpha=0.15)
        self.profile_plot.setLabel("bottom", "Frame")
        self.profile_plot.setLabel("left", "Mean intensity")
        self.legend = self.profile_plot.addLegend(offset=(-10, 10))
        self.channels_row = QHBoxLayout()
        self.region_list = QListWidget(column)
        self.region_list.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.region_list.setMaximumHeight(120)
        self.region_list.itemChanged.connect(self.on_region_ticked)
        self.remove_button = QPushButton("Remove Selected Regions", column)
        self.remove_button.clicked.connect(self.remove_selected)
        layout.addWidget(self.profile_plot, 1)
        layout.addLayout(self.channels_row)
        layout.addWidget(self.region_list)
        layout.addWidget(self.remove_button)
        return column

    def draw(self, program_output: ImageOutput) -> None:
        """Take in the frames added since the last draw; a new recording or image size starts
        the profile over."""
        if not len(program_output):
            return
        first = program_output[0]
        shape = (int(first.shape[1]), int(first.shape[2]))
        if program_output is not self.followed or shape != self.shape:
            self.follow(program_output, shape)
        self.profile.catch_up(program_output)
        self.update_frames(len(program_output))
        self.plot_profile()

    def follow(self, program_output: ImageOutput, shape: tuple[int, int]) -> None:
        # Lasso regions carry over to another recording of the same size, to compare runs;
        # on another grid they would sit in the wrong place.
        if shape != self.shape:
            self.lassoed = []
        self.followed = program_output
        self.shape = shape
        # A slider at its end follows the newest frame, so a new recording opens on its newest.
        self.frame_slider.blockSignals(True)
        self.frame_slider.setRange(0, 0)
        self.frame_slider.blockSignals(False)
        self.fill_channels(program_output.channels)
        self.rebuild()

    def clear(self) -> None:
        self.followed = None
        self.regions = []
        self.profile.restart([], self.shape)
        self.image_item.clear()
        self.overlay_item.clear()
        self.frame_label.clear()
        self.fill_channels(())
        self.region_list.clear()
        self.make_curves()

    def rebuild(self) -> None:
        """Start the profile over on the current regions."""
        if self.followed is None:
            return
        self.regions = self.mask_regions() if self.mode is Mode.MASKS else list(self.lassoed)
        self.profile.restart(self.regions, self.shape)
        self.profile.catch_up(self.followed)
        self.fill_region_list()
        self.make_curves()
        self.paint_overlay()
        self.plot_profile()
        self.show_note()

    def mask_regions(self) -> list[Region]:
        masks: tuple[Mask, ...] = self.inputs.get(MASKS.key)
        return [Region(mask.label, mask.on_grid(*self.shape)) for mask in masks]

    def on_input_changed(self, key: str) -> None:
        """Follow the masks as they are drawn in a Mask Editor."""
        if key == MASKS.key and self.mode is Mode.MASKS:
            self.rebuild()

    def area_labels(self) -> list[str]:
        return [region.label for region in self.regions] + [CONTROL]

    def area_colour(self, index: int) -> tuple[int, int, int]:
        return CONTROL_COLOUR if index == len(self.regions) else color_for_index(index)

    def fill_channels(self, channels: tuple[str, ...]) -> None:
        """One image choice and one plot tick box per channel, all ticked."""
        self.channels = channels
        self.channel_pick.blockSignals(True)
        self.channel_pick.clear()
        self.channel_pick.addItems(list(channels))
        self.channel_pick.blockSignals(False)
        for box in self.channel_boxes:
            self.channels_row.removeWidget(box)
            box.deleteLater()
        self.channel_boxes = []
        for channel in channels:
            box = QCheckBox(channel, self.body)
            box.setChecked(True)
            box.toggled.connect(lambda _checked: self.show_visibility())
            self.channels_row.addWidget(box)
            self.channel_boxes.append(box)

    def fill_region_list(self) -> None:
        self.region_list.blockSignals(True)
        self.region_list.clear()
        for index, label in enumerate(self.area_labels()):
            item = QListWidgetItem(label, self.region_list)
            item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            ticked = label not in self.unticked
            item.setCheckState(Qt.CheckState.Checked if ticked else Qt.CheckState.Unchecked)
            item.setForeground(QColor(*self.area_colour(index)))
        self.region_list.blockSignals(False)

    def on_region_ticked(self, item: QListWidgetItem) -> None:
        if item.checkState() == Qt.CheckState.Checked:
            self.unticked.discard(item.text())
        else:
            self.unticked.add(item.text())
        self.show_visibility()

    def make_curves(self) -> None:
        """One curve per area and channel: the area's colour, the channel's line style."""
        for curve in self.curves.values():
            self.profile_plot.removeItem(curve)
        self.curves = {}
        if self.followed is None:
            self.legend.clear()
            return
        for area in range(len(self.regions) + 1):
            for channel in range(len(self.channels)):
                style = LINE_STYLES[channel % len(LINE_STYLES)]
                pen = pg.mkPen(self.area_colour(area), width=2, style=style)
                self.curves[(area, channel)] = self.profile_plot.plot(pen=pen)
        self.show_visibility()

    def show_visibility(self) -> None:
        """Show the curves whose area and channel are both ticked; the legend lists only those."""
        # Refilled rather than diffed: a stale legend row would label the wrong trace.
        self.legend.clear()
        labels = self.area_labels()
        for (area, channel), curve in self.curves.items():
            area_item = self.region_list.item(area)
            visible = (
                area_item is not None
                and area_item.checkState() == Qt.CheckState.Checked
                and self.channel_boxes[channel].isChecked()
            )
            curve.setVisible(visible)
            if visible:
                self.legend.addItem(curve, f"{labels[area]} - {self.channels[channel]}")

    def plot_profile(self) -> None:
        if not self.profile.rows:
            return
        table = self.profile.table()
        frames = np.arange(1, len(table) + 1)
        for (area, channel), curve in self.curves.items():
            curve.setData(frames, table[:, area, channel], connect="finite")

    def update_frames(self, count: int) -> None:
        """Keep the frame slider on the newest frame while it is there, as a live run adds."""
        following = self.frame_slider.value() == self.frame_slider.maximum()
        self.frame_slider.blockSignals(True)
        self.frame_slider.setRange(0, count - 1)
        if following:
            self.frame_slider.setValue(count - 1)
        self.frame_slider.blockSignals(False)
        self.show_frame()

    def show_frame(self) -> None:
        channel = self.channel_pick.currentIndex()
        if self.followed is None or channel < 0:
            return
        index = self.frame_slider.value()
        self.image_item.setImage(self.followed[index][channel], autoLevels=True)
        self.frame_label.setText(f"Frame {index + 1} of {len(self.followed)}")

    def paint_overlay(self) -> None:
        """Tint each region in its line colour."""
        height, width = self.shape
        tint = np.zeros((height, width, 4), dtype=np.uint8)
        for index, region in enumerate(self.regions):
            tint[region.area] = (*self.area_colour(index), OVERLAY_ALPHA)
        self.overlay_item.setImage(tint, levels=(0, 255))

    def show_note(self) -> None:
        masks: tuple[Mask, ...] = self.inputs.get(MASKS.key)
        if self.mode is Mode.LASSO:
            text = "Turn on Draw, then drag round a region. The control is everything outside."
        elif not masks:
            text = "No masks yet: draw them in a Mask Editor, or switch to Lasso."
        else:
            scaled = [mask.label for mask in masks if mask.array.shape != self.shape]
            text = f"Scaled to fit this image: {', '.join(scaled)}." if scaled else ""
        self.note.setText(text)

    def set_mode(self, index: int) -> None:
        self.mode = list(Mode)[index]
        lasso = self.mode is Mode.LASSO
        self.draw_button.setEnabled(lasso)
        self.remove_button.setEnabled(lasso)
        if not lasso:
            self.draw_button.setChecked(False)
        self.rebuild()

    def on_draw_toggled(self, checked: bool) -> None:
        self.view.drawing = checked

    def add_lasso(self, points: list[tuple[float, float]]) -> None:
        if self.followed is None:
            return
        area = polygon_area(points, self.shape)
        if not area.any():
            return
        self.lassoed.append(Region(self.free_lasso_label(), area))
        self.rebuild()

    def free_lasso_label(self) -> str:
        taken = {region.label for region in self.lassoed}
        return next(f"Region {n}" for n in itertools.count(1) if f"Region {n}" not in taken)

    def remove_selected(self) -> None:
        chosen = {item.text() for item in self.region_list.selectedItems()}
        self.lassoed = [region for region in self.lassoed if region.label not in chosen]
        self.rebuild()

    def save(self) -> None:
        """Write the profile, every area and channel, as CSV; and the plot as shown, as PNG."""
        if self.followed is None or not self.profile.rows:
            QMessageBox.information(self, "Nothing to Save", "Pick a recording with frames first.")
            return
        default = default_save_path(self.followed)
        chosen, _filter = QFileDialog.getSaveFileName(
            self, "Save Z-axis Profile", str(default), "CSV files (*.csv)"
        )
        if not chosen:
            return
        path = Path(chosen).with_suffix(".csv")
        # A file boundary: a full disk or a locked file is reported, not raised.
        try:
            write_csv(path, self.area_labels(), self.channels, self.profile.table())
        except OSError as error:
            QMessageBox.warning(self, "Profile Not Saved", f"Could not write {path}:\n{error}")
            return
        image = path.with_suffix(".png")
        if not self.profile_plot.grab().save(str(image)):
            QMessageBox.warning(self, "Plot Not Saved", f"Could not write {image}.")

    def detach(self) -> None:
        super().detach()
        self.inputs.unsubscribe(self.on_input_changed)


def default_save_path(program_output: ImageOutput) -> Path:
    """Beside the recording's files when it is saved, else in the home folder."""
    recording = program_output.recording
    folder = recording.location.parent if recording.location is not None else Path.home()
    stem = recording.name or "recording"
    return folder / f"{stem}_{program_output.name}_z_profile.csv"
