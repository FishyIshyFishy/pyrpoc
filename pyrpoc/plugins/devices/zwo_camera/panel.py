"""The ZWO camera's panel: its configuration, connect, what camera it is, watch and steer the
cooler, with a gradual warm-up before it goes off, and test how fast the camera and the save
folder go."""

from __future__ import annotations

import threading
from collections.abc import Callable
from pathlib import Path

from PyQt6.QtCore import QObject, QTimer, pyqtSignal
from PyQt6.QtWidgets import (
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from pyrpoc.utils.widgets.device_panel import DeviceLink, DevicePanel, device_panel_registry
from pyrpoc.utils.widgets.param_form import ConfigValues, ParamForm, config_form_section

from .device import ZwoCamera
from .sdk import ZwoError, trigger_summary
from .session import WARM_UP_MARGIN_C, WARM_UP_TARGET_C, Telemetry
from .speedtest import (
    SpeedResult,
    SpeedTestStopped,
    camera_advice,
    disk_advice,
    disk_speed,
)

POLL_MS = 1000
SPEED_COLUMNS = ("Test", "Region", "Bits", "fps", "MB/s", "Dropped")


@device_panel_registry.register("zwo_camera")
class ZwoCameraPanel(DevicePanel):
    def __init__(self, device: ZwoCamera, link: DeviceLink) -> None:
        super().__init__(device, link)
        self.device = device
        # What the controls last showed, so a sync only acts when the connection changed.
        self.connected = device.session_open

        self.poll = QTimer(self)
        self.poll.setInterval(POLL_MS)
        self.poll.timeout.connect(self.show_telemetry)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 8, 8, 8)
        form = ParamForm(
            [config_form_section(device.config_cls)], ConfigValues(device), self, cards=False
        )
        form.changed.connect(link.changed)
        layout.addWidget(form)
        layout.addLayout(self.build_connection_row())
        self.camera_label = QLabel(self)
        self.camera_label.setWordWrap(True)
        layout.addWidget(self.camera_label)
        self.cooling_section = self.build_cooling_section()
        layout.addWidget(self.cooling_section)
        self.speed_section = SpeedTestSection(device, self)
        layout.addWidget(self.speed_section)
        layout.addStretch(1)

        self.show_session_status()
        self.update_controls()

    def build_connection_row(self) -> QHBoxLayout:
        row = QHBoxLayout()
        self.connect_btn = QPushButton(self)
        self.connect_btn.clicked.connect(self.on_connect_clicked)
        row.addWidget(self.connect_btn)
        self.status_label = QLabel(self)
        self.status_label.setWordWrap(True)
        row.addWidget(self.status_label, 1)
        return row

    def build_cooling_section(self) -> QWidget:
        section = QWidget(self)
        layout = QVBoxLayout(section)
        layout.setContentsMargins(0, 0, 0, 0)
        self.telemetry_label = QLabel("-", section)
        self.telemetry_label.setWordWrap(True)
        layout.addWidget(self.telemetry_label)
        buttons = QHBoxLayout()
        for text, tip, slot in (
            ("Set Temperature", "Cool toward the target above", self.on_set_temperature),
            ("Cooler Off", "Switch the cooler off at once", self.on_cooler_off),
            ("Warm Up", "Raise the set point gradually, then switch off", self.on_warm_up),
        ):
            button = QPushButton(text, section)
            button.setToolTip(tip)
            button.clicked.connect(slot)
            buttons.addWidget(button)
        layout.addLayout(buttons)
        return section

    def attempt(self, action: Callable[[], None]) -> bool:
        """Run one camera call, showing a fault on the panel instead of raising it."""
        # The hardware is a boundary.
        try:
            action()
        except ZwoError as exc:
            self.status_label.setText(str(exc))
            return False
        return True

    def on_set_temperature(self) -> None:
        if self.attempt(self.device.apply_target_temperature):
            self.status_label.setText(f"Cooling to {self.device.config.target_temp_c} °C")

    def on_cooler_off(self) -> None:
        if self.attempt(self.device.cooler_off):
            self.status_label.setText("Cooler off")

    def on_warm_up(self) -> None:
        self.attempt(lambda: self.status_label.setText(self.device.warm_up()))

    def show_session_status(self) -> None:
        if self.device.session is None:
            self.status_label.setText(self.link.fault() or "Not connected")
            self.camera_label.setText("")
            return
        info = self.device.info
        self.status_label.setText("Connected")
        lines = [
            f"{info.name}{f' #{info.serial}' if info.serial else ''}: "
            f"{info.max_width}x{info.max_height} px of {info.pixel_um:g} µm, "
            f"{info.bit_depth}-bit ADC, {'colour' if info.color else 'mono'}",
            f"Binning {', '.join(f'{each}x{each}' for each in info.bins)}; {trigger_summary(info)}",
        ]
        if not (info.usb3_camera and info.usb3_host):
            lines.append("On a USB2 link: plug it into a USB3 port on the PC for full speed.")
        self.camera_label.setText("\n".join(lines))

    def update_controls(self) -> None:
        connected = self.device.session_open
        self.connect_btn.setText("Disconnect" if connected else "Connect")
        self.cooling_section.setEnabled(connected and self.device.info.cooled)
        self.speed_section.set_running(self.speed_section.runner is not None)
        if connected:
            self.poll.start()
            self.show_telemetry()
        else:
            self.poll.stop()
            self.telemetry_label.setText("-")

    def on_connect_clicked(self) -> None:
        """Connect, or disconnect after offering to warm a cold sensor first; ``sync`` then
        updates the controls, as it does when the inventory connects the camera."""
        if not self.device.session_open:
            # Shown here too, since a failed connect leaves nothing for sync to change.
            self.link.connect()
            self.show_session_status()
        elif self.ready_to_disconnect():
            self.attempt(self.device.close_session)
        self.link.changed()

    def ready_to_disconnect(self) -> bool:
        """Whether to disconnect now: yes unless the sensor is cold and the user would rather
        warm it up first, or cancels."""
        reading = self.device.telemetry()
        cold = reading.temperature_c is not None and (
            reading.temperature_c < WARM_UP_TARGET_C - WARM_UP_MARGIN_C
        )
        if not (reading.cooler_on and cold):
            return True
        answer = QMessageBox.question(
            self,
            "Warm Up First?",
            f"The sensor is at {reading.temperature_c:.1f} °C. Warm it up gradually before "
            "disconnecting? Disconnect again once the cooler is off.\n\n"
            "No switches the cooler off at once and disconnects.",
            QMessageBox.StandardButton.Yes
            | QMessageBox.StandardButton.No
            | QMessageBox.StandardButton.Cancel,
            QMessageBox.StandardButton.Yes,
        )
        if answer == QMessageBox.StandardButton.Yes:
            self.on_warm_up()
        return answer == QMessageBox.StandardButton.No

    def sync(self) -> None:
        if self.device.session_open == self.connected:
            return
        self.connected = self.device.session_open
        self.show_session_status()
        self.update_controls()

    def show_telemetry(self) -> None:
        if self.device.session is None:
            return
        self.telemetry_label.setText(describe_telemetry(self.device.telemetry()))


def describe_telemetry(reading: Telemetry) -> str:
    if reading.fault:
        return f"Camera fault: {reading.fault}"
    parts = []
    if reading.temperature_c is not None:
        parts.append(f"Sensor {reading.temperature_c:.1f} °C")
    if reading.warming_to_c is not None:
        parts.append(f"warming, set point {reading.warming_to_c:.1f} °C")
    elif reading.cooler_on:
        parts.append(f"cooling to {reading.target_c} °C at {reading.cooler_power_pct}% power")
    else:
        parts.append("cooler off")
    if reading.gain is not None:
        parts.append(f"gain {reading.gain}")
    if reading.fps:
        parts.append(f"{reading.fps:.1f} fps")
    if reading.buffer_used is not None:
        parts.append(f"buffer {reading.buffer_used:.0%} full")
    return ", ".join(parts)


class SpeedTestRunner(QObject):
    """One speed test on a thread of its own, reporting each result and its end on the GUI
    thread."""

    # Emitted on the test's thread and queued to the panel, which alone touches widgets.
    result = pyqtSignal(object)
    ended = pyqtSignal(str)

    def __init__(self) -> None:
        super().__init__()
        self.stopped = threading.Event()

    def start(self, work: Callable[[], object]) -> None:
        threading.Thread(target=self.run, args=(work,), name="zwo-speed-test", daemon=True).start()

    def run(self, work: Callable[[], object]) -> None:
        # The camera and the disk are boundaries: a failure ends the test with its reason.
        try:
            work()
        except SpeedTestStopped:
            self.ended.emit("Stopped.")
            return
        except (ZwoError, OSError) as exc:
            self.ended.emit(f"Test failed: {exc}")
            return
        self.ended.emit("")


class SpeedTestSection(QWidget):
    """Test the camera's frame rate in several readouts and the save folder's write speed, and
    say what they mean for a run with this RAM buffer."""

    def __init__(self, device: ZwoCamera, parent: QWidget) -> None:
        super().__init__(parent)
        self.device = device
        self.runner: SpeedTestRunner | None = None
        self.results: list[SpeedResult] = []
        self.disk_mb_per_s: float | None = None
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 8, 0, 0)
        layout.addWidget(QLabel("<b>Speed Test</b>", self))
        layout.addLayout(self.build_buttons())
        self.table = QTableWidget(0, len(SPEED_COLUMNS), self)
        self.table.setHorizontalHeaderLabels(SPEED_COLUMNS)
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        layout.addWidget(self.table)
        self.advice = QLabel(
            "Test Camera measures the fastest frame rate of each readout at the shortest "
            "exposure, in about 30 s. Test Save Folder measures how fast a folder writes.",
            self,
        )
        self.advice.setWordWrap(True)
        layout.addWidget(self.advice)

    def build_buttons(self) -> QHBoxLayout:
        row = QHBoxLayout()
        self.camera_btn = QPushButton("Test Camera", self)
        self.camera_btn.setToolTip("Stream each readout for a few seconds; no run may be using it")
        self.camera_btn.clicked.connect(self.on_test_camera)
        self.disk_btn = QPushButton("Test Save Folder...", self)
        self.disk_btn.setToolTip("Write 1.5 GB to a folder you pick, then delete it")
        self.disk_btn.clicked.connect(self.on_test_disk)
        self.stop_btn = QPushButton("Stop Test", self)
        self.stop_btn.clicked.connect(self.on_stop)
        for button in (self.camera_btn, self.disk_btn, self.stop_btn):
            row.addWidget(button)
        self.set_running(False)
        return row

    def on_test_camera(self) -> None:
        self.results = []
        self.table.setRowCount(0)
        runner = self.begin("Testing the camera...")
        runner.start(lambda: self.device.speed_test(runner.stopped, runner.result.emit))

    def on_test_disk(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "Folder to Test")
        if not folder:
            return
        runner = self.begin(f"Writing 1.5 GB to {folder}...")

        def work() -> None:
            self.disk_mb_per_s = disk_speed(Path(folder), runner.stopped)

        runner.start(work)

    def begin(self, text: str) -> SpeedTestRunner:
        runner = SpeedTestRunner()
        runner.result.connect(self.add_result)
        runner.ended.connect(self.on_ended)
        self.runner = runner
        self.set_running(True)
        self.advice.setText(text)
        return runner

    def on_stop(self) -> None:
        if self.runner is not None:
            self.runner.stopped.set()

    def set_running(self, running: bool) -> None:
        self.camera_btn.setEnabled(not running and self.device.session_open)
        self.disk_btn.setEnabled(not running)
        self.stop_btn.setEnabled(running)

    def add_result(self, result: SpeedResult) -> None:
        self.results.append(result)
        row = self.table.rowCount()
        self.table.insertRow(row)
        binning = f" bin{result.bins}" if result.bins > 1 else ""
        cells = (
            result.label,
            f"{result.width}x{result.height}{binning}",
            str(result.bits),
            f"{result.fps:.1f}",
            f"{result.mb_per_s:.0f}",
            str(result.dropped),
        )
        for column, text in enumerate(cells):
            self.table.setItem(row, column, QTableWidgetItem(text))
        self.table.resizeColumnsToContents()

    def on_ended(self, failure: str) -> None:
        self.runner = None
        self.set_running(False)
        lines = [failure] if failure else []
        lines += camera_advice(self.results)
        if self.disk_mb_per_s is not None:
            lines += disk_advice(self.disk_mb_per_s, self.results, self.device.config.buffer_gb)
        self.advice.setText("\n".join(lines) or "Done: the camera reached the USB3 limit.")
