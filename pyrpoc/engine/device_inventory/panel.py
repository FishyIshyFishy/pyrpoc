"""The Devices panel: what this workbench has, whether each is reachable, and the actions
on a device other than controlling it."""

from __future__ import annotations

from collections.abc import Callable

from PyQt6.QtCore import QPoint, Qt
from PyQt6.QtGui import QAction
from PyQt6.QtWidgets import (
    QHBoxLayout,
    QHeaderView,
    QMenu,
    QPushButton,
    QVBoxLayout,
)

from pyrpoc.core.device import Connection, Device, device_registry
from pyrpoc.core.panels import Panel
from pyrpoc.utils.widgets.device_panel import has_panel
from pyrpoc.utils.widgets.table import ListTable, horizontal_header, viewport_of
from pyrpoc.utils.widgets.type_ahead_combo import TypeAheadComboBox

from .configure import ConfigureDialog
from .inventory import DeviceInventory, DeviceStatus

NAME, STATUS, CONNECTION = range(3)
COLUMNS = ["Instrument", "Status", "Connection"]


def status_of(device: Device, status: DeviceStatus, in_use: bool) -> str:
    if in_use:
        return "In use"
    match device.connection:
        case Connection.SESSION if device.session_open:
            return "Connected"
        case Connection.SESSION:
            return "Error" if status.last_error else "Disconnected"
        case Connection.TESTABLE if status.last_test_ok is None:
            return "Not tested"
        case Connection.TESTABLE:
            return "OK" if status.last_test_ok else "Failed"
        case Connection.NONE if device.backed_by is not None:
            return f"via {device.backed_by.display_name}"
        case Connection.NONE:
            return "—"


class DevicesPanel(Panel):
    display_name = "Instruments"

    def __init__(self, inventory: DeviceInventory):
        super().__init__()
        self.inventory = inventory

        root = QVBoxLayout(self)
        root.setContentsMargins(8, 8, 8, 8)
        root.setSpacing(6)
        root.addLayout(self.build_add_row())

        self.table = ListTable(COLUMNS, self)
        header = horizontal_header(self.table)
        header.setSectionResizeMode(NAME, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(STATUS, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(CONNECTION, QHeaderView.ResizeMode.Stretch)
        self.table.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.table.customContextMenuRequested.connect(self.show_row_menu)
        root.addWidget(self.table, 1)

        for signal in (
            inventory.changed,
            inventory.edited,
            inventory.in_use_changed,
            inventory.panels_changed,
        ):
            signal.connect(self.refresh)
        self.refresh()

    def build_add_row(self) -> QHBoxLayout:
        row = QHBoxLayout()
        self.type_combo = TypeAheadComboBox(self)
        for key in device_registry.keys():
            name = device_registry.get(key).display_name
            self.type_combo.add_entry(name, key, name)
        add_btn = QPushButton("Add", self)
        add_btn.clicked.connect(self.add_chosen)
        row.addWidget(self.type_combo, 1)
        row.addWidget(add_btn)
        return row

    def add_chosen(self) -> None:
        device = self.inventory.add(self.type_combo.currentData())
        if has_panel(device):
            self.inventory.request_panel(device, True)

    def refresh(self) -> None:
        devices = self.inventory.devices
        self.table.setRowCount(len(devices))
        for row, device in enumerate(devices):
            self.table.set_cell(row, NAME, self.inventory.name(device))
            status = self.table.set_cell(
                row,
                STATUS,
                status_of(device, self.inventory.status[device], device in self.inventory.in_use),
            )
            status.setToolTip(self.inventory.fault(device) or "")
            self.table.set_cell(row, CONNECTION, device.connection_info())

    def show_row_menu(self, position: QPoint) -> None:
        row = self.table.rowAt(position.y())
        if row < 0:
            return
        self.table.selectRow(row)
        menu = self.build_row_menu(self.inventory.devices[row])
        menu.exec(viewport_of(self.table).mapToGlobal(position))

    def build_row_menu(self, device: Device) -> QMenu:
        """Only the actions that apply to this kind of device; the ones that
        would disturb a run are greyed while it holds the device."""
        inventory = self.inventory
        idle = device not in inventory.in_use
        menu = QMenu(self)
        if has_panel(device):
            showing = device in inventory.open_panels
            menu.addAction(
                "Close Panel" if showing else "Open Panel",
                lambda: inventory.request_panel(device, not showing),
            )
        else:
            menu.addAction("Configure…", lambda: self.configure(device))
        if device.connection is Connection.SESSION and device.session_open:
            add_action(menu, "Disconnect", lambda: inventory.disconnect_device(device), idle)
        elif device.connection is Connection.SESSION:
            menu.addAction("Connect", lambda: inventory.connect_device(device))
        elif device.connection is Connection.TESTABLE:
            add_action(menu, "Test Connection", lambda: inventory.test_device(device), idle)
        menu.addSeparator()
        add_action(menu, "Remove", lambda: inventory.remove(device), idle)
        return menu

    def configure(self, device: Device) -> None:
        ConfigureDialog(device, self.inventory, self).show()


def add_action(menu: QMenu, text: str, slot: Callable[[], None], enabled: bool) -> None:
    action = QAction(text, menu)
    action.setEnabled(enabled)
    action.triggered.connect(slot)
    menu.addAction(action)
