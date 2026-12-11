"""One instrument on its own: its panel in a window of its own, configured as the workbench
last saved it, and connected while the window is open."""

from __future__ import annotations

import logging

from PyQt6.QtCore import QObject
from PyQt6.QtGui import QCloseEvent
from PyQt6.QtWidgets import QApplication, QMainWindow

from pyrpoc.app.device_docks import InventoryLink
from pyrpoc.app.session.file import BAD_STATE, SessionFile, default_session_path
from pyrpoc.app.session.restore import import_device
from pyrpoc.core.device import Device
from pyrpoc.engine.device_inventory.inventory import DeviceInventory
from pyrpoc.utils.widgets.device_panel import device_panel_registry

from .connecting import connect_saved_devices
from .qt import fit_to_available_screen

log = logging.getLogger(__name__)


class InstrumentWindow(QMainWindow):
    """A window holding one device's panel, which closes the device's session with it."""

    def __init__(self, inventory: DeviceInventory, device: Device):
        super().__init__()
        self.inventory = inventory
        panel = device_panel_registry.get(device.registry_key)(
            device, InventoryLink(inventory, device)
        )
        self.setWindowTitle(f"pyrpoc - {panel.title}")
        self.setCentralWidget(panel)
        inventory.changed.connect(panel.sync)

    def closeEvent(self, event: QCloseEvent | None) -> None:
        self.inventory.close_sessions()
        super().closeEvent(event)


def add_saved_device(inventory: DeviceInventory, key: str) -> Device:
    """Add a device of this type, configured as the workbench's session last saved the first
    one of it, or with defaults when it saved none."""
    devices = SessionFile(default_session_path()).load().working.devices
    saved = [row for row in devices if row.key == key]
    if not saved:
        log.info("the saved session has no %s; using its default settings", key)
        return inventory.add(key, instance_id=None)
    if len(saved) > 1:
        log.info("the saved session has %d of %s; using the first", len(saved), key)
    row = saved[0]
    device = inventory.add(key, instance_id=row.instance_id or None)
    # Session JSON is a file boundary: a malformed configuration leaves the defaults.
    try:
        import_device(inventory, device, row.state)
    except BAD_STATE:
        log.warning("could not read the saved settings of %s; using defaults", key, exc_info=True)
    return device


def run_instrument(qt_app: QApplication, key: str) -> int:
    """Show one instrument's panel, connected, and run until its window closes."""
    # Edits made here are not saved back: the workbench's session stays the one record.
    inventory = DeviceInventory(QObject(qt_app))
    window = InstrumentWindow(inventory, add_saved_device(inventory, key))
    fit_to_available_screen(window)
    window.show()
    connect_saved_devices(window, inventory)
    fit_to_available_screen(window)
    return qt_app.exec()
