"""Connecting the devices a restored session holds."""

from __future__ import annotations

from PyQt6.QtWidgets import QMessageBox, QWidget

from pyrpoc.engine.device_inventory.inventory import DeviceInventory


def connect_saved_devices(window: QWidget, inventory: DeviceInventory) -> None:
    """Connect the devices that keep a session, saying which could not."""
    failed = inventory.open_sessions()
    # They stay in the inventory, so connecting later is one click in the Devices panel.
    if not failed:
        return
    lines = "\n".join(f"{inventory.name(device)}: {inventory.fault(device)}" for device in failed)
    QMessageBox.warning(
        window, "Devices Not Connected", f"These devices could not connect:\n\n{lines}"
    )
