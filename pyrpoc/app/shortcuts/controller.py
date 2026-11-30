"""``Shortcuts``: one action per command, keyed as the user assigned, in the Settings and Help
menus."""

from __future__ import annotations

import logging
from collections.abc import Callable
from pathlib import Path

from PyQt6.QtCore import QObject, QRect, Qt
from PyQt6.QtGui import QAction, QKeySequence
from PyQt6.QtWidgets import QDialog, QMessageBox, QToolTip

from pyrpoc.app.session.checkpoint import Checkpoint
from pyrpoc.app.session.reconnect import connect_saved_devices
from pyrpoc.app.window import DockKey, MainWindow

from .commands import COMMANDS
from .dialog import ShortcutsDialog
from .guide import ShortcutsGuide
from .keymap import load_keymap, save_keymap
from .windows import cycle_mask_editors, toggle_dock, toggle_z_profiles

log = logging.getLogger(__name__)


class Shortcuts(QObject):
    """The function-key actions, the dialog that assigns them and the guide that lists them."""

    def __init__(self, window: MainWindow, checkpoint: Checkpoint, path: Path):
        super().__init__(window)
        self.window = window
        self.checkpoint = checkpoint
        self.path = path
        self.keymap = load_keymap(path)
        self.guide = ShortcutsGuide(window)
        runs = self.command_runs()
        self.actions = {
            command.id: self.make_action(command.label, runs[command.id]) for command in COMMANDS
        }
        self.apply_keymap()
        self.fill_menus()
        self.label_revert()

    def command_runs(self) -> dict[str, Callable[[], None]]:
        """What each command does, by command id."""
        window = self.window
        docks = window.dock_by_key
        return {
            "open_guide": lambda: self.guide.show_for(self.keymap),
            "show_acquisition": lambda: toggle_dock(docks[DockKey.ACQUISITION]),
            "show_devices": lambda: toggle_dock(docks[DockKey.DEVICES]),
            "show_data_library": lambda: toggle_dock(docks[DockKey.DATA]),
            "mask_editor": lambda: cycle_mask_editors(window),
            "z_profiles": lambda: toggle_z_profiles(window),
            "save_checkpoint": self.save_checkpoint,
            "revert_checkpoint": self.revert_checkpoint,
        }

    def make_action(self, label: str, run: Callable[[], None]) -> QAction:
        action = QAction(label, self.window)
        # Application-wide, so a key works from a floating panel too.
        action.setShortcutContext(Qt.ShortcutContext.ApplicationShortcut)
        action.triggered.connect(lambda _checked=False: run())
        self.window.addAction(action)
        return action

    def fill_menus(self) -> None:
        menubar = self.window.menubar
        assign = QAction("Keyboard Shortcuts...", self.window)
        assign.triggered.connect(self.assign_keys)
        menubar.settings_menu.addAction(assign)
        menubar.settings_menu.addSeparator()
        menubar.settings_menu.addAction(self.actions["save_checkpoint"])
        menubar.settings_menu.addAction(self.actions["revert_checkpoint"])
        menubar.help_menu.addAction(self.actions["open_guide"])

    def apply_keymap(self) -> None:
        for command_id, action in self.actions.items():
            key = self.keymap[command_id]
            action.setShortcut(QKeySequence() if key is None else QKeySequence(key))

    def assign_keys(self) -> None:
        dialog = ShortcutsDialog(self.window, self.keymap)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        self.keymap = dialog.keymap()
        self.apply_keymap()
        # A file boundary: the new keys work for this session even when they cannot be saved.
        try:
            save_keymap(self.path, self.keymap)
        except OSError:
            log.warning("could not save the shortcuts to %s", self.path, exc_info=True)
            QMessageBox.warning(
                self.window,
                "Shortcuts Not Saved",
                f"The new keys work until pyrpoc closes, but could not be saved to {self.path}.",
            )
        if self.guide.isVisible():
            self.guide.show_for(self.keymap)

    def save_checkpoint(self) -> None:
        self.checkpoint.take()
        self.label_revert()
        window = self.window
        QToolTip.showText(
            window.mapToGlobal(window.rect().center()),
            f"Checkpoint saved at {self.taken_at()}",
            window,
            QRect(),
            2500,
        )

    def revert_checkpoint(self) -> None:
        app = self.window.app
        if app.runs.live_runs:
            QMessageBox.information(
                self.window, "Run in Progress", "Stop the run before reverting to the checkpoint."
            )
            return
        answer = QMessageBox.question(
            self.window,
            "Revert to Checkpoint",
            f"Put the acquisition settings back as they were at {self.taken_at()}?\n\n"
            "This puts back the devices and their settings, the program inputs, the save name "
            "and folder, and the selected program. Collected data, masks, open windows and the "
            "layout stay as they are.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
            QMessageBox.StandardButton.Cancel,
        )
        if answer != QMessageBox.StandardButton.Yes:
            return
        self.checkpoint.revert()
        # Reverting rebuilds the devices, which leaves them disconnected.
        connect_saved_devices(self.window, app.inventory)

    def label_revert(self) -> None:
        self.actions["revert_checkpoint"].setText(f"Revert to Checkpoint ({self.taken_at()})...")

    def taken_at(self) -> str:
        return self.checkpoint.taken_at.strftime("%H:%M:%S")
