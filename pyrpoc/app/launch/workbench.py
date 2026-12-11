"""The full workbench: every collection, the main window and its autosaved session."""

from __future__ import annotations

import importlib
from pathlib import Path

from PyQt6.QtWidgets import QApplication

from pyrpoc.app.application import Application
from pyrpoc.app.session.autosave import Autosave
from pyrpoc.app.session.file import SessionFile, default_session_path
from pyrpoc.app.theme.manager import ThemeController
from pyrpoc.app.window import MainWindow

from .connecting import connect_saved_devices
from .qt import fit_to_available_screen


def add_simulations() -> None:
    """Register the simulated devices and programs."""
    # Imported here, not at the top: importing them registers them, and they must
    # not be listed without --simulated.
    importlib.import_module("pyrpoc.plugins.devices.simulated")
    importlib.import_module("pyrpoc.plugins.programs.simulated")


def build(
    theme_controller: ThemeController, session_path: Path
) -> tuple[Application, MainWindow, Autosave]:
    """Build the application, its window and its autosave."""
    app = Application()
    window = MainWindow(app, theme_controller)
    autosave = Autosave(app, window, SessionFile(session_path), parent=app)
    window.bind_session(autosave.save_now)
    # Connected after the save, so the session is captured before closing.
    window.closing.connect(app.inventory.close_sessions)
    return app, window, autosave


def run_workbench(qt_app: QApplication, theme_controller: ThemeController) -> int:
    """Show the workbench as the last session left it, and run until it closes."""
    app, window, autosave = build(theme_controller, default_session_path())

    fit_to_available_screen(window, 1400, 850)
    window.show()
    autosave.restore()
    connect_saved_devices(window, app.inventory)
    fit_to_available_screen(window)
    # A session tends to use a few programs, so they are chosen afresh from last time's.
    window.acquisition.choose_programs()
    return qt_app.exec()
