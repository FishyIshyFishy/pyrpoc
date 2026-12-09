from __future__ import annotations

import argparse
import importlib
import logging
import os
import sys
import traceback
from pathlib import Path
from types import TracebackType

from PyQt6.QtGui import QGuiApplication
from PyQt6.QtWidgets import QApplication, QMessageBox, QWidget

from pyrpoc.app.application import Application
from pyrpoc.app.session.autosave import Autosave
from pyrpoc.app.session.file import SessionFile, default_session_path
from pyrpoc.app.theme.manager import ThemeController
from pyrpoc.app.window import MainWindow
from pyrpoc.engine.device_inventory.inventory import DeviceInventory

log = logging.getLogger("pyrpoc")


def report_uncaught(
    kind: type[BaseException], error: BaseException, tb: TracebackType | None
) -> None:
    """Log an unexpected error and show it in a dialog."""
    # PyQt aborts the process on an exception escaping a slot unless this hook is set, so code
    # elsewhere lets errors raise instead of guarding each slot.
    text = "".join(traceback.format_exception(kind, error, tb))
    log.error("uncaught exception\n%s", text)
    if QApplication.instance() is not None:
        QMessageBox.critical(None, "Unexpected Error", f"{error}\n\n{text}")


def configure_qt_fontdir() -> None:
    if os.name != "nt" or os.environ.get("QT_QPA_FONTDIR"):
        return
    windir = Path(os.environ.get("WINDIR", r"C:\Windows"))
    for candidate in (windir / "Fonts", Path(r"C:\Windows\Fonts")):
        if candidate.is_dir():
            os.environ["QT_QPA_FONTDIR"] = str(candidate)
            return


def fit_to_available_screen(
    window: QWidget, width: int | None = None, height: int | None = None
) -> None:
    """Size and place a window inside a visible screen area."""
    # On multi-monitor high-DPI setups Qt reports a secondary screen's origin in native pixels but
    # its size in logical ones, leaving a hole default placement can land in. Call before show()
    # to pick the spot, and again after to re-clamp once the frame margins are known.
    screen = window.screen() or QGuiApplication.primaryScreen()
    avail = screen.availableGeometry() if screen is not None else None
    if avail is None or avail.isEmpty():
        if width is not None and height is not None:
            window.resize(width, height)
        return

    frame_margin = window.frameGeometry().size() - window.size()
    window.resize(
        min(width or window.width(), avail.width() - frame_margin.width()),
        min(height or window.height(), avail.height() - frame_margin.height()),
    )
    frame = window.frameGeometry()
    frame.moveCenter(avail.center())
    frame.moveLeft(max(avail.left(), min(frame.left(), avail.right() - frame.width() + 1)))
    frame.moveTop(max(avail.top(), min(frame.top(), avail.bottom() - frame.height() + 1)))
    window.move(frame.topLeft())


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


def connect_saved_devices(window: QWidget, inventory: DeviceInventory) -> None:
    """Connect the devices that keep a session, saying which could not."""
    failed = inventory.open_sessions()
    # They stay in the inventory, so connecting later is one click in the Devices panel.
    if not failed:
        return
    lines = "\n".join(f"{inventory.name(device)}: {inventory.fault(device)}" for device in failed)
    QMessageBox.warning(
        window, "Instruments Not Connected", f"These instruments could not connect:\n\n{lines}"
    )


def parse_args() -> tuple[argparse.Namespace, list[str]]:
    """pyrpoc's own flags, and the rest of the command line, which is Qt's."""
    parser = argparse.ArgumentParser(prog="pyrpoc")
    parser.add_argument(
        "--simulated",
        action="store_true",
        help="add a simulated dish, its instruments and programs, for working without real ones",
    )
    return parser.parse_known_args()


def add_simulations() -> None:
    """Register the simulated devices and programs."""
    # Imported here, not at the top: importing them registers them, and they must
    # not be listed without --simulated.
    importlib.import_module("pyrpoc.plugins.devices.simulated")
    importlib.import_module("pyrpoc.plugins.programs.simulated")


def main() -> int:
    logging.basicConfig(level=logging.INFO)
    sys.excepthook = report_uncaught
    configure_qt_fontdir()
    args, qt_args = parse_args()
    if args.simulated:
        add_simulations()
    qt_app = QApplication([sys.argv[0], *qt_args])
    # The native Windows 11 style pads every combo and menu row heavily; Fusion
    # is compact and looks the same on every platform under the theme stylesheet.
    qt_app.setStyle("Fusion")
    theme_controller = ThemeController(qt_app)
    theme_controller.apply_saved_or_default()

    app, window, autosave = build(theme_controller, default_session_path())

    fit_to_available_screen(window, 1400, 850)
    window.show()
    autosave.restore()
    connect_saved_devices(window, app.inventory)
    fit_to_available_screen(window)
    # A session tends to use a few programs, so they are chosen afresh from last time's.
    window.acquisition.choose_programs()
    return qt_app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
