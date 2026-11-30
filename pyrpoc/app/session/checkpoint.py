"""A set of acquisition settings to go back to: taken at launch, retaken on request, kept in
memory until the app closes."""

from __future__ import annotations

from datetime import datetime

from pyrpoc.app.window import DockKey
from pyrpoc.plugins.program_io.inputs import MASKS

from .autosave import Autosave
from .restore import apply_settings, capture_working

# Masks are drawn work, not settings: a revert leaves them as they are.
KEPT_INPUTS = frozenset({MASKS.key})


class Checkpoint:
    """The devices and their settings, the program inputs except the masks, the save target and
    the selected program, as they were when taken. Data, masks, panels and layout are not part
    of it."""

    def __init__(self, autosave: Autosave):
        self.autosave = autosave
        self.take()

    def take(self) -> None:
        window = self.autosave.window
        self.settings = capture_working(self.autosave.app)
        self.program = window.fixed_panels[DockKey.ACQUISITION].export_persistence_state()
        self.taken_at = datetime.now()

    def revert(self) -> None:
        """Put the acquisition settings back as they were when the checkpoint was taken."""
        app, window = self.autosave.app, self.autosave.window

        def put_back() -> None:
            apply_settings(self.settings, app, window, KEPT_INPUTS)
            window.fixed_panels[DockKey.ACQUISITION].import_persistence_state(self.program)

        self.autosave.change_quietly(put_back)
