"""A setup to go back to: taken at launch, retaken on request, kept in memory until the app
closes."""

from __future__ import annotations

from datetime import datetime

from .autosave import Autosave
from .restore import capture


class Checkpoint:
    """The devices, settings, program inputs, panels and layout as they were when taken."""

    def __init__(self, autosave: Autosave):
        self.autosave = autosave
        self.state = capture(autosave.app, autosave.window)
        self.taken_at = datetime.now()

    def take(self) -> None:
        self.state = capture(self.autosave.app, self.autosave.window)
        self.taken_at = datetime.now()

    def revert(self) -> None:
        """Put the application back as it was when the checkpoint was taken."""
        self.autosave.apply_state(self.state)
