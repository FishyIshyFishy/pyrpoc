"""``ProgramOutput``: one named part of a recording, of one type that owns what it means, and
``program_output_registry``, every type by name."""

from __future__ import annotations

import threading
from collections.abc import Callable
from typing import TypeVar

from .recording import Recording
from .registry import Registry
from .storage import Storage

OutputT = TypeVar("OutputT", bound="ProgramOutput")


class ProgramOutput:
    """One named part of a recording. Each type is a subclass that says what it holds, how
    programs add to it and how panels read it, and keeps all of it in its recording's storage."""

    # Set by ``program_output_registry``; a recording on disk names its outputs' types by it.
    type_key: str = "program_output"

    def __init__(self, *, name: str, recording: Recording):
        self.name = name
        self.recording = recording
        # Content is added on a run's thread and read on the GUI thread.
        self.lock = threading.RLock()
        self._subscribers: list[Callable[[ProgramOutput], None]] = []

    @property
    def storage(self) -> Storage:
        """Where it keeps what it holds, under its name."""
        return self.recording.storage

    @property
    def nbytes(self) -> int:
        """The size of the arrays it holds, in bytes."""
        return self.storage.nbytes(self.name)

    def restore(self) -> None:
        """Take back what an output of this name kept in its recording's storage."""

    def subscribe(self, callback: Callable[[ProgramOutput], None]) -> None:
        with self.lock:
            if callback not in self._subscribers:
                self._subscribers.append(callback)

    def unsubscribe(self, callback: Callable[[ProgramOutput], None]) -> None:
        with self.lock:
            if callback in self._subscribers:
                self._subscribers.remove(callback)

    def changed(self) -> None:
        """Tell every subscriber its content changed."""
        # Called on the thread that changed it, so subscribers must not touch Qt.
        with self.lock:
            listeners = list(self._subscribers)
        for callback in listeners:
            callback(self)

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"<{type(self).__name__} {self.name}>"


# Every type of program output, by ``type_key``, so a recording on disk finds its classes again.
program_output_registry: Registry[ProgramOutput] = Registry(
    "ProgramOutputRegistry", ProgramOutput, stamp="type_key"
)
