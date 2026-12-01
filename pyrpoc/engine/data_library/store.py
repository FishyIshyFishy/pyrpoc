"""``LibraryStore``: the recordings currently open, acquired now or loaded from disk. Not
persisted."""

from __future__ import annotations

import threading
from collections.abc import Callable

from pyrpoc.core.recording import Recording

# Everything held in memory together, in bytes: what the unsaved recordings keep, since a
# saved one keeps its data in its files. Small enough to leave a lab PC's RAM for the rest of
# the session.
LIBRARY_LIMIT_BYTES = 1 << 30


class LibraryStore:
    def __init__(self, limit_bytes: int) -> None:
        self.limit_bytes = limit_bytes
        # Close the oldest finished unsaved recordings whenever memory is over the limit.
        self.auto_purge = False
        self._recordings: list[Recording] = []
        self._subscribers: list[Callable[[], None]] = []
        self._lock = threading.RLock()

    def add(self, recording: Recording) -> None:
        with self._lock:
            self._recordings.append(recording)
        self.notify()

    def close(self, recording: Recording) -> None:
        with self._lock:
            self._recordings.remove(recording)
        self.notify()

    def recordings(self) -> list[Recording]:
        """Every open recording, oldest first."""
        with self._lock:
            return list(self._recordings)

    def subscribe(self, callback: Callable[[], None]) -> None:
        with self._lock:
            self._subscribers.append(callback)

    def unsubscribe(self, callback: Callable[[], None]) -> None:
        with self._lock:
            self._subscribers.remove(callback)

    def notify(self) -> None:
        with self._lock:
            listeners = list(self._subscribers)
        for callback in listeners:
            callback()

    @property
    def nbytes(self) -> int:
        """Memory held: what the unsaved recordings keep, together."""
        return sum(each.nbytes for each in self.recordings() if each.location is None)

    @property
    def over_limit(self) -> bool:
        return self.nbytes > self.limit_bytes

    @property
    def full(self) -> bool:
        """Over the limit with nothing to free room, so a run that is not saved is refused."""
        return self.over_limit and not self.auto_purge

    def purgeable(self) -> list[Recording]:
        """What auto-purge may close, oldest first: finished recordings that are not saved.
        Closing a saved one would free nothing, and one still running is never closed."""
        return [each for each in self.recordings() if each.finished and each.location is None]

    def __len__(self) -> int:
        with self._lock:
            return len(self._recordings)
