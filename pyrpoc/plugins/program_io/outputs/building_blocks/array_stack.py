"""``ArrayStack``: a program output that is a growing stack of arrays with named axes, the
same channels throughout."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, ClassVar

import numpy as np

from pyrpoc.core.recording import Recording
from pyrpoc.core.storage import Stack

from .facts import FactsOutput


def stored(array: np.ndarray) -> np.ndarray:
    """``array`` as it is kept: whole numbers in their own type, anything else as float32."""
    if np.issubdtype(array.dtype, np.integer):
        return array
    return array.astype(np.float32, copy=False)


class ArrayStack(FactsOutput):
    """Arrays added one at a time, each with ``axes``, and read back by position as float32. A
    first axis of ``"channel"`` is labelled by ``channels``, fixed by the first array added."""

    axes: ClassVar[tuple[str, ...]] = ()

    def __init__(self, *, name: str, recording: Recording):
        super().__init__(name=name, recording=recording)
        self.channels: tuple[str, ...] = ()
        # Set by the first array added: its arrays are kept under its channels, so nothing is
        # asked of the storage before they are known.
        self.begun = False

    def stack(self) -> Stack:
        """Where its arrays are kept, once it has begun."""
        return self.storage.arrays(self.name, "")

    def add(self, array: np.ndarray, channels: Sequence[str]) -> None:
        """Add one array, then tell subscribers."""
        with self.lock:
            self.put(array, channels)
        self.changed()

    def put(self, array: np.ndarray, channels: Sequence[str]) -> None:
        """Keep one array, and with the first one its facts. Called with the lock held."""
        self.check(array)
        first = self.begin(self.labels_for(array, channels))
        self.stack().append(stored(array))
        if first:
            # After the array, so facts that were kept always have its arrays to go with them.
            self.keep_facts()

    def begin(self, labels: tuple[str, ...]) -> bool:
        """Take ``labels`` as its channels if it has none yet, and say whether it had none."""
        if self.begun:
            if labels != self.channels:
                raise ValueError(f"{self.name} has channels {self.channels}, not {labels}")
            return False
        self.channels, self.begun = labels, True
        return True

    def check(self, array: np.ndarray) -> None:
        """Refuse an array without the declared axes, or with an empty one."""
        if array.ndim != len(self.axes):
            raise ValueError(f"{self.name} expects axes {self.axes}, got shape {array.shape}")
        if any(size <= 0 for size in array.shape):
            raise ValueError(f"{self.name} received an empty axis: shape {array.shape}")

    def labels_for(self, array: np.ndarray, channels: Sequence[str]) -> tuple[str, ...]:
        if self.axes[0] != "channel":
            if channels:
                raise ValueError(f"{self.name} has no channel axis to label")
            return ()
        count = array.shape[0]
        if not channels:
            return tuple(f"channel_{index}" for index in range(count))
        if len(channels) != count:
            raise ValueError(f"{self.name} has {count} channels but {len(channels)} labels")
        return tuple(channels)

    def __len__(self) -> int:
        with self.lock:
            return len(self.stack()) if self.begun else 0

    def __getitem__(self, index: int) -> np.ndarray:
        if not self.begun:
            raise IndexError(f"{self.name} holds no arrays yet")
        # Not under the lock, so a slow read from a file never holds up the run adding more.
        return self.stack()[index].astype(np.float32, copy=False)

    def facts(self) -> dict[str, Any]:
        # None until the first array fixes them, which an empty list would not tell apart from
        # a stack with no channel axis.
        return {"channels": list(self.channels) if self.begun else None}

    def take(self, facts: dict[str, Any]) -> None:
        channels = facts["channels"]
        if channels is not None:
            self.channels, self.begun = tuple(str(label) for label in channels), True

    def restore(self) -> None:
        super().restore()
        if self.begun:
            self.reopen()

    def reopen(self) -> None:
        """Find again what it kept beside its facts."""
        # Asked for now, so files that have gone are found as its recording is opened, not
        # when a panel or a run first reads from them.
        self.stack()
