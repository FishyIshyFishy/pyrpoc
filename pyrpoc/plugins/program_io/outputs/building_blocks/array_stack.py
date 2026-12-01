"""``ArrayStack``: a program output that is a growing stack of arrays with named axes, the
same channels throughout, kept in memory or in its files."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import ClassVar, Protocol

import numpy as np

from pyrpoc.core.program_output import ProgramOutput
from pyrpoc.core.recording import Recording


class ArrayStore(Protocol):
    """Where a stack's arrays are kept, in the order they were added."""

    def append(self, array: np.ndarray) -> None: ...

    def __len__(self) -> int: ...

    def __getitem__(self, index: int) -> np.ndarray: ...

    def close(self) -> None:
        """Finish it: nothing more will be added."""
        ...

    @property
    def nbytes(self) -> int:
        """Memory held, in bytes."""
        ...


class HeldArrays:
    """Arrays kept in memory, each a read-only copy."""

    def __init__(self) -> None:
        self.arrays: list[np.ndarray] = []

    def append(self, array: np.ndarray) -> None:
        # Copied, so a caller reusing its buffer never changes what was added.
        held = np.array(array)
        held.setflags(write=False)
        self.arrays.append(held)

    def __len__(self) -> int:
        return len(self.arrays)

    def __getitem__(self, index: int) -> np.ndarray:
        return self.arrays[index]

    def close(self) -> None:
        """Nothing is open in memory."""

    @property
    def nbytes(self) -> int:
        return sum(array.nbytes for array in self.arrays)


def stored(array: np.ndarray) -> np.ndarray:
    """``array`` as it is kept: whole numbers in their own type, anything else as float32."""
    if np.issubdtype(array.dtype, np.integer):
        return array
    return array.astype(np.float32, copy=False)


class ArrayStack(ProgramOutput):
    """Arrays added one at a time, each with ``axes``, read back by position as float32. A
    first axis of ``"channel"`` is labelled by ``channels``, fixed by the first array added.
    Unsaved, the arrays are held in memory; saved, they are kept only in its files."""

    axes: ClassVar[tuple[str, ...]] = ()

    def __init__(self, *, name: str, recording: Recording, root: Path | None):
        super().__init__(name=name, recording=recording, root=root)
        self.store: ArrayStore = HeldArrays()
        self.channels: tuple[str, ...] = ()

    def add(self, array: np.ndarray, channels: Sequence[str]) -> None:
        """Add one array, kept where this stack keeps them, then tell subscribers."""
        self.check(array)
        labels = self.labels_for(array, channels)
        with self.lock:
            if len(self.store) and labels != self.channels:
                raise ValueError(f"{self.name} has channels {self.channels}, not {labels}")
            if not len(self.store):
                # Its files are named by its channels, which the first array fixes.
                self.channels = labels
                if self.root is not None:
                    self.store = self.store_in(self.root)
            self.store.append(stored(array))
        self.changed()

    def close(self) -> None:
        with self.lock:
            self.store.close()

    def store_in(self, root: Path) -> ArrayStore:
        """A new, empty store of this type's files beside ``root``."""
        raise NotImplementedError

    def save_to(self, root: Path) -> None:
        with self.lock:
            self.root = root
            if len(self.store):
                saved = self.store_in(root)
                for index in range(len(self.store)):
                    saved.append(self.store[index])
                self.store = saved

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
            return len(self.store)

    def __getitem__(self, index: int) -> np.ndarray:
        with self.lock:
            store = self.store
        # Read outside the lock, so a slow read from disk never holds up the run adding more.
        return store[index].astype(np.float32, copy=False)

    @property
    def nbytes(self) -> int:
        with self.lock:
            return self.store.nbytes
