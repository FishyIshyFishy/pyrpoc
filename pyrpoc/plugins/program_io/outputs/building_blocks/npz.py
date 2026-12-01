"""``NpzStack``: an ``ArrayStack`` saved as one ``.npz`` when its recording closes."""

from __future__ import annotations

from pathlib import Path
from typing import TypeVar

import numpy as np

from pyrpoc.core.recording import Recording
from pyrpoc.utils.file_formats.npz import read_npz, write_npz

from .array_stack import ArrayStack, HeldArrays

S = TypeVar("S", bound="NpzStack")


class NpzStack(ArrayStack):
    """``<root>_<name>.npz`` holding ``data``, every array stacked in order, and ``channels``."""

    def store_in(self, root: Path) -> HeldArrays:
        # Held until the recording closes: an npz cannot be appended to.
        del root
        return HeldArrays()

    def close(self) -> None:
        if self.root is not None and len(self.store):
            self.write_file(self.root)
        super().close()

    def save_to(self, root: Path) -> None:
        # Written when closed, as a run saving it from the start would have.
        with self.lock:
            self.root = root

    def write_file(self, root: Path) -> None:
        path = root.with_name(f"{root.name}_{self.name}.npz")
        write_npz(
            path,
            {
                "data": np.stack([self.store[index] for index in range(len(self.store))]),
                "channels": np.asarray(self.channels, dtype=str),
                **self.extra(),
            },
        )
        self.paths = {self.name: path}

    def extra(self) -> dict[str, np.ndarray]:
        """More arrays to save beside the data, read back by ``take_extra``."""
        return {}

    def take_extra(self, arrays: dict[str, np.ndarray]) -> None:
        del arrays

    @classmethod
    def load(cls: type[S], *, name: str, recording: Recording, files: dict[str, Path]) -> S:
        output = cls(name=name, recording=recording, root=None)
        if files:
            (path,) = files.values()
            arrays = read_npz(path)
            output.channels = tuple(str(label) for label in arrays["channels"])
            for array in arrays["data"]:
                output.store.append(array)
            output.take_extra(arrays)
        return output
