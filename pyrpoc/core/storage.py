"""``Storage``: where a recording keeps what its outputs hold, and ``Stack``, arrays kept there
in the order they were added."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Protocol

import numpy as np


class StorageError(Exception):
    """What a recording keeps cannot be read back. The message says what, and why."""


class Stack(Protocol):
    """Arrays kept one after another, each read back alone by its place."""

    def append(self, array: np.ndarray) -> None: ...

    def __len__(self) -> int: ...

    def __getitem__(self, index: int) -> np.ndarray: ...


class Storage(Protocol):
    """Where one recording keeps what its outputs hold: memory, or its files. Each output keeps,
    under its own name, facts, lines, and stacks of arrays."""

    def write(self, output: str, facts: Any) -> None:
        """Keep ``facts``, as JSON, in place of the facts ``output`` kept before."""
        ...

    def read(self, output: str) -> Any | None:
        """The facts ``output`` kept last; None when it kept none."""
        ...

    def extend(self, output: str, lines: Sequence[Any]) -> None:
        """Keep each of ``lines``, as JSON, after every line ``output`` kept before."""
        ...

    def lines(self, output: str) -> list[Any]:
        """Every line ``output`` kept, oldest first."""
        ...

    def pictures(self, output: str, part: str, labels: Sequence[str]) -> Stack:
        """The stack ``output`` keeps its ``part`` in, of ``(len(labels), height, width)``
        arrays: pictures, kept where an image viewer opens them, each plane under its label."""
        ...

    def arrays(self, output: str, part: str) -> Stack:
        """The stack ``output`` keeps its ``part`` in, of arrays of any one shape."""
        ...

    def nbytes(self, output: str) -> int:
        """The size of the arrays ``output`` keeps, in bytes."""
        ...

    def finish(self) -> None:
        """Nothing more will be kept: its run has ended."""
        ...
