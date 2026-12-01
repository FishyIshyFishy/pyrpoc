"""A ``.npy`` whose first axis grows: arrays of one shape added one at a time, the file whole
after each, and each read back alone."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import IO

import numpy as np
from numpy.lib import format as npy_format


@dataclass(frozen=True)
class NpyItems:
    """Where the arrays of a growing ``.npy`` lie: its file, the byte the first starts at, and
    the shape and dtype of each."""

    path: Path
    offset: int
    shape: tuple[int, ...]
    dtype: np.dtype

    def read(self, index: int) -> np.ndarray:
        """The ``index``-th array."""
        # Read, not memory-mapped: a mapping would hold the file open, and Windows then
        # refuses to add to it or delete it.
        count = math.prod(self.shape)
        start = self.offset + index * count * self.dtype.itemsize
        return np.fromfile(self.path, dtype=self.dtype, count=count, offset=start).reshape(
            self.shape
        )


def write_header(handle: IO[bytes], dtype: np.dtype, shape: tuple[int, ...]) -> None:
    """The ``.npy`` header for an array of ``shape``, at the start of ``handle``."""
    # numpy pads the header for the first axis to grow, so it is the same length every time.
    handle.seek(0)
    header = {"descr": npy_format.dtype_to_descr(dtype), "fortran_order": False, "shape": shape}
    npy_format.write_array_header_1_0(handle, header)


class NpyWriter:
    """A new ``.npy`` at ``path``, replacing any there, of arrays shaped and typed like the
    first given, held open while they are added. Each is on disk before ``add`` returns."""

    def __init__(self, path: Path, first: np.ndarray):
        self.handle = path.open("w+b")
        self.count = 0
        write_header(self.handle, first.dtype, (0, *first.shape))
        self.items = NpyItems(path, self.handle.tell(), first.shape, first.dtype)

    def add(self, array: np.ndarray) -> None:
        items = self.items
        if array.shape != items.shape or array.dtype != items.dtype:
            raise ValueError(
                f"{items.path.name} holds {items.dtype} arrays of shape {items.shape}, not "
                f"{array.dtype} of shape {array.shape}"
            )
        self.handle.seek(0, 2)
        self.handle.write(np.ascontiguousarray(array).data)
        self.count += 1
        write_header(self.handle, items.dtype, (self.count, *items.shape))
        self.handle.flush()

    def close(self) -> None:
        self.handle.close()


def open_npy(path: Path) -> tuple[NpyItems, int]:
    """Where the arrays of the growing ``.npy`` at ``path`` lie, and how many there are."""
    with path.open("rb") as handle:
        npy_format.read_magic(handle)
        shape, _fortran, dtype = npy_format.read_array_header_1_0(handle)
        return NpyItems(path, handle.tell(), tuple(shape[1:]), dtype), shape[0]
