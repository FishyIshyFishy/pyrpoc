"""TIFFs of uncompressed pages, added one at a time to a file held open, and each page's pixels
read back alone from where they lie in the file."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import tifffile

# A classic TIFF, the kind every viewer opens, holds under 4 GiB: a series carries on in a new
# file before one would pass this.
FILE_LIMIT_BYTES = (1 << 32) - (1 << 26)


@dataclass(frozen=True)
class Page:
    """Where one page's pixels lie: its file, the byte they start at, its shape and its
    dtype."""

    path: Path
    offset: int
    shape: tuple[int, ...]
    dtype: np.dtype


def numbered(path: Path, number: int) -> Path:
    """The ``number``-th file of the series beginning at ``path``: ``path`` itself, then
    ``<stem>_2``, ``<stem>_3`` and so on beside it."""
    return path if number == 1 else path.with_name(f"{path.stem}_{number}{path.suffix}")


def series_files(path: Path) -> list[Path]:
    """Every file there is of the series beginning at ``path``, in order."""
    files: list[Path] = []
    while (file := numbered(path, len(files) + 1)).is_file():
        files.append(file)
    return files


class PageWriter:
    """A new series of TIFFs beginning at ``path``, replacing any there, the file being added
    to held open. Each page is on disk before ``add`` returns, so the series can be read as it
    grows."""

    def __init__(self, path: Path):
        self.first = path
        self.number = 0
        self.begin_file()

    def begin_file(self) -> None:
        self.number += 1
        self.path = numbered(self.first, self.number)
        # A file left by a recording since deleted would be read as this series' next.
        numbered(self.first, self.number + 1).unlink(missing_ok=True)
        # Opened here rather than by tifffile, so each page can be flushed for readers.
        self.handle = self.path.open("w+b")
        # Held open: a writer opened again for each page must walk every page already in the
        # file to find where the next one goes.
        self.writer = tifffile.TiffWriter(self.handle)

    def add(self, plane: np.ndarray) -> Page:
        """Write ``plane`` as one page, in the dtype it has, and say where its pixels went."""
        if self.handle.tell() + plane.nbytes > FILE_LIMIT_BYTES:
            self.close()
            self.begin_file()
        placed = self.writer.write(plane, returnoffset=True)
        if placed is None:
            raise ValueError(f"{self.path.name}: the page's pixels were not written in one piece")
        self.handle.flush()
        return Page(self.path, placed[0], plane.shape, plane.dtype)

    def close(self) -> None:
        self.writer.close()
        self.handle.close()


def read_page(page: Page) -> np.ndarray:
    """The pixels of one page."""
    # Read, not memory-mapped: a mapping would hold the file open, and Windows then refuses
    # to add to it or delete it.
    count = math.prod(page.shape)
    pixels = np.fromfile(page.path, dtype=page.dtype, count=count, offset=page.offset)
    return pixels.reshape(page.shape)


def index_pages(path: Path) -> list[Page]:
    """Where every page of the series beginning at ``path`` lies, in order, read from each
    file's directory alone."""
    pages: list[Page] = []
    for file in series_files(path):
        with tifffile.TiffFile(str(file)) as tif:
            for page in tif.pages:
                if not isinstance(page, tifffile.TiffPage) or not page.is_contiguous:
                    raise ValueError(f"{file.name} holds a page that is compressed or in pieces")
                dtype = np.dtype(page.dtype).newbyteorder(tif.byteorder)
                pages.append(Page(file, page.dataoffsets[0], tuple(page.shape), dtype))
    return pages
