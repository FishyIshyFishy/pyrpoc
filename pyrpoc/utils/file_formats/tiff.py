"""TIFFs of uncompressed pages, appended one at a time, and each page's pixels read back alone by
where they lie in the file."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import tifffile


@dataclass(frozen=True)
class Page:
    """Where one page's pixels lie: its file, the byte they start at, its shape and its
    dtype."""

    path: Path
    offset: int
    shape: tuple[int, ...]
    dtype: np.dtype


def channel_paths(root: Path, channels: Sequence[str]) -> dict[str, Path]:
    """``<root>_<channel>.tiff`` for each channel, emptied."""
    paths = {label: root.with_name(f"{root.name}_{label}.tiff") for label in channels}
    for path in paths.values():
        path.unlink(missing_ok=True)
    return paths


def append_pages(paths: dict[str, Path], array: np.ndarray) -> tuple[Page, ...]:
    """One page per channel of a ``(C, H, W)`` array, onto that channel's file."""
    pages = []
    for path, plane in zip(paths.values(), array, strict=True):
        with tifffile.TiffWriter(str(path), append=True) as writer:
            pages.append(written(writer, path, plane))
    return tuple(pages)


def append_planes(path: Path, array: np.ndarray) -> tuple[Page, ...]:
    """Every channel of a ``(C, H, W)`` array as its own page, in order, onto one file."""
    with tifffile.TiffWriter(str(path), append=True) as writer:
        return tuple(written(writer, path, plane) for plane in array)


def written(writer: tifffile.TiffWriter, path: Path, plane: np.ndarray) -> Page:
    """Write ``plane`` as one page, in the dtype it has, and say where its pixels went."""
    placed = writer.write(plane, returnoffset=True)
    if placed is None:
        raise ValueError(f"{path.name}: tifffile did not write the page's pixels in one piece")
    return Page(path, placed[0], plane.shape, plane.dtype)


def read_page(page: Page) -> np.ndarray:
    """The pixels of one page."""
    # Read, not memory-mapped: a mapping would hold the file open, and Windows then refuses
    # to append to it or delete it.
    count = math.prod(page.shape)
    pixels = np.fromfile(page.path, dtype=page.dtype, count=count, offset=page.offset)
    return pixels.reshape(page.shape)


def read_array(pages: Sequence[Page]) -> np.ndarray:
    """Pages of one shape, stacked in order: a ``(C, H, W)`` array from a page per channel."""
    return np.stack([read_page(page) for page in pages])


def index_pages(path: Path) -> list[Page]:
    """Where every page of ``path`` lies, read from the file's directory alone."""
    pages = []
    with tifffile.TiffFile(str(path)) as tif:
        for page in tif.pages:
            if not isinstance(page, tifffile.TiffPage) or not page.is_contiguous:
                raise ValueError(f"{path.name} holds a page that is compressed or in pieces")
            dtype = np.dtype(page.dtype).newbyteorder(tif.byteorder)
            pages.append(Page(path, page.dataoffsets[0], tuple(page.shape), dtype))
    return pages
