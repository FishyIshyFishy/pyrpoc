"""``SavedPages``: a stack's arrays kept as TIFF pages and read back one array at a time, and
``ChannelPages``, which writes a TIFF per channel."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from pyrpoc.utils.file_formats.tiff import Page, PageWriter, index_pages, read_array


class SavedPages:
    """Arrays already in TIFF pages, each as the pages of its channels. Nothing more is
    added: these are a finished recording's."""

    def __init__(self, pages: list[tuple[Page, ...]]):
        self.pages = pages

    def append(self, array: np.ndarray) -> None:
        del array
        raise ValueError("a recording read back from its files is finished")

    def close(self) -> None:
        """Nothing is open: every page was already written."""

    def __len__(self) -> int:
        return len(self.pages)

    def __getitem__(self, index: int) -> np.ndarray:
        return read_array(self.pages[index])

    @property
    def nbytes(self) -> int:
        # Only where each page lies is held; the pixels stay in the files.
        return 0


class ChannelPages(SavedPages):
    """Arrays added as a page onto each channel's new file of ``files``, which stay open until
    the store is closed."""

    def __init__(self, files: dict[str, Path]):
        super().__init__([])
        self.files = files
        self.writers = [PageWriter(path) for path in files.values()]

    def append(self, array: np.ndarray) -> None:
        planes = zip(self.writers, array, strict=True)
        self.pages.append(tuple(writer.add(plane) for writer, plane in planes))

    def close(self) -> None:
        for writer in self.writers:
            writer.close()


def pages_of_channels(files: dict[str, Path]) -> SavedPages:
    """The arrays in a TIFF per channel of ``files``, a page of each per array."""
    per_channel = [index_pages(path) for path in files.values()]
    counts = {len(pages) for pages in per_channel}
    if len(counts) != 1:
        raise ValueError(f"channel files hold different page counts: {sorted(counts)}")
    return SavedPages(list(zip(*per_channel, strict=True)))
