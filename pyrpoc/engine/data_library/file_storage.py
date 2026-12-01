"""``FileStorage``: what a saved recording's outputs keep, in files beside its metadata file."""

from __future__ import annotations

import threading
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from pyrpoc.core.storage import StorageError
from pyrpoc.utils.file_formats.json_file import (
    append_json_lines,
    read_json,
    read_json_lines,
    write_json,
)
from pyrpoc.utils.file_formats.npy import NpyItems, NpyWriter, open_npy
from pyrpoc.utils.file_formats.tiff import (
    Page,
    PageWriter,
    index_pages,
    read_page,
    series_files,
)

from .memory_storage import MemoryStorage

# What reading an array back from a file that was moved, deleted or cut short raises.
UNREADABLE = (OSError, ValueError)


def gone(path: Path, why: Exception | str) -> StorageError:
    return StorageError(
        f"{path.name} can no longer be read from {path.parent}: the recording's files were "
        f"moved, deleted or changed ({why})"
    )


def files_of(path: Path) -> list[Path]:
    """The files of the series of TIFFs beginning at ``path``, which must be there."""
    files = series_files(path)
    if not files:
        raise gone(path, "it is not there")
    return files


class SavedStack(Protocol):
    """A stack kept in files: how large they are, and how it is finished."""

    def append(self, array: np.ndarray) -> None: ...

    def __len__(self) -> int: ...

    def __getitem__(self, index: int) -> np.ndarray: ...

    @property
    def nbytes(self) -> int: ...

    def finish(self) -> None: ...


class PictureFiles:
    """A stack of ``(C, H, W)`` pictures, each plane a page of its label's TIFF,
    ``<stem>_<label>.tiff``, so each label's file is that plane of every picture in order."""

    def __init__(self, stem: Path, labels: Sequence[str], *, finished: bool):
        self.paths = [stem.with_name(f"{stem.name}_{label}.tiff") for label in labels]
        self.finished = finished
        self.writers: list[PageWriter] = []
        # Each picture's pages, one per label. Empty for files being written, and for files
        # already there until they are first read from, since finding the pages walks them all.
        self.pages: list[tuple[Page, ...]] = []
        self.indexed = not finished
        self.nbytes = 0
        if finished:
            self.nbytes = sum(file.stat().st_size for path in self.paths for file in files_of(path))

    def append(self, array: np.ndarray) -> None:
        if self.finished:
            raise StorageError(f"{self.paths[0].name} belongs to a recording that has ended")
        if not self.writers:
            self.writers = [PageWriter(path) for path in self.paths]
        pages = tuple(writer.add(plane) for writer, plane in zip(self.writers, array, strict=True))
        self.nbytes += array.nbytes
        self.pages.append(pages)

    def pictures(self) -> list[tuple[Page, ...]]:
        if not self.indexed:
            try:
                per_label = [index_pages(path) for path in self.paths if files_of(path)]
            except UNREADABLE as exc:
                raise gone(self.paths[0], exc) from exc
            # A run cut off between two planes of a picture left one file a page ahead.
            self.pages = list(zip(*per_label, strict=False))
            self.indexed = True
        return self.pages

    def __len__(self) -> int:
        return len(self.pictures())

    def __getitem__(self, index: int) -> np.ndarray:
        pages = self.pictures()[index]
        try:
            return np.stack([read_page(page) for page in pages])
        except UNREADABLE as exc:
            raise gone(pages[0].path, exc) from exc

    def finish(self) -> None:
        self.finished = True
        for writer in self.writers:
            writer.close()
        self.writers = []


class ArrayFile:
    """A stack of arrays of one shape and dtype in one ``.npy``, whose first axis is their
    order."""

    def __init__(self, path: Path, *, finished: bool):
        self.path = path
        self.finished = finished
        self.writer: NpyWriter | None = None
        self.items: NpyItems | None = None
        self.count = 0
        if finished:
            try:
                self.items, self.count = open_npy(path)
            except UNREADABLE as exc:
                raise gone(path, exc) from exc

    def append(self, array: np.ndarray) -> None:
        if self.finished:
            raise StorageError(f"{self.path.name} belongs to a recording that has ended")
        if self.writer is None:
            self.writer = NpyWriter(self.path, array)
            self.items = self.writer.items
        self.writer.add(array)
        self.count += 1

    def __len__(self) -> int:
        return self.count

    def __getitem__(self, index: int) -> np.ndarray:
        items = self.items
        if items is None:
            raise IndexError(f"{self.path.name} holds no arrays yet")
        try:
            return items.read(range(self.count)[index])
        except UNREADABLE as exc:
            raise gone(self.path, exc) from exc

    @property
    def nbytes(self) -> int:
        items = self.items
        return 0 if items is None else self.count * int(np.prod(items.shape)) * items.dtype.itemsize

    def finish(self) -> None:
        self.finished = True
        if self.writer is not None:
            self.writer.close()
            self.writer = None


class FileStorage:
    """Everything the outputs of one recording keep, in files that hang their names off the
    stem ``root``: ``<root>_<output>.json`` its facts, ``<root>_<output>.jsonl`` its lines,
    ``<root>_<output>[_<part>]_<label>.tiff`` each plane of its pictures and
    ``<root>_<output>[_<part>].npy`` its other arrays. ``finished`` says the files are those of
    a run that has ended, to be read and never added to."""

    def __init__(self, root: Path, *, finished: bool):
        self.root = root
        self.finished = finished
        # By output and part.
        self.stacks: dict[tuple[str, str], SavedStack] = {}
        # The outputs whose lines file this run has begun; one left there by a recording since
        # deleted is replaced, not added to.
        self.logging: set[str] = set()
        # A run keeps on its own thread while the GUI thread reads.
        self.lock = threading.Lock()

    def path(self, output: str, part: str, suffix: str) -> Path:
        name = f"{self.root.name}_{output}_{part}" if part else f"{self.root.name}_{output}"
        return self.root.with_name(f"{name}{suffix}")

    def write(self, output: str, facts: Any) -> None:
        write_json(self.path(output, "", ".json"), facts)

    def read(self, output: str) -> Any | None:
        path = self.path(output, "", ".json")
        return read_json(path) if path.is_file() else None

    def extend(self, output: str, lines: Sequence[Any]) -> None:
        path = self.path(output, "", ".jsonl")
        with self.lock:
            if output not in self.logging:
                path.unlink(missing_ok=True)
                self.logging.add(output)
            append_json_lines(path, lines)

    def lines(self, output: str) -> list[Any]:
        path = self.path(output, "", ".jsonl")
        return read_json_lines(path) if path.is_file() else []

    def pictures(self, output: str, part: str, labels: Sequence[str]) -> SavedStack:
        with self.lock:
            if (output, part) not in self.stacks:
                stem = self.path(output, part, "")
                self.stacks[output, part] = PictureFiles(stem, labels, finished=self.finished)
            return self.stacks[output, part]

    def arrays(self, output: str, part: str) -> SavedStack:
        with self.lock:
            if (output, part) not in self.stacks:
                path = self.path(output, part, ".npy")
                self.stacks[output, part] = ArrayFile(path, finished=self.finished)
            return self.stacks[output, part]

    def nbytes(self, output: str) -> int:
        with self.lock:
            stacks = [stack for (name, _part), stack in self.stacks.items() if name == output]
        return sum(stack.nbytes for stack in stacks)

    def finish(self) -> None:
        with self.lock:
            self.finished = True
            for stack in self.stacks.values():
                stack.finish()

    def take(self, held: MemoryStorage) -> None:
        """Keep everything ``held`` holds, in the files a run saving from its start would have
        left."""
        for output, text in held.facts.items():
            self.path(output, "", ".json").write_text(text, encoding="utf-8")
        for output, lines in held.logs.items():
            self.path(output, "", ".jsonl").write_text("".join(lines), encoding="utf-8")
        for (output, part), stack in held.stacks.items():
            labels = stack.labels
            saved = (
                self.arrays(output, part) if labels is None else self.pictures(output, part, labels)
            )
            for array in stack.held:
                saved.append(array)
