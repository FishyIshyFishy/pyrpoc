"""``MemoryStorage``: what an unsaved recording's outputs keep, held in memory."""

from __future__ import annotations

import json
import threading
from collections.abc import Sequence
from typing import Any

import numpy as np

from pyrpoc.utils.file_formats.json_file import json_line, json_text


class HeldStack:
    """Arrays held in memory, each a read-only copy. ``labels`` name the planes of pictures,
    and are None for arrays that are not pictures."""

    def __init__(self, labels: tuple[str, ...] | None):
        self.labels = labels
        self.held: list[np.ndarray] = []

    def append(self, array: np.ndarray) -> None:
        # Copied, so a caller reusing its buffer never changes what was added.
        copy = np.array(array)
        copy.setflags(write=False)
        self.held.append(copy)

    def __len__(self) -> int:
        return len(self.held)

    def __getitem__(self, index: int) -> np.ndarray:
        return self.held[index]

    @property
    def nbytes(self) -> int:
        return sum(array.nbytes for array in self.held)


class MemoryStorage:
    """Everything the outputs of one recording keep, held in memory: each output's facts and
    lines as the JSON text a file of them would hold, and its stacks of arrays."""

    def __init__(self) -> None:
        self.facts: dict[str, str] = {}
        self.logs: dict[str, list[str]] = {}
        # By output and part.
        self.stacks: dict[tuple[str, str], HeldStack] = {}
        # A run keeps on its own thread while the GUI thread reads.
        self.lock = threading.Lock()

    def write(self, output: str, facts: Any) -> None:
        self.facts[output] = json_text(facts)

    def read(self, output: str) -> Any | None:
        return json.loads(self.facts[output]) if output in self.facts else None

    def extend(self, output: str, lines: Sequence[Any]) -> None:
        with self.lock:
            self.logs.setdefault(output, []).extend(json_line(line) for line in lines)

    def lines(self, output: str) -> list[Any]:
        with self.lock:
            return [json.loads(line) for line in self.logs.get(output, [])]

    def pictures(self, output: str, part: str, labels: Sequence[str]) -> HeldStack:
        return self.stack(output, part, tuple(labels))

    def arrays(self, output: str, part: str) -> HeldStack:
        return self.stack(output, part, None)

    def stack(self, output: str, part: str, labels: tuple[str, ...] | None) -> HeldStack:
        with self.lock:
            return self.stacks.setdefault((output, part), HeldStack(labels))

    def nbytes(self, output: str) -> int:
        with self.lock:
            stacks = [stack for (name, _part), stack in self.stacks.items() if name == output]
        return sum(stack.nbytes for stack in stacks)

    def finish(self) -> None:
        """Nothing is open in memory."""
