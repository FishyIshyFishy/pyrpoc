"""``Preflight``: the one judge of whether a run can start. The panel asks it whenever something
it looks at changes, and the executor asks it again as it starts the run, so both see one list."""

from __future__ import annotations

from collections.abc import Collection, Mapping
from dataclasses import dataclass
from pathlib import Path

from pyrpoc.core.device import Connection, Device
from pyrpoc.core.program import Program
from pyrpoc.core.program_input import ParameterError, ProgramInputValues
from pyrpoc.engine.acquisition.save_target import SaveTarget
from pyrpoc.engine.data_library.format import META_SUFFIX, recordings_in
from pyrpoc.engine.data_library.store import LibraryStore

from . import claims
from .earlier import earlier_inputs
from .program_inputs import ProgramInputsStore


class NotReady(Exception):
    """A run cannot start: the message lists everything it needs."""

    def __init__(self, missing: list[str]):
        self.missing = list(missing)
        super().__init__(needs_text(missing))


def needs_text(missing: list[str]) -> str:
    """What a run needs, as one line."""
    # Semicolons, since one need may itself list several things with commas.
    return "; ".join(f"needs {each}" for each in missing)


@dataclass(frozen=True)
class Start:
    """A start asked for: the program, and what the workbench holds for it now. ``unreadable``
    says why, by key, each earlier output input's newest in the folder cannot be read."""

    program: Program
    inputs: ProgramInputsStore
    inventory: list[Device]
    save: SaveTarget
    unreadable: Mapping[str, str]


class Preflight:
    """One start, judged whole: its devices are there and free, it has somewhere to save, its
    input values are valid, every earlier output it reads is in the folder, memory has room for
    it if it is not saved, and the program's own ``preflight`` is satisfied. Every need is
    listed at once."""

    def __init__(self, start: Start, held: Collection[Device], library: LibraryStore):
        self.start = start
        self.held = held
        self.library = library

    def blockers(self) -> list[str]:
        """Everything the run still needs; empty when it may start."""
        return [
            *self.devices(),
            *self.saving(),
            *self.values(),
            *self.earlier_outputs(),
            *self.start.program.preflight(self),
            *self.room(),
        ]

    def devices(self) -> list[str]:
        required = list(self.start.program.devices)
        absent = claims.missing(required, self.start.inventory)
        if absent:
            return [f"{cls.display_name} added in Devices" for cls in absent]
        claimed = claims.resolve(required, self.start.inventory).values()
        # A run never opens a session itself, so one closed now would fail at its first call.
        closed = [
            f"{each.display_name} connected"
            for each in claimed
            if each.connection is Connection.SESSION and not each.session_open
        ]
        busy = [
            f"{each.display_name} free of the run using it" for each in claimed if each in self.held
        ]
        return [*closed, *busy]

    def saving(self) -> list[str]:
        save = self.start.save
        if not save.enabled:
            return []
        needs = [] if save.folder is not None else ["a folder to save into"]
        return needs if save.filename else [*needs, "a name to save under"]

    def values(self) -> list[str]:
        """Each input whose current value its rules refuse."""
        needs: list[str] = []
        for each in self.start.program.inputs:
            try:
                each.rule.coerce(self.start.inputs.get(each.key))
            except ParameterError as exc:
                needs.append(f"a valid {each.rule.label} ({exc})")
        return needs

    def earlier_outputs(self) -> list[str]:
        """Each earlier output input with no value: none of its type in the folder, or the
        newest there cannot be read."""
        where = "a folder" if self.folder is None else "this folder"
        needs: list[str] = []
        for key, rule in earlier_inputs(self.start.program.inputs).items():
            if self.start.inputs.get(key) is not None:
                continue
            if key in self.start.unreadable:
                needs.append(f"a {rule.label} that can be read ({self.start.unreadable[key]})")
            else:
                needs.append(f"a {rule.label} saved in {where}")
        return needs

    def room(self) -> list[str]:
        # A saved run keeps its data in its files, so only one that is not saved needs room.
        if self.start.save.enabled or not self.library.full:
            return []
        return [
            "room in memory, or saving turned on (close unsaved recordings in the data "
            "library, or turn on auto-purge there)"
        ]

    @property
    def folder(self) -> Path | None:
        return self.start.save.folder

    def recordings_in_folder(self) -> list[str]:
        if self.folder is None:
            return []
        return [path.name.removesuffix(META_SUFFIX) for path in recordings_in(self.folder)]

    @property
    def inputs(self) -> ProgramInputValues:
        return self.start.inputs.values_for(self.start.program.inputs)
