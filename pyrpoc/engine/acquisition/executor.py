"""``Executor``: runs programs, one ``Run`` per start, each on its own worker thread and each
filling one recording, in parts."""

# No Qt, so runs can be driven without a QApplication. The executor owns what a program does not:
# the recording each run fills, the save policy, and which devices each run holds. Runs may
# overlap as long as they hold no device in common.

from __future__ import annotations

import threading
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from pyrpoc.core.device import Device
from pyrpoc.core.program import Cancelled, Program, RunContext
from pyrpoc.core.recording import Outcome, Recording, RecordingPart, utc_now
from pyrpoc.core.storage import Storage
from pyrpoc.engine.acquisition.save_target import SaveTarget
from pyrpoc.engine.data_library.file_storage import FileStorage
from pyrpoc.engine.data_library.memory_storage import MemoryStorage
from pyrpoc.engine.data_library.saving import RecordingSaver, save_location
from pyrpoc.engine.data_library.store import LibraryStore

from . import claims
from .inbox import RunInbox, device_state
from .preflight import NotReady, Preflight, Start


class Run:
    """One execution of one program: the recording it fills and its saver, its inbox, whether
    it repeats, and whether it is still going."""

    def __init__(
        self,
        program: Program,
        run_id: int,
        devices: dict[type[Device], Device],
        recording: Recording,
        saver: RecordingSaver | None,
        inbox: RunInbox,
        repeat: bool,
    ):
        self.program = program
        self.id = run_id
        self.devices = devices
        self.recording = recording
        self.saver = saver
        self.inbox = inbox
        self.repeat = repeat
        self.cancel = threading.Event()
        # Set to end a repeating run once the work it is doing is done.
        self.winding_down = threading.Event()
        self.running = True

    def stop(self) -> None:
        """Ask the program to stop at its next cancellation point."""
        # A blocking NI scan is one call, so a stop lands after it completes.
        self.cancel.set()

    def wind_down(self) -> None:
        """Let a repeating run finish the work it is doing, then end."""
        self.winding_down.set()


@dataclass(frozen=True)
class RunCallbacks:
    """How runs report back, each called on that run's worker thread."""

    on_status: Callable[[Run, str], None]
    on_failed: Callable[[Run, str], None]
    on_finished: Callable[[Run], None]


class Executor:
    def __init__(self, library: LibraryStore, callbacks: RunCallbacks):
        self.library = library
        self.callbacks = callbacks
        self.leases = claims.Leases()
        self._run_id = 0
        self._lock = threading.RLock()

    def preflight(self, start: Start) -> list[str]:
        """Everything ``start`` still needs; empty when it may start."""
        with self._lock:
            return Preflight(start, self.leases.held(), self.library).blockers()

    def start(self, start: Start, *, note: str, repeat: bool) -> Run:
        """Start the program on a worker thread of its own, filling a new recording that
        ``note`` goes to. Raises ``NotReady``, listing everything it needs, before anything
        opens."""
        # Judged under the lock, so no other run can take a device between judging and claiming.
        with self._lock:
            needs = self.preflight(start)
            if needs:
                raise NotReady(needs)
            program = start.program
            devices = claims.resolve(list(program.devices), start.inventory)
            self._run_id += 1
            recording, saver = self.open_recording(program.registry_key, start.save, note)
            inbox = RunInbox(program, start.inputs, devices, saver)
            run = Run(program, self._run_id, devices, recording, saver, inbox, repeat)
            self.leases.take(run.id, devices.values())
            ctx = self.begin_part(run)
            self.launch(run, ctx)
        return run

    def open_recording(
        self, program_key: str, save: SaveTarget, note: str
    ) -> tuple[Recording, RecordingSaver | None]:
        """A new recording with no parts yet, and its saver if saving is on. Its outputs keep
        what they hold in its files if saving is on, and in memory if not."""
        root: Path | None = None
        meta_path: Path | None = None
        name = save.filename
        storage: Storage = MemoryStorage()
        if save.enabled:
            # A recording still open in the library keeps its name even once its files have
            # left the folder, so no new recording is saved under it.
            taken = {each.location for each in self.library.recordings() if each.location}
            root, meta_path = save_location(save.root, taken)
            name = root.name
            storage = FileStorage(root, finished=False)
        recording = Recording(
            program_key=program_key,
            name=name,
            started_at=utc_now(),
            parts=[],
            location=meta_path,
            storage=storage,
            note=note,
            finished=False,
            outcome=None,
        )
        saver = None if root is None else RecordingSaver(recording, root)
        # Begun before its first part, whose parameters may write sidecar files into the folder.
        if saver is not None:
            saver.begin()
        return recording, saver

    def begin_part(self, run: Run) -> RunContext:
        """Add a part to the run's recording, made with the settings the run has been given
        and holding a new output for each the program emits, and return the context its passes
        run in. The first part's outputs take their declared names; part n's add `` n``."""
        recording = run.recording
        number = len(recording.parts) + 1
        outputs = {
            name: output_type(name=name if number == 1 else f"{name} {number}", recording=recording)
            for name, output_type in run.program.emits.items()
        }
        part = RecordingPart(
            started_at=utc_now(),
            parameters=run.inbox.parameters(),
            devices=device_state(run.devices),
            outputs=tuple(output.name for output in outputs.values()),
        )
        # Replaced whole, never changed in place: the GUI thread may be reading them.
        named = {output.name: output for output in outputs.values()}
        recording.outputs = {**recording.outputs, **named}
        recording.parts = [*recording.parts, part]
        self.announce(run, first=number == 1)
        return RunContext(
            inputs=run.inbox,
            devices=run.devices,
            outputs=outputs,
            cancel=run.cancel,
            on_status=lambda text: self.callbacks.on_status(run, text),
        )

    def announce(self, run: Run, *, first: bool) -> None:
        """Put the recording's new part on disk, and the recording in the library the first
        time."""
        if run.saver is not None:
            run.saver.part_begun()
        if first:
            self.library.add(run.recording)
        else:
            self.library.notify()

    def launch(self, run: Run, ctx: RunContext) -> None:
        thread = threading.Thread(
            target=self.worker,
            args=(run, ctx),
            name=f"pyrpoc-run-{run.id}",
            daemon=True,
        )
        thread.start()

    def worker(self, run: Run, ctx: RunContext) -> None:
        # The run boundary: whatever a program raises becomes a reported failure.
        outcome = Outcome.COMPLETED
        failures: list[str] = []
        try:
            run.program.run(ctx)
            while run.repeat and not run.winding_down.is_set():
                # Edits to fixed inputs made during a pass are applied here, between passes.
                if run.inbox.apply_settings():
                    ctx = self.begin_part(run)
                run.program.run(ctx)
        except Cancelled:
            outcome = Outcome.STOPPED  # a clean stop, not a failure: what the Stop button does
        except Exception as exc:
            outcome, failures = Outcome.FAILED, [str(exc)]
        finally:
            self.finalize(run, outcome, failures)

    def finalize(self, run: Run, outcome: Outcome, failures: list[str]) -> None:
        """Let the run's devices go, then close its recording."""
        # Reported rather than raised: this runs on the worker thread after the program. The
        # devices are let go first, since nothing of the run touches them any more.
        with self._lock:
            self.leases.release(run.id)
            run.running = False
        for message in close_recording(run.recording, run.saver, outcome, failures):
            self.callbacks.on_failed(run, message)
        self.callbacks.on_finished(run)


def close_recording(
    recording: Recording, saver: RecordingSaver | None, outcome: Outcome, failures: list[str]
) -> list[str]:
    """Finish the recording's storage, then its saver, and set how its run ended: failed if the
    run or any closing failed. Returns every failure's message, the run's own first."""
    failures = [*failures, *closing_failures([recording.storage.finish])]
    recording.outcome = Outcome.FAILED if failures else outcome
    if saver is not None:
        first = failures[0] if failures else None
        failures += closing_failures([lambda: saver.finalize(first)])
    if failures:
        recording.outcome = Outcome.FAILED
    recording.finished = True
    return failures


def closing_failures(closers: list[Callable[[], None]]) -> list[str]:
    """Call every closer, returning each failure's message."""
    # Collected rather than raised: a failed save is still a failure, and the other closers
    # must still run. Closing writes files, which raise whatever their library raises.
    failures: list[str] = []
    for close in closers:
        try:
            close()
        except Exception as exc:
            failures.append(str(exc))
    return failures
