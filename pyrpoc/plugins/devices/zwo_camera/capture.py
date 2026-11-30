"""``Capture``: one stretch of streaming. The camera's thread reads every frame into a fixed pool
of buffers and keeps those its ``Plan`` asks for; a program takes them, saves them and hands the
buffers back."""

from __future__ import annotations

import queue
import threading
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from .sdk import Roi, ZwoError

# How long a take waits between checks that the run is still going.
TAKE_POLL_S = 0.05


@dataclass(frozen=True)
class Plan:
    """Which frames a capture keeps: groups of ``average`` frames, one group at each time point
    ``interval_s`` apart (0: one after another), until ``groups`` are kept or, with None, until
    stopped. ``auto_gain`` steers the gain to a mid-range brightness as it goes."""

    interval_s: float
    average: int
    groups: int | None
    auto_gain: bool

    @property
    def frames(self) -> int | None:
        """The raw frames it keeps, or None when it runs until stopped."""
        return None if self.groups is None else self.groups * self.average


@dataclass(frozen=True)
class Frame:
    """A kept frame, in a pool buffer that goes back with ``Capture.release``, and when it came
    in, in seconds from the first frame kept."""

    pixels: np.ndarray
    t_s: float


class Capture:
    """The frames one plan keeps, handed from the camera's thread to a program's. When the
    program falls behind the pool runs dry, and each frame then lost is counted as an
    overrun, never dropped silently."""

    def __init__(self, roi: Roi, plan: Plan, buffers: int):
        self.roi = roi
        self.plan = plan
        self.buffers = buffers
        self.pool: queue.SimpleQueue[np.ndarray] = queue.SimpleQueue()
        for _ in range(buffers):
            self.pool.put(self.blank())
        # Read into while the pool is dry, so the camera's own buffer keeps draining.
        self.scratch = self.blank()
        self.kept: queue.SimpleQueue[Frame] = queue.SimpleQueue()
        self.ended = threading.Event()
        self.fault = ""
        self.t0: float | None = None
        self.next_tick: float | None = None
        self.group_left = 0
        self.frames_kept = 0
        self.overruns = 0
        self.late_points = 0
        # Filled in by the camera's thread: what the camera itself dropped, when the capture
        # ended, and the sensor's temperature and cooler power every few seconds.
        self.camera_dropped = 0
        self.finished_at: float | None = None
        self.temperatures: list[tuple[float, float | None, int | None]] = []

    def blank(self) -> np.ndarray:
        return np.empty((self.roi.height, self.roi.width), self.roi.dtype)

    # On the camera's thread.

    def target(self) -> np.ndarray:
        """Where the next frame is read: a free buffer, or the scratch one when none is."""
        try:
            return self.pool.get_nowait()
        except queue.Empty:
            return self.scratch

    def offer(self, buffer: np.ndarray, now: float) -> None:
        """Keep the frame just read into ``buffer`` if the plan wants it, else give the buffer
        back."""
        if self.t0 is None:
            self.t0 = now
        if self.group_left == 0:
            if not self.due(now):
                self.give_back(buffer)
                return
            self.group_left = self.plan.average
        if buffer is self.scratch:
            self.overruns += 1
            return
        self.kept.put(Frame(buffer, now - self.t0))
        self.frames_kept += 1
        self.group_left -= 1
        if self.plan.frames is not None and self.frames_kept >= self.plan.frames:
            self.ended.set()

    def due(self, now: float) -> bool:
        """Whether a time point has come, counting one missed when the camera is too slow
        for the interval."""
        interval = self.plan.interval_s
        if interval > 0 and self.next_tick is not None and now < self.next_tick:
            return False
        tick = now if self.next_tick is None else self.next_tick
        self.next_tick = tick + interval
        if interval > 0 and self.next_tick < now:
            self.late_points += 1
            self.next_tick = now + interval
        return True

    def give_back(self, buffer: np.ndarray) -> None:
        if buffer is not self.scratch:
            self.pool.put(buffer)

    def fail(self, message: str) -> None:
        self.fault = message
        self.ended.set()

    # On the program's thread.

    def take(self, sleep: Callable[[float], None]) -> Frame | None:
        """The next kept frame, waiting with ``sleep``; None once the plan is done and every
        frame it kept has been taken."""
        # A program passes ``ctx.sleep``, so a stopped run ends the wait; it is also called
        # once up front, so a stop is felt while frames arrive faster than they are taken.
        sleep(0)
        while True:
            try:
                return self.kept.get(timeout=TAKE_POLL_S)
            except queue.Empty:
                if self.fault:
                    raise ZwoError(self.fault) from None
                if self.ended.is_set() and self.kept.empty():
                    return None
                sleep(0)

    def newest(self, sleep: Callable[[float], None]) -> Frame | None:
        """The latest kept frame, giving back every older one waiting."""
        frame = self.take(sleep)
        while frame is not None and not self.kept.empty():
            self.release(frame)
            frame = self.kept.get_nowait()
        return frame

    def release(self, frame: Frame) -> None:
        """Hand a taken frame's buffer back to the pool."""
        self.give_back(frame.pixels)

    @property
    def pool_used(self) -> float:
        """How full the pool is, 0 to 1: how far saving has fallen behind the camera."""
        # Read on another thread than fills it, so it is a close estimate, not a count.
        return 1.0 - self.pool.qsize() / self.buffers
