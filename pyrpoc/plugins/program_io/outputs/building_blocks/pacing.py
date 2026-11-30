"""``ReadPacer``: when an output fed faster than panels draw should tell its subscribers."""

from __future__ import annotations

import time


class ReadPacer:
    """Says to tell subscribers of new content once what they were last told of has been read,
    or once ``patience_s`` has passed regardless, so panels are never sent frames faster than
    they draw them and a busy run never waits on them."""

    # Each change queues a redraw of every panel showing the output, and a redraw of a large
    # frame can take longer than a fast camera takes to deliver the next one.

    def __init__(self, patience_s: float):
        self.patience_s = patience_s
        self.read = True
        self.told_at = -patience_s

    def note_read(self) -> None:
        self.read = True

    def should_tell(self) -> bool:
        now = time.monotonic()
        if not (self.read or now - self.told_at >= self.patience_s):
            return False
        self.read = False
        self.told_at = now
        return True
