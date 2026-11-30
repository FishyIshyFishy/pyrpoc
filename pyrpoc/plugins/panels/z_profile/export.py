"""Writing a profile as CSV: one row per frame, area and channel."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

HEADER = ("frame", "region", "channel", "mean_intensity")


def write_csv(path: Path, labels: list[str], channels: tuple[str, ...], table: np.ndarray) -> None:
    """``table`` is ``(frame, area, channel)``, its areas named by ``labels``. Frames count from
    1, as in ImageJ."""
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(HEADER)
        for frame, row in enumerate(table, start=1):
            for label, means in zip(labels, row, strict=True):
                for channel, mean in zip(channels, means, strict=True):
                    writer.writerow(
                        (frame, label, channel, "" if np.isnan(mean) else f"{mean:.6g}")
                    )
