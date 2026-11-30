"""Mean intensity per frame inside regions, and in the control: everything outside all of them."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import cv2
import numpy as np

CONTROL = "Control"


class Frames(Protocol):
    """A stack of ``(channel, y, x)`` frames, read by index."""

    def __len__(self) -> int: ...

    def __getitem__(self, index: int) -> np.ndarray: ...


@dataclass(frozen=True)
class Region:
    """A named area of the image, lit where ``area`` is true."""

    label: str
    area: np.ndarray


def polygon_area(points: list[tuple[float, float]], shape: tuple[int, int]) -> np.ndarray:
    """The pixels inside a closed outline given as ``(x, y)`` image coordinates."""
    grid = np.zeros(shape, dtype=np.uint8)
    outline = np.round(np.asarray(points, dtype=np.float64)).astype(np.int32)
    cv2.fillPoly(grid, [outline], 1)
    return grid != 0


def control_area(regions: list[Region], shape: tuple[int, int]) -> np.ndarray:
    """Everything outside every region."""
    inside = np.zeros(shape, dtype=bool)
    for region in regions:
        inside |= region.area
    return ~inside


def frame_means(frame: np.ndarray, areas: list[np.ndarray]) -> np.ndarray:
    """``(area, channel)`` mean intensities of one ``(channel, y, x)`` frame; NaN for an empty
    area."""
    means = np.full((len(areas), frame.shape[0]), np.nan, dtype=np.float64)
    for index, area in enumerate(areas):
        if area.any():
            means[index] = frame[:, area].mean(axis=1)
    return means


class Profile:
    """The means of each region and then the control, per channel, for every frame taken in so
    far. Frames are only ever added, so a live run costs one frame's work per new frame."""

    def __init__(self) -> None:
        self.areas: list[np.ndarray] = []
        self.rows: list[np.ndarray] = []

    def restart(self, regions: list[Region], shape: tuple[int, int]) -> None:
        self.areas = [region.area for region in regions] + [control_area(regions, shape)]
        self.rows = []

    def catch_up(self, frames: Frames) -> None:
        for index in range(len(self.rows), len(frames)):
            self.rows.append(frame_means(frames[index], self.areas))

    def table(self) -> np.ndarray:
        """``(frame, area, channel)`` means, the control last among the areas."""
        return np.stack(self.rows)
