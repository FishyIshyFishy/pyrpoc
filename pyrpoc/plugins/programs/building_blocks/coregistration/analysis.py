"""Measurements on the two scanners' images: the outlines two detectors share, how far one
image is shifted from the other, and how a scanner's lag shows in its images."""

# The two detectors see the same sample with different contrast (fluorescence against IR
# transmission), so their intensities do not correlate; the outlines of things do. Matched on the
# test data, edge maps scored about 0.5 where blurred intensities scored 0.35 with no margin.

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from ..multisite import best_near, overlap_scores, structure, view_shift

# Line-to-line offsets in a detector, smoothing before the gradient, smoothing of the gradient,
# and the shading taken out of it, in pixels.
EDGE_PRESMOOTH_PX = 2.5
EDGE_SMOOTH_PX = 2.0
EDGE_SHADING_PX = 40.0
# A match between the detectors is trusted at this score or above, when nothing further than
# EXCLUDE_PX from it scores more than 1 / MARGIN of it.
MATCH_SCORE = 0.25
MARGIN = 2.0
EXCLUDE_PX = 15.0
# The furthest the images are searched apart, as a share of the field, so they always overlap
# by most of it.
SEARCH_FRACTION = 0.5
# Below this many pixels apart, two shifts of one frame are taken to agree.
AGREE_PX = 0.5
# How far a frame's left tenth or right half is searched for from where it was.
WINDOW_SEARCH_PX = 8.0


def edge_map(plane: np.ndarray) -> np.ndarray:
    """Where ``plane`` has outlines, normalised: its smoothed gradient, line offsets and shading
    taken out."""
    a = plane.astype(np.float32)
    # The IR detector adds an offset to each line.
    a = a - np.median(a, axis=1, keepdims=True)
    a = cv2.GaussianBlur(a, (0, 0), EDGE_PRESMOOTH_PX)
    gradient = np.hypot(cv2.Sobel(a, cv2.CV_32F, 1, 0), cv2.Sobel(a, cv2.CV_32F, 0, 1))
    gradient = cv2.GaussianBlur(gradient, (0, 0), EDGE_SMOOTH_PX)
    gradient = gradient - cv2.GaussianBlur(gradient, (0, 0), EDGE_SHADING_PX)
    return (gradient - gradient.mean()) / gradient.std()


@dataclass(frozen=True)
class Match:
    """How far the second image's content sits from the first's, ``(x, y)`` in pixels, how well
    they match there, and the best match more than ``EXCLUDE_PX`` away."""

    shift_px: tuple[float, float]
    score: float
    runner_up: float

    @property
    def clear(self) -> bool:
        return self.score >= MATCH_SCORE and self.score >= MARGIN * self.runner_up


def translation_match(first: np.ndarray, second: np.ndarray) -> Match:
    """Where the content of edge map ``second`` sits relative to edge map ``first``, of the same
    shape, searched by translation alone."""
    height, width = first.shape
    scores = overlap_scores(first, second, (height, width))
    radius = SEARCH_FRACTION * min(height, width)
    # ``overlap_scores`` gives where ``second``'s corner sits in ``first``'s pixels, which is
    # the content's shift with its sign turned.
    (dy, dx), score = best_near(scores, (0.0, 0.0), radius)
    rows = np.fft.fftfreq(2 * height, 1.0 / (2 * height))[:, None]
    cols = np.fft.fftfreq(2 * width, 1.0 / (2 * width))[None, :]
    elsewhere = (rows - dy) ** 2 + (cols - dx) ** 2 > EXCLUDE_PX**2
    within = rows**2 + cols**2 <= radius**2
    runner_up = float(np.max(np.where(elsewhere & within, scores, -np.inf)))
    return Match((-float(dx), -float(dy)), score, runner_up)


def window_shift(before: np.ndarray, after: np.ndarray, columns: slice) -> np.ndarray | None:
    """How far the content of ``columns`` of plane ``before`` moved to reach ``after``, as
    ``(x, y)`` pixels; None if it is not found near where it was."""
    found = view_shift(
        structure(before[:, columns]), structure(after[:, columns]), (0.0, 0.0), WINDOW_SEARCH_PX
    )
    return None if found is None else np.asarray(found[0])


def lead_in_enough(reference: np.ndarray, frame: np.ndarray) -> bool:
    """Whether ``frame``'s left tenth sits where its right half does, against ``reference``,
    taken with a lead-in long enough: then the sweep was already steady where the image starts."""
    width = reference.shape[1]
    left = window_shift(reference, frame, slice(0, width // 10))
    right = window_shift(reference, frame, slice(width // 2, width))
    if left is None or right is None:
        return False
    return float(np.hypot(*(left - right))) < AGREE_PX


@dataclass(frozen=True)
class LagLine:
    """A scanner's lag behind its fast sweep, in µs, and how far the shifts it was fitted to
    stray from it, in pixels."""

    lag_us: float
    residual_px: float


def lag_line(periods_us: np.ndarray, shifts_px: np.ndarray) -> LagLine:
    """The line through fast shifts against inverse pixel periods: content sits at
    ``x + lag / T`` pixels, so its slope is the lag."""
    inverse = 1.0 / periods_us
    slope, intercept = np.polyfit(inverse, shifts_px, 1)
    residual = shifts_px - (slope * inverse + intercept)
    return LagLine(float(slope), float(np.max(np.abs(residual))))
