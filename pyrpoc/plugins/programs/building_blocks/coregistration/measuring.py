"""Coregistration beyond the stage calibration: each scanner's lag and lead-in from its own
images, then the secondary's offset by matching the two detectors' outlines, and how well the
result holds across the field."""

# Lag and lead-in are measured on each scanner alone, against its own detector, so they need
# nothing the two detectors share. The offset is the only step that compares the detectors.

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Protocol

import numpy as np

from pyrpoc.plugins.programs.building_blocks.settings import Coregistration, ScanGeometry, Scanners

from ..functions.dual_galvo_raster import AO_LIMIT_V, scan_beyond_limit
from ..functions.galvo_raster import pixel_samples
from ..multisite import structure, view_shift
from .analysis import (
    AGREE_PX,
    LagLine,
    Match,
    edge_map,
    lag_line,
    lead_in_enough,
    translation_match,
)

PRIMARY_ALONE = Scanners(True, False)
SECONDARY_ALONE = Scanners(False, True)
BOTH = Scanners(True, True)

# The pixel periods the lag is measured at, as multiples of the scan's own.
PERIOD_MULTIPLES = (1, 2, 4)
# Shifts further than this from a line in the inverse period say the lag is not a fixed time.
LAG_LINEAR_PX = 1.0
# The longest lead-in the reference frame takes, and the shortest tried.
LONGEST_LEAD_IN = 4000
SHORTEST_LEAD_IN = 4
# The needed lead-in is found to within this share of itself.
LEAD_IN_PRECISION = 0.05
# Rescans of the secondary after its first, each correcting the offset by what it still shows.
OFFSET_REPEATS = 4


class CoregistrationError(Exception):
    """A step of the coregistration could not be measured."""


class OffsetUnclear(CoregistrationError):
    """The two detectors' outlines did not match clearly enough to place one on the other."""


class DualRig(Protocol):
    """Scans with one or both scanners and says what it is doing."""

    @property
    def channel_labels(self) -> list[str]: ...

    def frame(
        self, scan: ScanGeometry, scanners: Scanners, coregistration: Coregistration
    ) -> np.ndarray:
        """One ``(C, H, W)`` frame of ``scan`` in the primary's volts by ``scanners``."""
        ...

    def say(self, text: str) -> None: ...


def own_frame(swapped: bool) -> Coregistration:
    """The secondary driven in its own volts: the scan's axes on its channels, crossed when
    they are swapped."""
    return Coregistration(1.0, 1.0, 0.0, 0.0, 0.0, 1.0, False, False, swapped)


@dataclass(frozen=True)
class Alone:
    """One scanner scanning by itself: its name, how it is driven, the scan it takes, and the
    channel of the detector that sees it."""

    name: str
    scanners: Scanners
    driven: Coregistration
    scan: ScanGeometry
    channel: int

    def plane(self, rig: DualRig, scan: ScanGeometry) -> np.ndarray:
        return rig.frame(scan, self.scanners, self.driven)[self.channel]


def measure_lag(rig: DualRig, alone: Alone, sample_rate_hz: float) -> LagLine:
    """The scanner's lag behind its fast sweep, from where the same place sits at longer pixel
    periods. Raises ``CoregistrationError`` if the shifts do not follow a fixed lag."""
    periods, planes = [], []
    for multiple in PERIOD_MULTIPLES:
        scan = replace(alone.scan, dwell_time_us=alone.scan.dwell_time_us * multiple)
        # The real period, since samples per pixel truncate the dwell.
        periods.append(pixel_samples(scan.dwell_time_us, sample_rate_hz) / sample_rate_hz * 1e6)
        planes.append(structure(alone.plane(rig, scan)))
    shifts = [0.0]
    for plane in planes[1:]:
        found = view_shift(planes[0], plane, (0.0, 0.0), 0.5 * alone.scan.x_pixels)
        if found is None:
            raise CoregistrationError(
                f"{alone.name}: the view at a longer dwell did not match the first; the sample "
                "moved, changed or went out of focus"
            )
        shifts.append(found[0][0])
    line = lag_line(np.asarray(periods), np.asarray(shifts))
    if line.residual_px > LAG_LINEAR_PX:
        raise CoregistrationError(
            f"{alone.name}: the image shifted {', '.join(f'{s:+.1f}' for s in shifts)} px at "
            f"pixel periods {', '.join(f'{p:g}' for p in periods)} µs, which is not a fixed lag, "
            "so the lag model does not hold for this scanner"
        )
    rig.say(f"{alone.name}: lags its fast sweep by {line.lag_us:.1f} µs")
    return line


def longest_lead_in(scan: ScanGeometry) -> int:
    """The longest lead-in whose start stays within the AO range, up to ``LONGEST_LEAD_IN``."""
    room_v = AO_LIMIT_V + scan.fast_axis_offset - scan.fast_axis_amplitude
    return min(LONGEST_LEAD_IN, math.floor(room_v / scan.fast_step))


def measure_lead_in(rig: DualRig, alone: Alone) -> int:
    """The fewest lead-in pixels after which the scanner's sweep is steady where the image
    starts: halved from the longest until the image's left edge moves, then bisected."""
    longest = longest_lead_in(alone.scan)
    reference = alone.plane(rig, replace(alone.scan, extra_left=longest))

    def enough(lead_in: int) -> bool:
        return lead_in_enough(reference, alone.plane(rig, replace(alone.scan, extra_left=lead_in)))

    passed, failed = longest, longest // 2
    while failed >= SHORTEST_LEAD_IN and enough(failed):
        passed, failed = failed, failed // 2
    while failed >= SHORTEST_LEAD_IN and passed - failed > max(1, LEAD_IN_PRECISION * passed):
        middle = (passed + failed) // 2
        if enough(middle):
            passed = middle
        else:
            failed = middle
    rig.say(f"{alone.name}: needs {passed} lead-in pixels")
    return passed


def centred_on(
    scan: ScanGeometry, coregistration: Coregistration, centre_v: tuple[float, float]
) -> Coregistration:
    """``coregistration`` with the offset that puts the secondary at ``centre_v``, its own volts,
    where the primary is at the scan's centre."""
    zero = replace(coregistration, offset_fast_v=0.0, offset_slow_v=0.0)
    fast_v, slow_v = zero.secondary_volts(scan.fast_axis_offset, scan.slow_axis_offset)
    return replace(
        coregistration, offset_fast_v=centre_v[0] - fast_v, offset_slow_v=centre_v[1] - slow_v
    )


def corrected(
    scan: ScanGeometry, coregistration: Coregistration, shift_px: tuple[float, float]
) -> Coregistration:
    """``coregistration`` sending the secondary where its image showed the content
    ``shift_px`` away from the primary's."""
    # Content shifted by c pixels means the secondary lands where it was sent c pixels later; so
    # it is sent there from now on, which in its volts is a change of offset.
    slow_step = 2.0 * scan.slow_axis_amplitude / scan.y_pixels
    zero = replace(coregistration, offset_fast_v=0.0, offset_slow_v=0.0)
    fast_v, slow_v = zero.secondary_volts(shift_px[0] * scan.fast_step, shift_px[1] * slow_step)
    return replace(
        coregistration,
        offset_fast_v=coregistration.offset_fast_v + fast_v,
        offset_slow_v=coregistration.offset_slow_v + slow_v,
    )


def outlines_match(
    rig: DualRig,
    scan: ScanGeometry,
    target: np.ndarray,
    channel: int,
    coregistration: Coregistration,
) -> Match:
    """Where the secondary's outlines, scanned through ``coregistration``, sit against the
    primary's ``target``. Raises ``OffsetUnclear`` if they do not match clearly."""
    seen = edge_map(rig.frame(scan, SECONDARY_ALONE, coregistration)[channel])
    match = translation_match(target, seen)
    if not match.clear:
        raise OffsetUnclear(
            f"the two detectors' outlines did not match clearly (score {match.score:.2f}, "
            f"next best {match.runner_up:.2f}): move the secondary centre so both scanners see "
            "the same place, or use a sample with outlines in both detectors"
        )
    x, y = match.shift_px
    rig.say(f"secondary: {x:+.1f}, {y:+.1f} px from the primary (score {match.score:.2f})")
    return match


def find_offset(
    rig: DualRig,
    scan: ScanGeometry,
    coregistration: Coregistration,
    channels: tuple[int, int],
    sample_rate_hz: float,
) -> tuple[Coregistration, Match]:
    """The offset that lays the secondary's image on the primary's, found by matching their
    outlines and correcting until they are within half a pixel, and the last match."""
    samples = pixel_samples(scan.dwell_time_us, sample_rate_hz)
    beyond = scan_beyond_limit(scan, coregistration, BOTH, samples, sample_rate_hz)
    if beyond:
        raise CoregistrationError(f"the coregistered scan needs {'; '.join(beyond)}")
    target = edge_map(rig.frame(scan, PRIMARY_ALONE, coregistration)[channels[0]])
    match = outlines_match(rig, scan, target, channels[1], coregistration)
    first = math.hypot(*match.shift_px)
    for repeat in range(OFFSET_REPEATS):
        if math.hypot(*match.shift_px) < AGREE_PX:
            break
        coregistration = corrected(scan, coregistration, match.shift_px)
        match = outlines_match(rig, scan, target, channels[1], coregistration)
        if repeat == 0 and math.hypot(*match.shift_px) >= first:
            raise CoregistrationError(
                f"correcting the offset moved the images {first:.1f} px apart to "
                f"{math.hypot(*match.shift_px):.1f} px, so its sign is wrong"
            )
    return coregistration, match


def check(
    rig: DualRig, scan: ScanGeometry, coregistration: Coregistration, channels: tuple[int, int]
) -> dict[str, object]:
    """How far apart the two detectors' outlines are in one scan by both, over the whole field
    and in each quadrant."""
    frame = rig.frame(scan, BOTH, coregistration)
    primary, secondary = frame[channels[0]], frame[channels[1]]
    whole = translation_match(edge_map(primary), edge_map(secondary))
    height, width = primary.shape
    quadrants = []
    for rows in (slice(0, height // 2), slice(height // 2, height)):
        for cols in (slice(0, width // 2), slice(width // 2, width)):
            part = translation_match(edge_map(primary[rows, cols]), edge_map(secondary[rows, cols]))
            quadrants.append(list(part.shift_px) if part.clear else None)
    x, y = whole.shift_px
    rig.say(f"both: the detectors' outlines are {x:+.1f}, {y:+.1f} px apart")
    return {
        "residual_shift_px": list(whole.shift_px),
        "residual_score": whole.score,
        "quadrant_residuals_px": quadrants,
    }
