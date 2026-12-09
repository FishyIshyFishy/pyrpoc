"""The dual galvo raster: the AO rows that sweep one or both scanners over the same field, and a
run's scan built from them."""

# Every volt here is the primary's: the secondary's rows are built in the primary's frame and
# mapped through the coregistration at the end, so its flips and swap need no handling of their
# own.

from __future__ import annotations

from dataclasses import replace

import numpy as np

from pyrpoc.core.program import RunContext
from pyrpoc.core.program_input import InputReader
from pyrpoc.plugins.devices import DAQ, DualGalvo
from pyrpoc.plugins.program_io.inputs import (
    AI_CHANNELS,
    MASK_LINES,
    MASKS,
    SCAN_SCANNERS,
    lines_for,
)
from pyrpoc.plugins.programs.building_blocks.settings import (
    AiRange,
    Coregistration,
    ScanGeometry,
    Scanners,
    rate_hz,
)

from .galvo_raster import Raster, pixel_samples, sweep_rows
from .mask_ttl import mask_ttl

# The AO channels' range on the card; NI refuses a waveform beyond it only once the run is under
# way.
AO_LIMIT_V = 10.0


def beyond_limit(scanner: str, what: str, fast: np.ndarray, slow: np.ndarray) -> list[str]:
    """What ``scanner`` needs to keep its ``fast`` and ``slow`` volts within the AO range, if
    either channel leaves it."""
    for channel, volts in (("fast", fast), ("slow", slow)):
        worst = float(volts.flat[np.argmax(np.abs(volts))])
        if abs(worst) > AO_LIMIT_V:
            reaches = f"{worst:.1f}".replace("-", "\u2212")
            return [
                f"a {scanner} {what} within ±{AO_LIMIT_V:g} V "
                f"(its {channel} channel reaches {reaches} V)"
            ]
    return []


def lead_in(scan: ScanGeometry, coregistration: Coregistration, scanners: Scanners) -> int:
    """The lead-in pixels of each line: the longest any driven scanner needs."""
    needed = []
    if scanners.primary:
        needed.append(scan.extra_left)
    if scanners.secondary:
        needed.append(coregistration.secondary_lead_in(scan))
    return max(needed)


def held_columns(scan: ScanGeometry, line_lead_in: int, own_lead_in: int) -> np.ndarray:
    """The columns a scanner needing ``own_lead_in`` is sent to in a line that leads in by
    ``line_lead_in``: it holds at the start of its own lead-in until it is time to ramp."""
    # So each scanner moves through the image the same whether it scans alone or with the other.
    return np.maximum(np.arange(-line_lead_in, scan.x_pixels + scan.extra_right), -own_lead_in)


def dual_waveform(
    scan: ScanGeometry,
    coregistration: Coregistration,
    scanners: Scanners,
    samples_per_pixel: int,
    sample_rate_hz: float,
) -> np.ndarray:
    """The AO rows for one frame of the driven scanners: each one's ``(fast, slow)``, primary
    first, every line leading in by ``lead_in``."""
    line_lead_in = lead_in(scan, coregistration, scanners)
    rows = []
    if scanners.primary:
        columns = held_columns(scan, line_lead_in, scan.extra_left)
        rows.append(sweep_rows(scan, scan.fast_volts(columns), samples_per_pixel))
    if scanners.secondary:
        columns = held_columns(scan, line_lead_in, coregistration.secondary_lead_in(scan))
        lag_v = coregistration.lag_volts(scan, samples_per_pixel, sample_rate_hz)
        fast, slow = sweep_rows(scan, scan.fast_volts(columns) + lag_v, samples_per_pixel)
        rows.append(np.vstack(coregistration.secondary_volts(fast, slow)))
    return np.vstack(rows)


def swept_corners(
    scan: ScanGeometry, own_lead_in: int, lag_v: float
) -> tuple[np.ndarray, np.ndarray]:
    """The ``(fast, slow)`` primary volts at the corners of what a scanner leading in by
    ``own_lead_in`` and ``lag_v`` ahead sweeps; a linear map takes its extremes there."""
    last = scan.x_pixels + scan.extra_right - 1
    fast = scan.fast_volts(np.array([-own_lead_in, last])) + lag_v
    slow = scan.slow_volts(np.array([0, scan.y_pixels - 1]))
    fast_grid, slow_grid = np.meshgrid(fast, slow)
    return fast_grid.ravel(), slow_grid.ravel()


def scan_beyond_limit(
    scan: ScanGeometry,
    coregistration: Coregistration,
    scanners: Scanners,
    samples_per_pixel: int,
    sample_rate_hz: float,
) -> list[str]:
    """What each driven scanner needs for its sweep, lead-in and lag included, to stay within
    the AO range."""
    needs = []
    if scanners.primary:
        needs += beyond_limit("primary", "scan", *swept_corners(scan, scan.extra_left, 0.0))
    if scanners.secondary:
        lag_v = coregistration.lag_volts(scan, samples_per_pixel, sample_rate_hz)
        corners = swept_corners(scan, coregistration.secondary_lead_in(scan), lag_v)
        needs += beyond_limit("secondary", "scan", *coregistration.secondary_volts(*corners))
    return needs


def run_beyond_limit(inputs: InputReader) -> list[str]:
    """What a dual galvo scan of ``inputs`` needs to stay within the AO range."""
    scan = ScanGeometry.from_inputs(inputs)
    sample_rate_hz = rate_hz(inputs)
    return scan_beyond_limit(
        scan,
        Coregistration.from_inputs(inputs),
        Scanners.named(inputs[SCAN_SCANNERS]),
        pixel_samples(scan.dwell_time_us, sample_rate_hz),
        sample_rate_hz,
    )


def dual_raster(
    ctx: RunContext, scan: ScanGeometry, scanners: Scanners, coregistration: Coregistration
) -> Raster:
    """A scan of ``scan``, in the primary's volts, by ``scanners`` placed by ``coregistration``,
    reading the run's analog inputs. Its ``scan`` leads in by the longest lead-in, so its frames
    crop where the image starts."""
    sample_rate_hz = rate_hz(ctx.inputs)
    samples_per_pixel = pixel_samples(scan.dwell_time_us, sample_rate_hz)
    waveform = dual_waveform(scan, coregistration, scanners, samples_per_pixel, sample_rate_hz)
    return Raster(
        ctx.devices[DAQ],
        ctx.devices[DualGalvo].ao_channels(scanners.primary, scanners.secondary),
        ctx.inputs[AI_CHANNELS],
        replace(scan, extra_left=lead_in(scan, coregistration, scanners)),
        sample_rate_hz,
        AiRange.from_inputs(ctx.inputs),
        samples_per_pixel,
        waveform,
        {},
    )


def dual_raster_for_run(ctx: RunContext) -> Raster:
    """The run's scan, by the scanners and coregistration its inputs name, with its masks'
    lines."""
    raster = dual_raster(
        ctx,
        ScanGeometry.from_inputs(ctx.inputs),
        Scanners.named(ctx.inputs[SCAN_SCANNERS]),
        Coregistration.from_inputs(ctx.inputs),
    )
    masks = ctx.inputs[MASKS]
    lines = lines_for(masks, ctx.inputs[MASK_LINES])
    device = raster.daq.config.device_name
    ttl = mask_ttl(masks, lines, raster.scan, raster.samples_per_pixel, device)
    return replace(raster, ttl=ttl)
