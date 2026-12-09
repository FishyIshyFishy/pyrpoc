"""Parking one or both scanners of a dual galvo at one point in the primary's volts, typed or
picked off an image either scanned."""

from __future__ import annotations

import numpy as np

from pyrpoc.core.program_input import InputReader, ParameterError, ProgramInputs
from pyrpoc.plugins.devices import DAQ, DualGalvo
from pyrpoc.plugins.program_io.inputs import (
    GALVO_TARGET,
    PINPOINT_SCANNERS,
    SCAN_SCANNERS,
    PixelPick,
    Point,
)
from pyrpoc.plugins.programs.building_blocks.settings import (
    Coregistration,
    ScanGeometry,
    Scanners,
)

from .dual_galvo_raster import beyond_limit
from .galvo_park import park_galvos


def parked_volts(
    target: Point, scanners: Scanners, coregistration: Coregistration
) -> tuple[float, ...]:
    """Each driven scanner's ``(fast, slow)`` volts at ``target``, primary first."""
    # No lag term: a parked scanner is not sweeping.
    volts: tuple[float, ...] = ()
    if scanners.primary:
        volts += (target.fast_v, target.slow_v)
    if scanners.secondary:
        volts += coregistration.secondary_volts(target.fast_v, target.slow_v)
    return volts


def park_scanners(
    daq: DAQ,
    dual: DualGalvo,
    target: Point,
    scanners: Scanners,
    coregistration: Coregistration,
) -> None:
    """Send ``scanners`` to ``target`` in one write and leave them there."""
    channels = dual.ao_channels(scanners.primary, scanners.secondary)
    park_galvos(daq, channels, parked_volts(target, scanners, coregistration))


def park_beyond_limit(inputs: InputReader) -> list[str]:
    """What each scanner ``inputs`` park needs for their target to be within the AO range."""
    target = inputs[GALVO_TARGET]
    scanners = Scanners.named(inputs[PINPOINT_SCANNERS])
    coregistration = Coregistration.from_inputs(inputs)
    needs = []
    if scanners.primary:
        needs += beyond_limit(
            "primary", "point", np.array([target.fast_v]), np.array([target.slow_v])
        )
    if scanners.secondary:
        fast, slow = coregistration.secondary_volts(target.fast_v, target.slow_v)
        needs += beyond_limit("secondary", "point", np.array([fast]), np.array([slow]))
    return needs


def target_at(pick: PixelPick, now: Coregistration) -> Point:
    """The primary's volts at the picked pixel, whichever scanner scanned it, placed by the
    coregistration the program inputs hold ``now``. Raises ``ParameterError`` for an image that
    no dual galvo program scanned."""
    parameters = pick.parameters
    if SCAN_SCANNERS.key not in parameters:
        raise ParameterError(
            f"{pick.source_label} was not scanned with a dual galvo program, so its pixel does "
            "not say which scanner it belongs to"
        )
    scan = ScanGeometry.from_parameters(parameters, pick.source_label)
    fast_v, slow_v = scan.voltage_at(pick.x, pick.y)
    if not Scanners.named(SCAN_SCANNERS.rule.decode(parameters[SCAN_SCANNERS.key])).primary:
        # Through the secondary's volts the image was taken at, so editing the coregistration
        # since then never moves the target.
        then = Coregistration.from_parameters(parameters, pick.source_label)
        fast_v, slow_v = now.primary_volts(*then.secondary_volts(fast_v, slow_v))
    return Point(fast_v, slow_v, pick.source_label, pick.x, pick.y)


def aim_scanners_at_pixel(pick: PixelPick, inputs: ProgramInputs) -> None:
    """Point the scanners at the picked pixel: its primary volts become the target."""
    inputs.set(GALVO_TARGET.key, target_at(pick, Coregistration.current(inputs)))
