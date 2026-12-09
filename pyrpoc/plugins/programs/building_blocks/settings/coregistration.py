"""The secondary scanner relative to the primary: ``Coregistration``, read from its program
inputs or from an image's parameters, which maps volts between the two."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, TypeVar

import numpy as np

from pyrpoc.core.program_input import (
    InputReader,
    ParameterError,
    ProgramInputs,
    ProgramInputValues,
)
from pyrpoc.plugins.program_io.inputs import (
    COREGISTRATION_FILE,
    PRIMARY,
    SECONDARY,
    SECONDARY_EXTRA_LEFT_FACTOR,
    SECONDARY_FAST_LAG_US,
    SECONDARY_FLIP_FAST,
    SECONDARY_FLIP_SLOW,
    SECONDARY_OFFSET_FAST_V,
    SECONDARY_OFFSET_SLOW_V,
    SECONDARY_SCALE_FAST,
    SECONDARY_SCALE_SLOW,
    SECONDARY_SWAP_AXES,
)

from .scan import ScanGeometry, values_from_parameters

# The inputs ``Coregistration`` is made from.
COREGISTRATION_VALUES = (
    SECONDARY_SCALE_FAST,
    SECONDARY_SCALE_SLOW,
    SECONDARY_OFFSET_FAST_V,
    SECONDARY_OFFSET_SLOW_V,
    SECONDARY_FAST_LAG_US,
    SECONDARY_EXTRA_LEFT_FACTOR,
    SECONDARY_FLIP_FAST,
    SECONDARY_FLIP_SLOW,
    SECONDARY_SWAP_AXES,
)
# The Scanner Coregistration card: the file its values were loaded from, then the values.
COREGISTRATION_INPUTS = (COREGISTRATION_FILE, *COREGISTRATION_VALUES)

Volts = TypeVar("Volts", float, np.ndarray)


@dataclass(frozen=True)
class Scanners:
    """Which of the two scanners a run drives."""

    primary: bool
    secondary: bool

    @classmethod
    def named(cls, choice: str) -> Scanners:
        """The scanners a Primary, Secondary or Both choice names."""
        return cls(choice != SECONDARY, choice != PRIMARY)


@dataclass(frozen=True)
class Coregistration:
    """Where the secondary points relative to the primary: per secondary channel, its volts per
    primary volt, its volts where the primary is at 0 V, and whether it runs the other way;
    whether its fast channel follows the primary's slow axis; how much later it follows the fast
    sweep; and its lead-in as a multiple of the primary's."""

    scale_fast: float
    scale_slow: float
    offset_fast_v: float
    offset_slow_v: float
    fast_lag_us: float
    extra_left_factor: float
    flip_fast: bool
    flip_slow: bool
    swap_axes: bool

    @classmethod
    def from_inputs(cls, values: InputReader) -> Coregistration:
        return cls(
            scale_fast=values[SECONDARY_SCALE_FAST],
            scale_slow=values[SECONDARY_SCALE_SLOW],
            offset_fast_v=values[SECONDARY_OFFSET_FAST_V],
            offset_slow_v=values[SECONDARY_OFFSET_SLOW_V],
            fast_lag_us=values[SECONDARY_FAST_LAG_US],
            extra_left_factor=values[SECONDARY_EXTRA_LEFT_FACTOR],
            flip_fast=values[SECONDARY_FLIP_FAST],
            flip_slow=values[SECONDARY_FLIP_SLOW],
            swap_axes=values[SECONDARY_SWAP_AXES],
        )

    @classmethod
    def current(cls, inputs: ProgramInputs) -> Coregistration:
        """The coregistration the program inputs hold now."""
        return cls.from_inputs(
            ProgramInputValues({each.key: inputs.get(each.key) for each in COREGISTRATION_VALUES})
        )

    @classmethod
    def from_parameters(cls, parameters: Mapping[str, Any], source: str) -> Coregistration:
        """The coregistration a recording's ``parameters`` hold. Raises ``ParameterError``
        naming ``source`` if they hold none."""
        missing = [each.key for each in COREGISTRATION_VALUES if each.key not in parameters]
        if missing:
            raise ParameterError(
                f"{source} was not scanned with a scanner coregistration: it has no "
                + ", ".join(missing)
            )
        return cls.from_inputs(values_from_parameters(COREGISTRATION_VALUES, parameters))

    @property
    def fast_gain(self) -> float:
        """Signed secondary fast volts per primary volt."""
        return -self.scale_fast if self.flip_fast else self.scale_fast

    @property
    def slow_gain(self) -> float:
        """Signed secondary slow volts per primary volt."""
        return -self.scale_slow if self.flip_slow else self.scale_slow

    def secondary_volts(self, fast_v: Volts, slow_v: Volts) -> tuple[Volts, Volts]:
        """The secondary's ``(fast, slow)`` volts at the spot the primary reaches at
        ``(fast_v, slow_v)``."""
        along_fast, along_slow = (slow_v, fast_v) if self.swap_axes else (fast_v, slow_v)
        return (
            self.offset_fast_v + self.fast_gain * along_fast,
            self.offset_slow_v + self.slow_gain * along_slow,
        )

    def primary_volts(self, fast_v: Volts, slow_v: Volts) -> tuple[Volts, Volts]:
        """The primary's ``(fast, slow)`` volts at the spot the secondary reaches at
        ``(fast_v, slow_v)``."""
        along_fast = (fast_v - self.offset_fast_v) / self.fast_gain
        along_slow = (slow_v - self.offset_slow_v) / self.slow_gain
        return (along_slow, along_fast) if self.swap_axes else (along_fast, along_slow)

    def lag_volts(self, scan: ScanGeometry, samples_per_pixel: int, sample_rate_hz: float) -> float:
        """How far ahead, in the primary's fast volts, the secondary is sent so that it is where
        the primary is despite its lag."""
        # A ramp advanced in time is the same ramp shifted in volts. The pixel period comes from
        # the samples per pixel, since they truncate the dwell.
        pixel_period_us = samples_per_pixel / sample_rate_hz * 1e6
        return scan.fast_step * self.fast_lag_us / pixel_period_us

    def secondary_lead_in(self, scan: ScanGeometry) -> int:
        """The lead-in pixels the secondary needs for ``scan``."""
        # Rounded first, so a factor such as 1.1 does not round 330.00000000000006 up to 331.
        return math.ceil(round(scan.extra_left * self.extra_left_factor, 6))
