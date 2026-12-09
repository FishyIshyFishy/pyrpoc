"""Scanner coregistration: where a dual galvo's secondary points relative to its primary,
measured against the stage."""

from __future__ import annotations

from .binding import COREGISTRATION_EMITS, calibration_beyond_limit, run_coregistration

__all__ = ["COREGISTRATION_EMITS", "calibration_beyond_limit", "run_coregistration"]
