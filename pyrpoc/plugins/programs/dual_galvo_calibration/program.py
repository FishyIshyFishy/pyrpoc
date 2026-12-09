"""Dual galvo calibration: each scanner measured against the stage, and the secondary written
relative to the primary in a file the coregistration card loads."""

from __future__ import annotations

from pyrpoc.core.program import PreflightContext, Program, RunContext, program_registry
from pyrpoc.plugins.devices import DAQ, DualGalvo, PriorStage
from pyrpoc.plugins.program_io.inputs import (
    AI_CHANNELS,
    AI_MAX_V,
    AI_MIN_V,
    SAMPLE_RATE_MHZ,
    SECONDARY_CENTRE_FAST_V,
    SECONDARY_CENTRE_SLOW_V,
)
from pyrpoc.plugins.programs.building_blocks.settings import SCAN_GEOMETRY_INPUTS

from ..building_blocks.coregistration import (
    COREGISTRATION_EMITS,
    calibration_beyond_limit,
    run_coregistration,
)
from ..building_blocks.runners import Single

SECONDARY_CENTRE = (SECONDARY_CENTRE_FAST_V, SECONDARY_CENTRE_SLOW_V)
DAQ_INPUTS = (SAMPLE_RATE_MHZ, AI_MIN_V, AI_MAX_V, AI_CHANNELS)


@program_registry.register("dual_galvo_calibration")
class DualGalvoCalibration(Program):
    display_name = "Calibration"
    group = "Dual Galvo"
    order = 62
    devices = [DualGalvo, DAQ, PriorStage]
    inputs = [*SCAN_GEOMETRY_INPUTS, *SECONDARY_CENTRE, *DAQ_INPUTS]
    cards = {"Scan": SCAN_GEOMETRY_INPUTS, "Secondary": SECONDARY_CENTRE, "DAQ": DAQ_INPUTS}
    fixed = [*SCAN_GEOMETRY_INPUTS, *SECONDARY_CENTRE, *DAQ_INPUTS]
    emits = COREGISTRATION_EMITS
    runners = [Single()]

    def preflight(self, ctx: PreflightContext) -> list[str]:
        return calibration_beyond_limit(ctx.inputs)

    def run(self, ctx: RunContext) -> None:
        run_coregistration(ctx)
