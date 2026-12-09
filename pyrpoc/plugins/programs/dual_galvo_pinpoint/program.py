"""Dual galvo pinpoint: park the primary, the secondary or both at one point, typed or picked
off an image either scanned, and leave them there."""

from __future__ import annotations

from pyrpoc.core.program import PreflightContext, Program, RunContext, program_registry
from pyrpoc.plugins.devices import DAQ, DualGalvo
from pyrpoc.plugins.program_io.inputs import GALVO_TARGET, PINPOINT_SCANNERS
from pyrpoc.plugins.programs.building_blocks.settings import (
    COREGISTRATION_INPUTS,
    Coregistration,
    Scanners,
)

from ..building_blocks.functions.dual_galvo_park import (
    aim_scanners_at_pixel,
    park_beyond_limit,
    park_scanners,
)
from ..building_blocks.runners import ArmAndRun, Single


@program_registry.register("dual_galvo_pinpoint")
class DualGalvoPinpoint(Program):
    display_name = "Pinpoint"
    group = "Dual Galvo"
    order = 61
    devices = [DualGalvo]
    inputs = [PINPOINT_SCANNERS, GALVO_TARGET, *COREGISTRATION_INPUTS]
    cards = {
        # The target is the primary's volts; the secondary follows through the coregistration.
        "Point (Primary Volts)": (PINPOINT_SCANNERS, GALVO_TARGET),
        "Scanner Coregistration": COREGISTRATION_INPUTS,
    }
    runners = [
        Single(),
        ArmAndRun(
            aim_scanners_at_pixel,
            label="Park at point…",
            icon=None,
            tooltip="Arm, then click a pixel to park the beam there",
        ),
    ]

    def preflight(self, ctx: PreflightContext) -> list[str]:
        return park_beyond_limit(ctx.inputs)

    def run(self, ctx: RunContext) -> None:
        target = ctx.inputs[GALVO_TARGET]
        ctx.status(f"parking at {target.fast_v:.3f} / {target.slow_v:.3f} V")
        # The DAQ is bound though ``devices`` does not name it: claims follow ``backed_by``.
        park_scanners(
            ctx.devices[DAQ],
            ctx.devices[DualGalvo],
            target,
            Scanners.named(ctx.inputs[PINPOINT_SCANNERS]),
            Coregistration.from_inputs(ctx.inputs),
        )
