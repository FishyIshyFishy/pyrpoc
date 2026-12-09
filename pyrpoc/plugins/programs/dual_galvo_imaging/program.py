"""Dual galvo imaging: raster the primary, the secondary or both over the same field, read the
analog inputs, add a frame."""

from __future__ import annotations

from pyrpoc.core.program import PreflightContext, Program, RunContext, program_registry
from pyrpoc.plugins.devices import DAQ, DualGalvo
from pyrpoc.plugins.program_io.inputs import (
    AI_CHANNELS,
    AI_MAX_V,
    AI_MIN_V,
    MASK_LINES,
    MASKS,
    NUM_FRAMES,
    SAMPLE_RATE_MHZ,
    SCAN_SCANNERS,
)
from pyrpoc.plugins.program_io.outputs import ImageOutput
from pyrpoc.plugins.programs.building_blocks.settings import (
    COREGISTRATION_INPUTS,
    SCAN_GEOMETRY_INPUTS,
)

from ..building_blocks.functions.dual_galvo_raster import dual_raster_for_run, run_beyond_limit
from ..building_blocks.functions.run_loops import count_off
from ..building_blocks.runners import Continuous, Single


@program_registry.register("dual_galvo_imaging")
class DualGalvoImaging(Program):
    display_name = "Imaging"
    group = "Dual Galvo"
    order = 60
    devices = [DualGalvo, DAQ]
    inputs = [
        SCAN_SCANNERS,
        *SCAN_GEOMETRY_INPUTS,
        *COREGISTRATION_INPUTS,
        NUM_FRAMES,
        SAMPLE_RATE_MHZ,
        AI_MIN_V,
        AI_MAX_V,
        AI_CHANNELS,
        MASKS,
        MASK_LINES,
    ]
    # MASKS has no row: masks are drawn and edited in a Mask Editor.
    cards = {
        # Every volt entered is the primary's; the secondary follows through the coregistration.
        "Scan (Primary Volts)": (SCAN_SCANNERS, *SCAN_GEOMETRY_INPUTS),
        "Scanner Coregistration": COREGISTRATION_INPUTS,
        "Frames": (NUM_FRAMES,),
        "DAQ": (SAMPLE_RATE_MHZ, AI_MIN_V, AI_MAX_V, AI_CHANNELS),
        "Modulation": (MASK_LINES,),
    }
    # What sets the shape of each image, and what places it: a pick reads the image's part
    # parameters, which hold a live input only as the program last read it.
    fixed = [
        SCAN_SCANNERS,
        *SCAN_GEOMETRY_INPUTS,
        *COREGISTRATION_INPUTS,
        SAMPLE_RATE_MHZ,
        AI_MIN_V,
        AI_MAX_V,
        AI_CHANNELS,
    ]
    saves = [MASKS]
    emits = {"intensity": ImageOutput}
    runners = [Single(), Continuous()]

    def preflight(self, ctx: PreflightContext) -> list[str]:
        return run_beyond_limit(ctx.inputs)

    def run(self, ctx: RunContext) -> None:
        raster = dual_raster_for_run(ctx)
        for _ in count_off(ctx, ctx.inputs[NUM_FRAMES], "frame"):
            ctx.output("intensity", ImageOutput).add(raster.frame(), raster.channel_labels)
