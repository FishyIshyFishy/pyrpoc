"""Autofocus: scan one region at each z, score it by Tenengrad, and climb the Prior's focus
drive to the sharpest z."""

# Each region frame is added as it is taken, so the climb can be watched.

from __future__ import annotations

import time
from collections.abc import Callable

from pyrpoc.core.program import (
    Cancelled,
    Program,
    RunContext,
    program_registry,
)
from pyrpoc.plugins.devices import DAQ, DaqError, Galvo, PriorError, PriorStage
from pyrpoc.plugins.program_io.inputs import (
    AI_CHANNELS,
    AI_MAX_V,
    AI_MIN_V,
    CENTER_REGION_FRACTION,
    FOCUS_FINAL_STEP_UM,
    FOCUS_INITIAL_STEP_UM,
    FOCUS_SEARCH_RANGE_UM,
    MASKS,
    SAMPLE_RATE_MHZ,
)
from pyrpoc.plugins.program_io.outputs import FocusResult, FocusStackOutput, FocusStep
from pyrpoc.plugins.programs.building_blocks.settings import SCAN_GEOMETRY_INPUTS, FocusSearch

from ..building_blocks.focus.climb import ClimbResult, ClimbStep, climb
from ..building_blocks.focus.tenengrad import tenengrad
from ..building_blocks.runners import Single
from .roi_scan import RoiRaster


def move_z(stage: PriorStage, z_um: float, sleep: Callable[[float], None]) -> None:
    stage.move_z_to(z_um)
    stage.wait_until_stopped("z", sleep)


def return_to_start(stage: PriorStage, start_z_um: float) -> None:
    """Stop and go back to where the run started."""
    # Waits with ``time.sleep``: the run is already stopped, so ``ctx.sleep`` would raise at once.
    stage.stop_smoothly()
    stage.wait_until_stopped("z", time.sleep)
    move_z(stage, start_z_um, time.sleep)


class FocusRun:
    """One climb's measurements and what it records of them."""

    def __init__(self, ctx: RunContext, stage: PriorStage, raster: RoiRaster):
        self.ctx = ctx
        self.stage = stage
        self.raster = raster
        self.search = ctx.output("intensity", FocusStackOutput)

    def measure(self, z_um: float) -> float:
        self.ctx.check_cancel()
        move_z(self.stage, z_um, self.ctx.sleep)
        frame = self.raster.frame()
        self.search.add(frame, self.raster.channel_labels)
        return tenengrad(frame, self.raster.weights)

    def report(self, step: ClimbStep) -> None:
        self.search.add_step(FocusStep(step.z_um, step.metric, step.step_um))
        self.ctx.status(
            f"z {step.z_um:.2f} µm · tenengrad {step.metric:.4g} · step {step.step_um:g} µm"
        )

    def finish(self, result: ClimbResult) -> None:
        self.search.settle(FocusResult(result.best_z_um, result.best_metric, result.at_edge))
        move_z(self.stage, result.best_z_um, self.ctx.sleep)
        if result.at_edge:
            self.ctx.status(
                f"stopped at the search range's edge, z {result.best_z_um:.2f} µm: "
                "the focus may lie beyond it"
            )
        else:
            self.ctx.status(f"focused at z {result.best_z_um:.2f} µm")


@program_registry.register("autofocus")
class Autofocus(Program):
    display_name = "Autofocus"
    group = "Confocal Fluorescence"
    order = 13
    devices = [Galvo, DAQ, PriorStage]
    inputs = [
        *SCAN_GEOMETRY_INPUTS,
        SAMPLE_RATE_MHZ,
        AI_MIN_V,
        AI_MAX_V,
        AI_CHANNELS,
        MASKS,
        CENTER_REGION_FRACTION,
        FOCUS_SEARCH_RANGE_UM,
        FOCUS_INITIAL_STEP_UM,
        FOCUS_FINAL_STEP_UM,
    ]
    # MASKS has no row: masks are drawn and edited in a Mask Editor.
    cards = {
        "Scan": SCAN_GEOMETRY_INPUTS,
        "DAQ": (SAMPLE_RATE_MHZ, AI_MIN_V, AI_MAX_V, AI_CHANNELS),
        "Region": (CENTER_REGION_FRACTION,),
        "Focus Search": (
            FOCUS_SEARCH_RANGE_UM,
            FOCUS_INITIAL_STEP_UM,
            FOCUS_FINAL_STEP_UM,
        ),
    }
    # The region scanned and the search, as the run began.
    fixed = [
        *SCAN_GEOMETRY_INPUTS,
        SAMPLE_RATE_MHZ,
        AI_MIN_V,
        AI_MAX_V,
        AI_CHANNELS,
        MASKS,
        CENTER_REGION_FRACTION,
        FOCUS_SEARCH_RANGE_UM,
        FOCUS_INITIAL_STEP_UM,
        FOCUS_FINAL_STEP_UM,
    ]
    saves = [MASKS]
    emits = {"intensity": FocusStackOutput}
    # Once only: each start is one complete search.
    runners = [Single()]

    def run(self, ctx: RunContext) -> None:
        stage = ctx.devices[PriorStage]
        raster = RoiRaster.for_run(ctx)
        start_z_um = stage.z_position()
        focus = FocusRun(ctx, stage, raster)
        try:
            result = climb(
                focus.measure, focus.report, start_z_um, FocusSearch.from_inputs(ctx.inputs)
            )
            focus.finish(result)
        except (Cancelled, DaqError, PriorError):
            return_to_start(stage, start_z_um)
            raise
