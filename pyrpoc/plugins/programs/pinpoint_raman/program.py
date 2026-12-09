"""Pinpoint Raman: park the galvos at one point, typed or picked off an image,
and read a spectrum there."""

from __future__ import annotations

from pyrpoc.core.program import Program, RunContext, program_registry
from pyrpoc.plugins.devices import DAQ, AndorCCD, Galvo
from pyrpoc.plugins.program_io.inputs import CCD_EXPOSURE_S, CCD_FRAMES_TO_AVERAGE, GALVO_TARGET
from pyrpoc.plugins.program_io.outputs import SpectrumOutput
from pyrpoc.plugins.programs.building_blocks.functions.ccd_read import spectrum_readout

from ..building_blocks.functions.ccd_read import take_spectrum
from ..building_blocks.functions.daq_tasks import galvo_channels
from ..building_blocks.functions.galvo_park import aim_at_pixel, park_galvos
from ..building_blocks.runners import ArmAndRun, Continuous, Single


@program_registry.register("pinpoint_raman")
class PinpointRaman(Program):
    display_name = "Pinpoint + spectral readout"
    group = "Raman"
    order = 20
    devices = [Galvo, AndorCCD]
    inputs = [GALVO_TARGET, CCD_EXPOSURE_S, CCD_FRAMES_TO_AVERAGE]
    cards = {
        "Point": (GALVO_TARGET,),
        "CCD Readout": (
            CCD_EXPOSURE_S,
            CCD_FRAMES_TO_AVERAGE,
        ),
    }
    emits = {"spectrum": SpectrumOutput}
    runners = [
        Single(),
        Continuous(),
        ArmAndRun(
            aim_at_pixel,
            label="Acquire at point…",
            icon=None,
            tooltip="Arm, then click a pixel to read a spectrum there",
        ),
    ]

    def run(self, ctx: RunContext) -> None:
        point = ctx.inputs[GALVO_TARGET]
        readout = spectrum_readout(ctx.inputs)

        ctx.status(f"parking at {point.fast_v:.3f} / {point.slow_v:.3f} V")
        # The DAQ is bound though ``devices`` does not name it: claims follow
        # ``backed_by``, and the mirrors are voltages on the card.
        park_galvos(
            ctx.devices[DAQ], galvo_channels(ctx.devices[Galvo]), (point.fast_v, point.slow_v)
        )
        take_spectrum(ctx, ctx.devices[AndorCCD], readout, "spectrum")
