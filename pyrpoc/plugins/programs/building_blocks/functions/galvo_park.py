"""Parking the galvos at one point, typed or picked off an image."""

from __future__ import annotations

import nidaqmx as nx
import nidaqmx.errors

from pyrpoc.core.program_input import ProgramInputs
from pyrpoc.plugins.devices import DAQ, DaqError
from pyrpoc.plugins.program_io.inputs import GALVO_TARGET, PixelPick, Point

from ..settings import ScanGeometry
from .daq_tasks import add_ao_channels


def park_galvos(daq: DAQ, ao_channels: tuple[int, ...], volts: tuple[float, ...]) -> None:
    """Move ``ao_channels`` to ``volts``, one each, and leave them there."""
    # An un-clocked task, so the write is one on-demand sample per channel. Closing the task frees
    # the AO channels for the next scan; the card holds its last written voltage, so the mirrors
    # stay parked after the run ends.
    try:
        with nx.Task() as task:
            add_ao_channels(task, daq.config.device_name, ao_channels)
            # One sample per channel, so write() auto-starts.
            task.write(list(volts))
    except nidaqmx.errors.Error as exc:
        raise DaqError(f"could not park the galvos: {exc}") from exc


def point_at(pick: PixelPick) -> Point:
    """The position the picked pixel was measured at."""
    # From the clicked image's inputs, not the current ones, which may have been edited
    # since the image was taken.
    scan = ScanGeometry.from_parameters(pick.parameters, pick.source_label)
    fast_v, slow_v = scan.voltage_at(pick.x, pick.y)
    return Point(fast_v, slow_v, pick.source_label, pick.x, pick.y)


def aim_at_pixel(pick: PixelPick, inputs: ProgramInputs) -> None:
    """Point the galvos at the picked pixel: its volts become the target."""
    inputs.set(GALVO_TARGET.key, point_at(pick))
