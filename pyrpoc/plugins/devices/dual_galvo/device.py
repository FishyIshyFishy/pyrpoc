"""Two scanner pairs on the DAQ's card, ``backed_by`` the DAQ: the primary, and a secondary
described relative to it."""

# Not a ``Galvo`` subclass: devices are bound by ``isinstance``, so a subclass would be handed to
# the single-galvo programs.

from __future__ import annotations

from dataclasses import dataclass

from pyrpoc.core.device import Device, DeviceConfig, DeviceError, device_registry
from pyrpoc.utils.value_rules import int_field

from ..daq.device import DAQ


@dataclass
class DualGalvoConfig(DeviceConfig):
    primary_fast_ao: int = int_field(
        "Primary Fast AO",
        0,
        minimum=0,
        maximum=31,
        tooltip="Analog output channel for the primary's fast galvo",
    )
    primary_slow_ao: int = int_field(
        "Primary Slow AO",
        1,
        minimum=0,
        maximum=31,
        tooltip="Analog output channel for the primary's slow galvo",
    )
    secondary_fast_ao: int = int_field(
        "Secondary Fast AO",
        2,
        minimum=0,
        maximum=31,
        tooltip="Analog output channel for the secondary's fast galvo",
    )
    secondary_slow_ao: int = int_field(
        "Secondary Slow AO",
        3,
        minimum=0,
        maximum=31,
        tooltip="Analog output channel for the secondary's slow galvo",
    )


@device_registry.register("dual_galvo")
class DualGalvo(Device):
    display_name = "Dual Galvo"
    backed_by = DAQ
    config_cls = DualGalvoConfig

    config: DualGalvoConfig

    def ao_channels(self, primary: bool, secondary: bool) -> tuple[int, ...]:
        """The ``(fast, slow)`` AO channels of the scanners asked for, primary first. Raises
        ``DeviceError`` if two settings name the same channel."""
        c = self.config
        both = (c.primary_fast_ao, c.primary_slow_ao, c.secondary_fast_ao, c.secondary_slow_ao)
        if len(set(both)) < len(both):
            raise DeviceError(
                "the Dual Galvo's settings name the same AO channel twice: "
                + ", ".join(f"ao{index}" for index in both)
            )
        return (both[:2] if primary else ()) + (both[2:] if secondary else ())
