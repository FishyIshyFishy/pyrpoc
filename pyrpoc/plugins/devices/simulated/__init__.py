"""Simulated devices, which acquire from the simulated dish in ``utils/simulation``, and a
simulated ZWO camera with its own sample. Only ``pyrpoc --simulated`` imports this package, and
importing it registers them."""

from __future__ import annotations

from .dish import SimulatedDish
from .panel import SimulatedDishPanel, SimulatedZwoCameraPanel
from .scanner import SimulatedScanner
from .zwo_camera import SimulatedZwoCamera

__all__ = [
    "SimulatedDish",
    "SimulatedDishPanel",
    "SimulatedScanner",
    "SimulatedZwoCamera",
    "SimulatedZwoCameraPanel",
]
