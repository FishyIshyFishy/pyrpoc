"""``GalvoCalibrationOutput``: how far the beam moves per volt on each axis, and the moves it was
measured from."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from pyrpoc.core.program_output import program_output_registry
from pyrpoc.core.recording import Recording

from .building_blocks.facts import FactsOutput


@dataclass(frozen=True)
class CalibrationPoint:
    """One measured move: the axis, how far the stage moved, and how far the image moved
    in volts."""

    axis: str
    move_um: float
    shift_volts: float


@dataclass(frozen=True)
class GalvoCalibration:
    """µm per volt on each axis, signed so that a stage position plus volts times this is the
    dish position the beam is on, how well the fit held, and the channel it was measured on."""

    um_per_volt_x: float
    um_per_volt_y: float
    residual_um_x: float
    residual_um_y: float
    channel: str
    points: tuple[CalibrationPoint, ...]


@program_output_registry.register("galvo_calibration")
class GalvoCalibrationOutput(FactsOutput):
    """One calibration, kept once it is measured."""

    def __init__(self, *, name: str, recording: Recording):
        super().__init__(name=name, recording=recording)
        self.calibration: GalvoCalibration | None = None

    def set(self, calibration: GalvoCalibration) -> None:
        with self.lock:
            self.calibration = calibration
            self.keep_facts()
        self.changed()

    def measured(self) -> GalvoCalibration:
        """The calibration, which a finished calibration run always holds."""
        if self.calibration is None:
            raise ValueError(f"{self.name} holds no calibration: its run did not finish")
        return self.calibration

    def facts(self) -> dict[str, Any]:
        return asdict(self.measured())

    def take(self, facts: dict[str, Any]) -> None:
        points = tuple(
            CalibrationPoint(str(p["axis"]), float(p["move_um"]), float(p["shift_volts"]))
            for p in facts["points"]
        )
        self.calibration = GalvoCalibration(
            float(facts["um_per_volt_x"]),
            float(facts["um_per_volt_y"]),
            float(facts["residual_um_x"]),
            float(facts["residual_um_y"]),
            str(facts["channel"]),
            points,
        )
