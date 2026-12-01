"""``SurveyOutput``: a mosaic whose tiles were focused where they held content, with the focus
plane, how fast things moved, and where stitching placed each tile."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from pyrpoc.core.program_output import program_output_registry
from pyrpoc.core.recording import Recording

from .mosaic import MosaicOutput, Placement


@dataclass(frozen=True)
class FocusPlane:
    """Focus as a plane over stage position, ``z = z0 + tilt_x * x + tilt_y * y`` in µm, the
    spread of the points it was fitted to about it, and how many there were."""

    z0_um: float
    tilt_x: float
    tilt_y: float
    residual_um: float
    points: int

    def z_at(self, x_um: float, y_um: float) -> float:
        return self.z0_um + self.tilt_x * x_um + self.tilt_y * y_um


@dataclass(frozen=True)
class FocusDrift:
    """How fast focus drifted over a survey, in µm per minute, and its standard error."""

    um_per_min: float
    error_um_per_min: float


@dataclass(frozen=True)
class MotionRate:
    """How fast what was imaged moved, in µm per minute: the median over every feature
    followed, the spread about it, and how many there were."""

    um_per_min: float
    spread_um_per_min: float
    samples: int


@dataclass(frozen=True)
class SurveyTile:
    """How one tile was taken: the z, when on the instrument's clock, and whether it held
    content (and so was focused)."""

    z_um: float
    time_s: float
    content: bool


@dataclass(frozen=True)
class SurveyFinding:
    """What the whole survey found: the focus plane, as it stood when the last tile was taken,
    and how fast focus drifted (None if not measured), how fast things move (None with nothing
    to follow), and the dish position stitching gave each tile's top-left pixel."""

    focus: FocusPlane
    drift: FocusDrift | None
    motion: MotionRate | None
    placed: tuple[tuple[float, float], ...]


@program_output_registry.register("survey")
class SurveyOutput(MosaicOutput):
    """A ``MosaicOutput`` with how each tile was taken and, once finished, what the survey
    found. How the tiles were taken is kept after every tile."""

    def __init__(self, *, name: str, recording: Recording):
        super().__init__(name=name, recording=recording)
        self.taken: list[SurveyTile] = []
        self.finding: SurveyFinding | None = None

    def add_tile(self, array: np.ndarray, channels: Sequence[str], taken: SurveyTile) -> None:
        with self.lock:
            self.taken.append(taken)
            self.put(array, channels)
            self.keep_facts()
        self.changed()

    def finish(self, finding: SurveyFinding, overview: np.ndarray, placement: Placement) -> None:
        """Take what the survey found, and its ``(C, H, W)`` overview lying at ``placement``."""
        with self.lock:
            self.finding = finding
        self.stitched(overview, placement)

    def found(self) -> SurveyFinding:
        """What the survey found, which a finished survey always holds."""
        if self.finding is None:
            raise ValueError(f"{self.name} was not finished, so it found nothing to start from")
        return self.finding

    def facts(self) -> dict[str, Any]:
        return {
            **super().facts(),
            "taken": [asdict(each) for each in self.taken],
            "finding": None if self.finding is None else asdict(self.finding),
        }

    def take(self, facts: dict[str, Any]) -> None:
        super().take(facts)
        self.taken = [
            SurveyTile(float(t["z_um"]), float(t["time_s"]), bool(t["content"]))
            for t in facts["taken"]
        ]
        finding = facts["finding"]
        self.finding = None if finding is None else finding_from(finding)


def finding_from(raw: dict[str, Any]) -> SurveyFinding:
    motion = raw["motion"]
    drift = raw["drift"]
    return SurveyFinding(
        FocusPlane(**raw["focus"]),
        None if drift is None else FocusDrift(**drift),
        None if motion is None else MotionRate(**motion),
        tuple((float(left), float(top)) for left, top in raw["placed"]),
    )
