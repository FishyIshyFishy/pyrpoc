"""``SurveySink``: where a survey puts what it takes and what it finds."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol

import numpy as np

from pyrpoc.plugins.program_io.outputs import MosaicTile, SurveyEvent, SurveyFinding, SurveyTile

from ...analysis.stitching import Arrays
from ...interfaces.overview import Overview


class SurveySink(Protocol):
    """Told the grid before the first tile, each tile as it is taken, and at the end the overview
    and what the survey found; and told each event as it happens."""

    def log(self, event: SurveyEvent) -> None: ...

    def plan(self, tiles: tuple[MosaicTile, ...], um_per_px: float) -> None: ...

    def add_tile(self, frame: np.ndarray, channels: Sequence[str], taken: SurveyTile) -> None: ...

    def tiles(self) -> Arrays:
        """Every tile added so far, by the order it was added."""
        ...

    def finish(self, finding: SurveyFinding, overview: Overview) -> None: ...


class MosaicSink(Protocol):
    """Told the grid before the first tile, each tile as it is taken, and at the end the
    overview; and told each event as it happens."""

    def log(self, event: SurveyEvent) -> None: ...

    def plan(self, tiles: tuple[MosaicTile, ...], um_per_px: float) -> None: ...

    def add_tile(self, frame: np.ndarray, channels: Sequence[str]) -> None: ...

    def finish(self, overview: Overview) -> None: ...
