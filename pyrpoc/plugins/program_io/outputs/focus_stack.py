"""``FocusStackOutput``: the images a focus search took, each with where it was taken and how
sharp it was, and where the search settled."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from pyrpoc.core.program_output import program_output_registry
from pyrpoc.core.recording import Recording

from .image import ImageOutput


@dataclass(frozen=True)
class FocusStep:
    """One image of the search: its height, its sharpness, and the step that got there (0 for
    the start)."""

    z_um: float
    metric: float
    step_um: float


@dataclass(frozen=True)
class FocusResult:
    best_z_um: float
    best_metric: float
    # Still sharpening at the edge of the search range, so the focus may lie beyond it.
    at_edge: bool


@program_output_registry.register("focus_stack")
class FocusStackOutput(ImageOutput):
    """An ``ImageOutput`` whose image ``i`` was taken at ``steps[i]``. The search is kept after
    every step, so a search cut short still says where it went."""

    def __init__(self, *, name: str, recording: Recording):
        super().__init__(name=name, recording=recording)
        self.steps: list[FocusStep] = []
        self.result: FocusResult | None = None

    def add_step(self, step: FocusStep) -> None:
        with self.lock:
            self.steps.append(step)
            self.keep_facts()
        self.changed()

    def settle(self, result: FocusResult) -> None:
        with self.lock:
            self.result = result
            self.keep_facts()
        self.changed()

    def facts(self) -> dict[str, Any]:
        return {
            **super().facts(),
            "steps": [asdict(step) for step in self.steps],
            "result": None if self.result is None else asdict(self.result),
        }

    def take(self, facts: dict[str, Any]) -> None:
        super().take(facts)
        self.steps = [
            FocusStep(float(s["z_um"]), float(s["metric"]), float(s["step_um"]))
            for s in facts["steps"]
        ]
        result = facts["result"]
        if result is not None:
            self.result = FocusResult(
                float(result["best_z_um"]), float(result["best_metric"]), bool(result["at_edge"])
            )
