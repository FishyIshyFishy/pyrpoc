"""``ScannerCoregistrationOutput``: where a second scanner points relative to the first, as the
values to enter, how well they are known and the measurements they came from."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from pyrpoc.core.program_input import ParameterError
from pyrpoc.core.program_output import program_output_registry
from pyrpoc.core.recording import Recording
from pyrpoc.utils.file_formats.json_file import read_json

from .building_blocks.json_file import JsonFile

FORMAT = "pyrpoc-scanner-coregistration"
VERSION = 1


@dataclass(frozen=True)
class ScannerCoregistration:
    """The values to enter, by program input key, None where not measured; how well they are
    known; what each scanner measured; and the settings they were measured with."""

    parameters: dict[str, Any]
    quality: dict[str, float | None]
    measurements: dict[str, Any]
    taken_with: dict[str, Any]


# Not a ``GalvoCalibrationOutput``: earlier outputs are found by type, so the multisite programs
# would read this one as their calibration.
@program_output_registry.register("scanner_coregistration")
class ScannerCoregistrationOutput(JsonFile):
    """One coregistration, saved as ``<root>_<name>.json`` once it is measured."""

    def __init__(self, *, name: str, recording: Recording, root: Path | None):
        super().__init__(name=name, recording=recording, root=root)
        self.coregistration: ScannerCoregistration | None = None

    def set(self, coregistration: ScannerCoregistration) -> None:
        with self.lock:
            self.coregistration = coregistration
            self.save({"format": FORMAT, "version": VERSION, **asdict(coregistration)})
        self.changed()

    def take(self, raw: dict) -> None:
        self.coregistration = ScannerCoregistration(
            dict(raw["parameters"]),
            dict(raw["quality"]),
            dict(raw["measurements"]),
            dict(raw["taken_with"]),
        )


def read_parameters(path: Path) -> dict[str, Any]:
    """The values to enter that the coregistration file ``path`` holds, by program input key.
    Raises ``ParameterError`` if it is not one this version reads."""
    raw = read_json(path)
    if not isinstance(raw, dict) or raw.get("format") != FORMAT:
        raise ParameterError(f"{path.name} is not a scanner coregistration file")
    if raw.get("version") != VERSION:
        raise ParameterError(
            f"{path.name} is version {raw.get('version')} of the coregistration file; "
            f"this pyrpoc reads version {VERSION}"
        )
    parameters = raw.get("parameters")
    if not isinstance(parameters, dict):
        raise ParameterError(f"{path.name} holds no parameters")
    return parameters
