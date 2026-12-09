"""The name of the calibration file a scanner coregistration was loaded from, with an editor
whose Load button fills the coregistration's inputs from such a file."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from PyQt6.QtCore import pyqtSignal
from PyQt6.QtWidgets import QFileDialog, QHBoxLayout, QLabel, QMessageBox, QPushButton, QWidget

from pyrpoc.core.program_input import Field, ParameterError, ProgramInput
from pyrpoc.plugins.program_io.outputs import read_parameters
from pyrpoc.utils.widgets.editors import Editor, FieldValues, editor_for


@dataclass(frozen=True)
class CoregistrationFileField(Field):
    """The rules for a calibration file's name: a string, empty before any file is loaded."""

    # The inputs a loaded file fills, each from the value under its own key.
    targets: tuple[ProgramInput[Any], ...] = field(kw_only=True)

    def coerce(self, value: Any) -> str:
        if not isinstance(value, str):
            raise ParameterError(f"{self.label}: expected a file name")
        return value


def loaded_values(targets: tuple[ProgramInput[Any], ...], path: Path) -> dict[str, Any]:
    """Each target's value in the file at ``path``, checked by its rules, skipping those the
    file leaves unmeasured. Raises ``ParameterError`` if any is missing or refused."""
    parameters = read_parameters(path)
    values: dict[str, Any] = {}
    for target in targets:
        if target.key not in parameters:
            raise ParameterError(f"{path.name} has no {target.key}")
        if parameters[target.key] is not None:
            values[target.key] = target.rule.coerce(parameters[target.key])
    return values


class CoregistrationLoader(QWidget):
    """A Load button and the name of the file last loaded."""

    changed = pyqtSignal()

    def __init__(self, spec: CoregistrationFileField, values: FieldValues, parent: QWidget):
        super().__init__(parent)
        self.spec = spec
        self.values = values
        self.name = ""
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        load = QPushButton("Load…", self)
        self.label = QLabel("none", self)
        layout.addWidget(load)
        layout.addWidget(self.label, 1)
        load.clicked.connect(self.load)

    def value(self) -> str:
        return self.name

    def set_value(self, name: str) -> None:
        self.name = name
        self.label.setText(name or "none")

    def summary(self) -> str:
        return self.name or "-"

    def load(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Load Calibration", "", "Coregistration (*.json);;All Files (*)"
        )
        if not path:
            return
        # A file boundary: a missing, unreadable or foreign file, or values its inputs refuse.
        try:
            values = loaded_values(self.spec.targets, Path(path))
        except (OSError, ValueError, ParameterError) as exc:
            QMessageBox.critical(self, "Load Failed", f"Could not load {path}: {exc}")
            return
        for key, value in values.items():
            self.values.set(key, value)
        self.set_value(Path(path).name)
        self.changed.emit()


@editor_for(CoregistrationFileField)
def coregistration_file_editor(
    spec: CoregistrationFileField, parent: QWidget, values: FieldValues
) -> Editor:
    loader = CoregistrationLoader(spec, values, parent)
    return Editor(
        loader,
        get=loader.value,
        set=loader.set_value,
        connect=lambda cb: loader.changed.connect(cb),
        summary=loader.summary,
        spec=spec,
        wide=True,
    )
