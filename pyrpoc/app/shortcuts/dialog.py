"""Settings > Keyboard Shortcuts: giving each command a function key."""

from __future__ import annotations

from PyQt6.QtWidgets import (
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QLabel,
    QVBoxLayout,
    QWidget,
)

from .commands import COMMANDS
from .keymap import FUNCTION_KEYS, Keymap, default_keymap


class ShortcutsDialog(QDialog):
    """One key picker per command; a key given to one command is taken from any other."""

    def __init__(self, parent: QWidget, keymap: Keymap):
        super().__init__(parent)
        self.setWindowTitle("Keyboard Shortcuts")
        intro = QLabel(
            "Pick a function key for each action. A key does one thing, so giving it to a "
            "second action takes it from the first. Help > Shortcuts Guide explains each action.",
            self,
        )
        intro.setWordWrap(True)
        self.boxes: dict[str, QComboBox] = {}
        form = self.build_form()
        self.note = QLabel("", self)

        layout = QVBoxLayout(self)
        layout.addWidget(intro)
        layout.addLayout(form)
        layout.addWidget(self.note)
        layout.addWidget(self.build_buttons())
        self.show_keymap(keymap)

    def build_form(self) -> QFormLayout:
        form = QFormLayout()
        for command in COMMANDS:
            box = QComboBox(self)
            box.addItem("None", None)
            for key in FUNCTION_KEYS:
                box.addItem(key, key)
            box.setToolTip(command.explains)
            box.currentIndexChanged.connect(lambda _index, cid=command.id: self.on_changed(cid))
            self.boxes[command.id] = box
            form.addRow(command.label, box)
        return form

    def build_buttons(self) -> QDialogButtonBox:
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok
            | QDialogButtonBox.StandardButton.Cancel
            | QDialogButtonBox.StandardButton.RestoreDefaults,
            self,
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        defaults = buttons.button(QDialogButtonBox.StandardButton.RestoreDefaults)
        if defaults is not None:
            defaults.clicked.connect(lambda: self.show_keymap(default_keymap()))
        return buttons

    def show_keymap(self, keymap: Keymap) -> None:
        for command_id, box in self.boxes.items():
            key = keymap[command_id]
            # Set quietly, since a half-applied keymap can hold a key twice for a moment.
            box.blockSignals(True)
            box.setCurrentIndex(0 if key is None else FUNCTION_KEYS.index(key) + 1)
            box.blockSignals(False)
        self.note.clear()

    def on_changed(self, changed_id: str) -> None:
        """Take the key just picked from whichever other command had it."""
        key = self.boxes[changed_id].currentData()
        self.note.clear()
        if key is None:
            return
        for command in COMMANDS:
            box = self.boxes[command.id]
            if command.id != changed_id and box.currentData() == key:
                box.blockSignals(True)
                box.setCurrentIndex(0)
                box.blockSignals(False)
                self.note.setText(f"{key} was taken from {command.label}, which now has none.")

    def keymap(self) -> Keymap:
        return {command_id: box.currentData() for command_id, box in self.boxes.items()}
