"""The actions a function key can be given."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Command:
    """One action a key can trigger, with the key it starts on."""

    # Saved in shortcuts.json, so renaming one forgets the key a user gave it.
    id: str
    label: str
    explains: str
    default_key: str | None


COMMANDS = (
    Command(
        "open_guide",
        "Shortcuts Guide",
        "Opens this guide, listing the keys as they are assigned now.",
        "F1",
    ),
    Command(
        "show_acquisition",
        "Acquisition Panel",
        "Brings the Acquisition panel to the front. Pressed again while it is in front, hides it.",
        "F2",
    ),
    Command(
        "show_devices",
        "Devices Panel",
        "Brings the Devices panel to the front. Pressed again while it is in front, hides it.",
        "F3",
    ),
    Command(
        "show_data_library",
        "Data Library",
        "Brings the Data Library to the front. Pressed again while it is in front, hides it.",
        "F4",
    ),
    Command(
        "mask_editor",
        "Mask Editor",
        "Opens a Mask Editor if there is none. Otherwise shows and hides the open ones in turn: "
        "each press shows the next one, and after the last one it hides them all. Hiding keeps "
        "the editor and its masks, like minimizing a window.",
        "F5",
    ),
    Command(
        "z_profiles",
        "Z-axis Profiles",
        "Opens a Z-axis Profile if there is none. Otherwise shows all of them together, or hides "
        "them all when they are already showing. Hiding keeps each window and its regions.",
        "F6",
    ),
    Command(
        "save_checkpoint",
        "Save Checkpoint",
        "Replaces the checkpoint with the acquisition settings as they are now.",
        "F9",
    ),
    Command(
        "revert_checkpoint",
        "Revert to Checkpoint",
        "After asking, puts the acquisition settings back as they were at the checkpoint: the "
        "devices and their settings, the program inputs, the save name and folder, and the "
        "selected program. Collected data, masks, open windows and the layout are not touched. "
        "Not while a run is going.",
        "F12",
    ),
)
