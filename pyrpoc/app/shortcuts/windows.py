"""What the window shortcuts do: bring a panel forward or hide it, and step through the Mask
Editors."""

from __future__ import annotations

import PyQt6Ads as qtads

from pyrpoc.app.window import MainWindow, bring_forward
from pyrpoc.plugins.panels.mask_editor.panel import MaskEditorPanel


def in_front(dock: qtads.CDockWidget) -> bool:
    """Whether a dock shows as its area's current tab in the active window."""
    return not dock.isClosed() and dock.isCurrentTab() and dock.isActiveWindow()


def toggle_dock(dock: qtads.CDockWidget) -> None:
    """Bring a dock to the front, or hide it when it is already there."""
    if in_front(dock):
        dock.toggleView(False)
    else:
        bring_forward(dock)


def cycle_mask_editors(window: MainWindow) -> None:
    """Open a Mask Editor if there is none; otherwise show the next one alone, and after the last
    hide them all. Hidden editors keep their state."""
    key = MaskEditorPanel.registry_key
    editors = [panel for panel in window.panels if panel.registry_key == key]
    if not editors:
        window.add_panel_of_type(key)
        return
    shown = [panel for panel in editors if not window.panel_docks[panel].isClosed()]
    # One editor showing behind another window comes forward rather than hiding unseen.
    if len(shown) == 1 and not in_front(window.panel_docks[shown[0]]):
        bring_forward(window.panel_docks[shown[0]])
        return
    following = editors.index(shown[0]) + 1 if shown else 0
    for panel in shown:
        window.set_panel_shown(panel, False)
    if following < len(editors):
        window.set_panel_shown(editors[following], True)
