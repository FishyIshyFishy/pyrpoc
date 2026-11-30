"""Help > Shortcuts Guide: the keys as assigned now, and how to use and change them."""

from __future__ import annotations

from html import escape

from PyQt6.QtWidgets import QDialog, QTextBrowser, QVBoxLayout, QWidget

from .commands import COMMANDS
from .keymap import Keymap

HOW_TO = """
<h3>Changing the keys</h3>
<p>Open <b>Settings &gt; Keyboard Shortcuts...</b>, pick a key for each action and press OK.
Any of F1 to F12 can be used, and each key does one thing. <b>Restore Defaults</b> puts back
the keys pyrpoc starts with. Your keys are kept on this computer between launches.</p>

<h3>Where the keys work</h3>
<p>From any pyrpoc window, including a floating panel such as a Mask Editor. They do not work
while a dialog that waits for an answer is open.</p>

<h3>Hiding is not closing</h3>
<p>A Mask Editor hidden with its key keeps its masks and comes back exactly as it was. While
hidden, its entry in the <b>Panels</b> menu is unticked: ticking it shows the editor again.
Closing it with its tab's close button still removes it, as before.</p>

<h3>The checkpoint</h3>
<p>When pyrpoc opens it remembers the acquisition settings: the devices and their settings,
the program inputs, the save name and folder, and the selected program. If a misclick changes
one you did not mean to, <b>Revert to Checkpoint</b> puts them back, after asking, and the
devices reconnect. It never touches collected data (the Data Library and saved files), the
masks, the open windows or the layout, so a Mask Editor or a Z-axis Profile keeps its work.
Once the settings are how you want them, <b>Save Checkpoint</b> makes them the ones to go back
to. The checkpoint lasts until pyrpoc closes. Both are also in the <b>Settings</b> menu.</p>
"""


class ShortcutsGuide(QDialog):
    """A window beside the app, refreshed each time it is opened."""

    def __init__(self, parent: QWidget):
        super().__init__(parent)
        self.setWindowTitle("Keyboard Shortcuts Guide")
        self.resize(620, 640)
        self.text = QTextBrowser(self)
        layout = QVBoxLayout(self)
        layout.addWidget(self.text)

    def show_for(self, keymap: Keymap) -> None:
        self.text.setHtml(guide_html(keymap))
        self.show()
        self.raise_()
        self.activateWindow()


def guide_html(keymap: Keymap) -> str:
    rows = "".join(
        f"<tr><td><b>{keymap[command.id] or 'None'}</b></td>"
        f"<td>{escape(command.label)}</td><td>{escape(command.explains)}</td></tr>"
        for command in COMMANDS
    )
    return (
        "<h2>Keyboard shortcuts</h2>"
        "<p>Function keys jump between pyrpoc's windows and protect your setup.</p>"
        '<table cellpadding="4"><tr><th align="left">Key</th><th align="left">Action</th>'
        f'<th align="left">What it does</th></tr>{rows}</table>{HOW_TO}'
    )
