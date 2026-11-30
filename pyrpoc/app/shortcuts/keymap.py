"""Which function key each command has, and the file that keeps them between launches."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

from pyrpoc.app.session.file import default_session_path

from .commands import COMMANDS

log = logging.getLogger(__name__)

FUNCTION_KEYS = tuple(f"F{number}" for number in range(1, 13))

# Command id to key; None leaves a command without one.
Keymap = dict[str, str | None]


def default_keymap() -> Keymap:
    return {command.id: command.default_key for command in COMMANDS}


def shortcuts_path() -> Path:
    """Beside the session file, so a reset session keeps the keys."""
    return default_session_path().parent / "shortcuts.json"


def load_keymap(path: Path) -> Keymap:
    """The saved keys, or the defaults when there is no readable file."""
    if not path.exists():
        return default_keymap()
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        log.warning("could not read the shortcuts in %s; using the defaults", path, exc_info=True)
        return default_keymap()
    return decode_keymap(raw)


def decode_keymap(raw: Any) -> Keymap:
    """Keys from saved JSON. A command the file does not name, or names with a key that is not a
    free function key, gets its default if that is still free."""
    saved = raw.get("keys") if isinstance(raw, dict) else None
    saved = saved if isinstance(saved, dict) else {}
    keymap: Keymap = {}
    for command in COMMANDS:
        value = saved.get(command.id, command.default_key)
        if value is not None and (value not in FUNCTION_KEYS or value in keymap.values()):
            value = command.default_key
        keymap[command.id] = None if value in keymap.values() else value
    return keymap


def save_keymap(path: Path, keymap: Keymap) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"keys": keymap}, indent=2), encoding="utf-8")
