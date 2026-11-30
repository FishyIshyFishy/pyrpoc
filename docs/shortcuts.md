# Keyboard shortcuts

Function keys (F1 to F12) move between pyrpoc's windows and protect the setup from misclicks. Users assign the keys themselves; pyrpoc starts with the defaults below.

## For users

| Default key | Action | What it does |
|---|---|---|
| F1 | Shortcuts Guide | Opens the guide, listing the keys as they are assigned now. |
| F2 | Acquisition Panel | Brings the Acquisition panel to the front. Pressed again while it is in front, hides it. |
| F3 | Devices Panel | The same, for the Devices panel. |
| F4 | Data Library | The same, for the Data Library. |
| F5 | Mask Editor | Opens a Mask Editor if there is none. Otherwise each press shows the next open editor, and after the last one it hides them all. |
| F6 | Z-axis Profiles | Opens a Z-axis Profile if there is none. Otherwise shows all of them together, or hides them all when they are already showing. See `pyrpoc/plugins/panels/z_profile/README.md`. |
| F9 | Save Checkpoint | Makes the setup as it is now the one to go back to. |
| F12 | Revert to Checkpoint | After asking, puts the acquisition settings back as they were at the checkpoint. Collected data, masks, open windows and layout are not touched. Not while a run is going. |

- **Changing the keys:** Settings > Keyboard Shortcuts... Each key does one thing, so giving a key to a second action takes it from the first (the dialog says so). Restore Defaults puts back the table above. The keys are kept between launches in `%APPDATA%\pyrpoc\shortcuts.json`, beside `session.json`.
- **The guide:** Help > Shortcuts Guide (F1) shows the same table with the keys as they are assigned now, and how to use them.
- **Where they work:** in any pyrpoc window, including floating panels. They do not work while a dialog that waits for an answer is open.
- **Hiding is not closing:** a Mask Editor hidden with its key keeps its masks and comes back as it was, like a minimized window. While it is hidden its entry in the Panels menu is unticked, and ticking it shows the editor again. The tab's close button and unticking a showing editor still remove it, as before.
- **Mask Editor with several open** (for example mosaic imaging): presses go hidden > editor 1 > editor 2 > ... > all hidden. To open another editor, use the Displays menu as before. If one editor is showing but behind another window, the first press brings it forward instead of hiding it.
- **The checkpoint:** taken when pyrpoc opens, after the saved session is restored. It holds the acquisition settings: the devices and their settings, the program inputs (except the masks), the save name and folder, and the selected program. Revert to Checkpoint (F12, or the Settings menu, which shows when it was taken) asks first, puts those back and reconnects the devices. It does not touch collected data (the Data Library and saved files), the masks, the open windows or the layout, so Mask Editors and Z-axis Profiles keep their work. A device's own panel, if it was open, reopens in its default place. Save Checkpoint (F9) replaces it. The checkpoint lives in memory only and is gone when pyrpoc closes.

## For developers

The shortcuts live in `app/`, the composition root. The engine did not change. The one plugin added is the Z-axis Profile panel (`plugins/panels/z_profile/`, see its README), which F6 opens. It is a new panel and changes no existing one.

### New files
- `app/shortcuts/commands.py`: `COMMANDS`, the actions a key can have, with id, label, explanation and default key. The id is saved in `shortcuts.json`, so renaming one forgets the key a user gave it.
- `app/shortcuts/keymap.py`: the command-to-key map, and loading and saving `shortcuts.json`. A missing or unreadable file gives the defaults. A bad or repeated key falls back to the command's default if that key is free, otherwise to none.
- `app/shortcuts/windows.py`: what the window keys do. `toggle_dock` brings a dock forward or hides it; `cycle_mask_editors` steps through the Mask Editors; `toggle_z_profiles` shows or hides all Z-axis Profiles together; `panels_of_type` is shared by the last two.
- `plugins/panels/z_profile/` (added later, with F6): the Z-axis Profile panel. Registered by one import line in `plugins/panels/__init__.py`, like every other panel. It reads the Mask Editor's masks through the `MASKS` program input, never by importing the Mask Editor.
- `app/shortcuts/controller.py`: `Shortcuts`, which makes one `QAction` per command with `ApplicationShortcut` context, so keys work from floating docks. It fills the Settings and Help menus, and handles saving and reverting the checkpoint (asks first, refuses during a live run, reconnects devices after).
- `app/shortcuts/dialog.py`: Settings > Keyboard Shortcuts.
- `app/shortcuts/guide.py`: Help > Shortcuts Guide.
- `app/session/checkpoint.py`: `Checkpoint`, the captured `WorkingState` and the Acquisition panel's selected program, held in memory. `KEPT_INPUTS` (the masks) is left alone by a revert.
- `app/session/reconnect.py`: `connect_saved_devices`, moved unchanged from `main.py` so a revert can reconnect devices the same way launch does.

### Changed files
- `app/window.py`:
  - `set_panel_shown` hides an added panel without deleting it. ADS emits `closed` when a dock is hidden, and that deletes an added panel, so a new `hiding_panel` guard joins `restoring_layout` and `shutting_down` in `discard_panel`.
  - `sync_panel_action` keeps a panel's Panels-menu tick matching whether it shows, including after a layout restore.
  - `on_panel_toggled`: re-ticking a hidden panel now shows it; unticking still deletes it.
  - New module function `bring_forward(dock)`.
- `app/menubar.py`: empty `settings_menu` ("Settings") and `help_menu` ("Help") after Style, filled by `Shortcuts`.
- `app/session/autosave.py`: the suspend-then-save-once around `restore()` is now `change_quietly(change)`, which the checkpoint reuses. Behaviour unchanged.
- `app/session/restore.py`: new `apply_settings` (devices, program inputs, save target; panels and layout untouched) and `restore_inputs`, which sets inputs one by one through `ProgramInputsStore.set` so open panels hear of them. `clear()` and `load_dict()` tell no one, which is fine at launch but not with panels open. `apply()` is unchanged.
- `main.py`: builds `Shortcuts(window, Checkpoint(autosave), shortcuts_path())` right after `autosave.restore()`, and imports `connect_saved_devices` from its new home.

### Adding a command
1. Add a `Command` to `COMMANDS` in `commands.py`, with a free default key or `None`.
2. Add what it does to `Shortcuts.command_runs` in `controller.py`, under the same id.

The dialog, the guide and the saved file pick it up from `COMMANDS`.

### Checks
`ruff check`, `ruff format`, `pyright` (0 errors on the touched files) and `lint-imports` (17 contracts kept) all pass. The Z-axis Profile was checked headless on frames with known values: mask, scaled-mask and control means, live frames being added, channel and region ticks, lasso regions added and removed, the CSV and PNG export, and F6 showing and hiding two windows together. The rest of the behaviour was also checked headless (`QT_QPA_PLATFORM=offscreen`): the Mask Editor cycle with one and two editors, hiding without deleting, re-ticking and unticking in the Panels menu, toggling the fixed docks, revert (including refusing during a run), hidden panels staying hidden across a relaunch, key map decoding, and the dialog taking a key from another command.

### Notes for review
- Hiding an added panel by shortcut needed a `hiding_panel` guard in `MainWindow.discard_panel`, because ADS emits `closed` on hide. Re-ticking a hidden panel in the Panels menu now shows it again.
- `connect_saved_devices` moved from `main.py` to `app/session/reconnect.py` so a revert can reconnect devices.
- `app/shortcuts` is not named in the "Inside app" import contract. It sits above `session` and `window`.
- The checkpoint holds acquisition settings only (devices, program inputs except `MASKS`, save target, selected program), not panels or layout. Its revert sets inputs one by one through `ProgramInputsStore.set` (`app/session/restore.py: restore_inputs`), because `clear()`/`load_dict()` notify no one and the panels stay open.
