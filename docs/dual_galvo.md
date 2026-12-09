# Dual galvo: one instrument, three programs, automatic coregistration

## How to use this document

This is a complete brief for implementing the feature with no other context. Before writing code, read `.claude/CLAUDE.md` (layering, checks, code style) and `pyrpoc/core/README.md` (what a program, input, output, run and recording are). Rules that matter most here:

- No pytest and no tests in the repo, by design. Verify with the checks, scratch scripts kept outside the repo, and the app.
- Never silence a check or use `cast`. Validate only at boundaries.
- Do not change `core/` or `engine/`. This design needs neither.
- Do not write to `docs/todo.md`.

All paths below are under `pyrpoc/` unless they start with `docs/` or `.claude/`. Work on branch `feat/dual-galvo-1209`, which starts identical to `main`.

## Context

The rig has two galvo scanner pairs on one NI DAQ card. The **primary** scans visible light and images epi-fluorescence (detector on ai0). The **secondary** scans IR and images transmission on a germanium detector (ai7). The two images show the same sample with different contrast, so they cannot be compared pixel for pixel without processing.

Two earlier attempts (closed PR #71 on `feat/dual-galvo-real`, and a later uncommitted port) modelled this as two `Galvo` instances picked per role. That needed changes to core, engine and session, and knew only a volt offset between the scanners. Both were dropped.

This design is one `DualGalvo` device. The secondary is described relative to the primary by nine "Scanner Coregistration" parameters. A calibration program measures them and writes a readable file. An imaging program and a pinpoint program use them and never require the file.

Decisions already made with the user:
- One combined device, not multiple instruments chosen per role.
- The rig has a motorised XY stage (Prior), so calibration measures each scanner against known stage moves.
- The coregistration card has a button that loads the parameters from a calibration file. Hand entry always works.
- No simulated twin.
- The screen stays lean: short labels, one tooltip sentence each, no extra cards or controls beyond those listed under "What the user sees".

## The coregistration model

Every scan setting, image, pick and target is in the **primary's volts**. The secondary's two AO channels are derived:

```
(u, w)   = (slow, fast) if swap else (fast, slow)     # the primary axis each secondary channel follows
sec_fast = offset_fast + (-1 if flip_fast else +1) * scale_fast * u
sec_slow = offset_slow + (-1 if flip_slow else +1) * scale_slow * w
```

Scale, flip and offset belong to the secondary **channel** they are named for, whichever primary axis it follows.

| Input key | Meaning |
|---|---|
| `secondary_scale_fast`, `secondary_scale_slow` | Secondary volts per primary volt for the same distance on the sample. Minimum just above 0 (the inverse divides by it). |
| `secondary_offset_fast_v`, `secondary_offset_slow_v` | The secondary's volts at the spot the primary reaches at (0, 0) V. |
| `secondary_flip_fast`, `secondary_flip_slow` | That secondary channel runs the opposite way. |
| `secondary_swap_axes` | The secondary's fast channel follows the primary's slow axis. Swap alone mirrors about the diagonal; swap plus one flip is a 90° rotation. Calibration reports all three. |
| `secondary_fast_lag_us` | How much later the secondary follows the fast sweep than the primary. Scanning only, never parking. |
| `secondary_extra_left_factor` | The secondary's lead-in as a multiple of Extra Steps Left. Minimum 1. |

**Lag.** A linear ramp advanced in time is the same ramp shifted in volts. Add `fast step per pixel × lag / pixel period` to the fast volts in the primary's frame, then map to secondary volts, so flips and swap need no sign handling. The pixel period is `samples_per_pixel / sample_rate_hz`, not `dwell_time_us`, because `pixel_samples` truncates.

**Lead-in.** The secondary needs `ceil(extra_left × factor)` lead-in pixels. A line's lead-in `L` is the longest any driven scanner needs. A scanner needing `L_k < L` holds at the start of its own lead-in until it is time to ramp: its fast columns are `np.maximum(np.arange(-L, x_pixels + extra_right), -L_k)`. Each scanner then moves through the image identically whether it scans alone or with the other.

## Evidence from the test data

`C:\Users\ishaa\Documents\ZhangLab\ZhangWorkspace\dual_galvo_test_data\` holds one visible image and six IR images, 500×500 float32 TIFFs with `*_meta.json`. They are recording format 8 from the dropped port, so the app cannot open them; read the TIFFs with `tifffile`. All were scanned with 2 µs dwell at 1 MHz, primary on ao0/ao1.

| File | Amplitude (V) | Extra left | Secondary fast / slow AO |
|---|---|---|---|
| `visible_ai0.tiff` | 1.0 | 300 | (primary image) |
| `IR_2_ai7.tiff` | 1.5 | 300 | 3 / 2 |
| `IR_3_ai7.tiff` | 1.5 | 300 | 2 / 3 |
| `IR_4_ai7.tiff` | 1.5 | 1000 | 2 / 3 |
| `IR_5_ai7.tiff` | 1.3 | 1000 | 2 / 3 |
| `IR_6_ai7.tiff` | 1.4 | 1000 | 2 / 3 |
| `IR_7_ai7.tiff` | 1.2 | 1000 | 2 / 3 |

Registering each IR image to the visible one (the central 380 px of the visible edge map as a template, resized by `rx, ry`, `cv2.matchTemplate` with `TM_CCOEFF_NORMED`, over all eight flips and transposes) gave:

| Image | Orientation found | Score (next best) | `rx × A` | `ry × A` | Fast shift (px) | Slow shift (px) |
|---|---|---|---|---|---|---|
| IR_3 | flip slow | 0.53 (0.12) | 1.095 | 1.170 | +12 | +16 |
| IR_4 | flip slow | 0.55 (0.12) | 1.095 | 1.170 | +12 | +16 |
| IR_6 | flip slow | 0.54 (0.12) | 1.092 | 1.162 | +3 | +18 |
| IR_5 | flip slow | 0.54 (0.13) | 1.092 | 1.170 | −6 | +19 |
| IR_7 | flip slow | 0.54 (0.13) | 1.092 | 1.164 | −17 | +22 |
| IR_2 | swap + flip slow | 0.53 (0.13) | 1.095 | 1.200 | | |

The edge map that worked, for both images:

```python
def edge_map(plane):
    a = plane.astype(np.float32)
    a = a - np.median(a, axis=1, keepdims=True)           # line noise in the IR detector
    a = cv2.GaussianBlur(a, (0, 0), 2.5)
    g = np.hypot(cv2.Sobel(a, cv2.CV_32F, 1, 0), cv2.Sobel(a, cv2.CV_32F, 0, 1))
    g = cv2.GaussianBlur(g, (0, 0), 2)
    g = g - cv2.GaussianBlur(g, (0, 0), 40)               # shading
    return (g - g.mean()) / g.std()
```

What follows from it:
- **Edges register across the two modalities; intensity does not.** Blurred fluorescence against IR local texture scored about 0.35 with no margin.
- **Scale and flip are stable.** The secondary needs about 1.09× the primary's volts on the fast axis and 1.17× on the slow axis, with the slow axis flipped, at every amplitude.
- **A swap is detectable** (IR_2).
- **The fast axis has a time lag.** The slow shift scales as 1/amplitude, as a fixed volt offset should. The fast shift fits `128 px − 174/A` to under a pixel at all four amplitudes. A term constant in pixels is a constant time: about 128 px × 2 µs = 256 µs for the IR scanner. This is why it needed about 1000 extra-left pixels where the primary needs 300. It rests on four points, so phase 2 confirms it on the rig before relying on it.

## What the user sees

Keep to this exactly. Labels are short because a collapsed card lists every field as `Label value · Label value …` (`utils/widgets/cards.py`), and the card title already says what the group is.

**Device "Dual Galvo"** settings: Primary Fast AO, Primary Slow AO, Secondary Fast AO, Secondary Slow AO.

**Programs**, group "Dual Galvo": "Imaging", "Pinpoint", "Calibration", in that order, with `order` values above 50 so the group lists after the existing ones.

**Card "Scanner Coregistration"** (on Imaging and Pinpoint, same values in both), fields in this order:

| Label | Editor | Tooltip |
|---|---|---|
| Calibration File | "Load…" button, then the loaded file's name, a whole row | Fill the values below from a calibration file. Editing them afterwards keeps this name. |
| Scale Fast | number, 4 decimals, step 0.01 | Secondary volts per primary volt on its fast channel |
| Scale Slow | same | Secondary volts per primary volt on its slow channel |
| Offset Fast (V) | number, 4 decimals, step 0.001 | The secondary's fast volts where the primary is at 0 V |
| Offset Slow (V) | same | The secondary's slow volts where the primary is at 0 V |
| Fast Lag (us) | number, 1 decimal, step 10 | How much later the secondary follows the fast sweep than the primary |
| Extra Left Factor | number, 2 decimals, step 0.1 | The secondary's extra steps left, as a multiple of Extra Steps Left |
| Flip Fast | checkbox | The secondary's fast channel runs the other way |
| Flip Slow | checkbox | The secondary's slow channel runs the other way |
| Swap Axes | checkbox | The secondary's fast channel follows the primary's slow axis |

**Imaging** cards: "Scan" (Scan With, then the usual scan settings), "Scanner Coregistration", "Frames", "DAQ", "Modulation". Scan With is a choice of Primary, Secondary, Both, default Primary, tooltip "Which scanner sweeps. The other stays where it was parked." The rest matches Confocal.

**Pinpoint** cards: "Point" (Park, then the target), "Scanner Coregistration". Park is a choice of Primary, Secondary, Both, default Both, tooltip "Which scanner is sent to the point". Runners as in Galvo Pinpoint, including the "Park at point…" label.

**Calibration** cards: "Scan" (the usual scan settings), "Secondary" (Centre Fast (V), Centre Slow (V), tooltip "Where the secondary's scan is centred, in its own volts, roughly over the primary's field"), "DAQ". No coregistration card: it does not read those values.

**Messages.** Preflight items are noun phrases for what the run still needs, like the existing ones in `engine/acquisition/preflight.py` ("a Calibration saved in this folder"). Use "a secondary scan within ±10 V (its fast channel reaches −11.2 V)". Calibration status lines reuse the existing calibration events, prefixed "primary: " or "secondary: ". The last status states the result in one line: "scale 1.093 / 1.166, flip slow".

Nothing asks which detector belongs to which scanner. The calibration finds that itself (see phase 1, step 6).

## Phase 1: the framework

### 1. Drive AO channels by number
`plugins/programs/building_blocks/functions/daq_tasks.py` should know only the DAQ and channel numbers, so one AO task can carry two or four. For two channels the NI calls do not change.

| File | Change |
|---|---|
| `functions/daq_tasks.py` | `add_galvo_channels` becomes `add_ao_channels(task, device_name, ao_channels)`; `clock_galvos(task, device_name, ao_channels, sample_rate_hz, total_samples)`; `acquire(daq, ao_channels, ai_channels, waveform, ttl, sample_rate_hz)`; `sweeping(daq, ao_channels, waveform, sample_rate_hz)`; new `galvo_channels(galvo) -> tuple[int, int]` |
| `functions/galvo_park.py` | `park_galvos(daq, ao_channels, volts: tuple[float, ...])` |
| `functions/galvo_raster.py` | `Raster.galvo` becomes `Raster.ao_channels`; `for_run` passes `galvo_channels(ctx.devices[Galvo])` |
| `autofocus/roi_scan.py` | the same three edits as `Raster` |
| `flim/scan.py` | `clock_galvos(…, galvo_channels(galvo), …)`; `flim/program.py` is unchanged |
| `galvo_pinpoint/program.py`, `pinpoint_raman/program.py` | `park_galvos(daq, galvo_channels(galvo), (point.fast_v, point.slow_v))` |
| `roi_spectral_series/program.py` | `sweeping(daq, galvo_channels(galvo), …)` |
| `building_blocks/multisite/bindings/rig.py` | `RigMicroscope.__init__(ctx, ao_channels)`; its four constructors pass `galvo_channels(ctx.devices[Galvo])`: `galvo_calibration`, `survey`, `mosaic`, `longitudinal_monitor` |

Also delete `plugins/programs/galvo_pair_imaging/` and `galvo_pair_pinpoint/`. They hold only `__pycache__` from the dropped port.

### 2. The device
`plugins/devices/dual_galvo/{__init__,device}.py`, modelled on `plugins/devices/galvo/device.py`. `DualGalvo`, registered `"dual_galvo"`, `backed_by = DAQ`, config `primary_fast_ao`, `primary_slow_ao`, `secondary_fast_ao`, `secondary_slow_ao` (`int_field`, 0 to 31, defaults 0, 1, 2, 3). Export it from `plugins/devices/__init__.py`.

- It must not subclass `Galvo`. Devices are bound by `isinstance` (`engine/acquisition/claims.py`), so a subclass could be handed to single-galvo programs.
- One method returns the AO channels of the scanners asked for, primary first, and raises `DeviceError` when two settings name the same channel. Preflight cannot see device settings, so this is caught at run start.
- The rig keeps its plain `Galvo` in the inventory for the single-galvo programs. Both are backed by the DAQ, so their runs exclude each other. Sessions need no change: an unknown device key is skipped on restore.

### 3. Inputs and settings
- `plugins/program_io/inputs/dual_galvo.py`, exported from `inputs/__init__.py`: the nine coregistration inputs, `SCAN_SCANNERS`, `PINPOINT_SCANNERS`, `SECONDARY_CENTRE_FAST_V`, `SECONDARY_CENTRE_SLOW_V`, `COREGISTRATION_FILE`, and the constants `PRIMARY`, `SECONDARY`, `BOTH`. Use the shorthands in `utils/value_rules/shorthands.py`; `inputs/scan.py` is the model. Declare all nine now even though phase 1 calibration measures only some: a pick refuses a recording that lacks one.
- `plugins/programs/building_blocks/settings/coregistration.py`, exported from `settings/__init__.py`: a frozen `Coregistration` dataclass and `COREGISTRATION_INPUTS` (the card's tuple, file field first).
  - `from_inputs(inputs)`.
  - `from_parameters(parameters, source)`, mirroring `ScanGeometry.from_parameters` in `settings/scan.py`. It raises `ParameterError` naming `source` when a key is missing.
  - `secondary_volts(fast_v, slow_v)` and its inverse `primary_volts(fast_v, slow_v)`, working on floats and numpy arrays.
  - `lag_volts(scan, samples_per_pixel, sample_rate_hz)`.
  - `secondary_lead_in(scan)`.

### 4. Scanning and parking both
- `functions/dual_galvo_raster.py`:
  - A pure function builds the AO rows for the chosen scanners from a `ScanGeometry`, a `Coregistration` and `samples_per_pixel`. It makes no DAQ call, so a scratch script can check it. Primary rows come from the scan in primary volts with the primary's lead-in. Secondary rows are built in the primary's frame with the secondary's lead-in and lag volts, then mapped through `secondary_volts`.
  - A constructor returns a `Raster` (the existing class) for explicit scanners and an explicit `Coregistration`, and a `for_run(ctx)` that reads both from the inputs. Phase 2 calls the explicit one with values it has just measured.
  - The `Raster`'s `scan` is the `ScanGeometry` with `extra_left` replaced by the longest lead-in (`dataclasses.replace`), so `Raster.samples()` and `mask_ttl` crop and place correctly without change.
- `functions/dual_galvo_park.py`: park the chosen scanners in one unclocked write, and the `apply` function for `ArmAndRun` (step 6).

### 5. The calibration file and the Load button
- `plugins/program_io/outputs/scanner_coregistration.py`, exported from `outputs/__init__.py`: `ScannerCoregistrationOutput(JsonFile)`, registered `"scanner_coregistration"`, modelled on `outputs/galvo_calibration.py`, and `read_parameters(path) -> dict[str, Any]`, which checks `format` and `version` and raises `ParameterError`.
  - It must not derive from `GalvoCalibrationOutput`. The engine picks earlier outputs by `issubclass` (`engine/acquisition/earlier.py`), so the multisite programs would take it for their calibration.
  - Outputs may not import inputs. The calibration binding builds the `parameters` block from each input's `.key`.
- The file is `<recording>_coregistration.json`. It leads with what the user enters, then how well it is known, then the raw measurements:

```json
{
  "format": "pyrpoc-scanner-coregistration",
  "version": 1,
  "parameters": {
    "secondary_scale_fast": 1.093,
    "secondary_scale_slow": 1.166,
    "secondary_offset_fast_v": null,
    "secondary_offset_slow_v": null,
    "secondary_flip_fast": false,
    "secondary_flip_slow": true,
    "secondary_swap_axes": false,
    "secondary_fast_lag_us": null,
    "secondary_extra_left_factor": null
  },
  "quality": {
    "scale_uncertainty_fast": 0.002,
    "scale_uncertainty_slow": 0.002,
    "off_axis_degrees": 0.4
  },
  "measurements": {
    "primary":   {"channel": "ai0", "um_per_volt_fast": 61.2, "um_per_volt_slow": -60.8, "points": []},
    "secondary": {"channel": "ai7", "um_per_volt_fast": 56.0, "um_per_volt_slow": 52.1, "points": []}
  },
  "taken_with": {"scan": {}, "secondary_centre_v": [0.3, 0.2], "ao_channels": {}}
}
```

  `null` means not measured. `parameters` keys are exactly the input keys. The numbers above are illustrative.
- `plugins/program_io/inputs/values/coregistration_file.py`: `CoregistrationFileField(Field)` holding the inputs it fills (`targets`, declared `kw_only` as `MaskLinesField.masks` is in `inputs/values/mask_line.py`), and its editor registered with `editor_for`. `inputs/values/point.py` is the simplest model of a custom field and editor.
  - The value is the loaded file's name, a string, default empty. It is restored and recorded like any input, so each recording says which file its parameters came from.
  - The editor is a "Load…" button and a label showing the name, or "none" when empty. `wide=True`. Its summary is the name, or "-".
  - On click: `QFileDialog.getOpenFileName`, `read_parameters`, coerce every non-null value through its target's rule, and only if all pass, `values.set` each, then set its own value and fire its change callbacks. The Acquisition panel reloads every field on any input change, so the rows below update with no more code.
  - Report an unreadable file the way the Mask Editor's Load does (`plugins/panels/mask_editor/panel.py`, the `getOpenFileName` handler).
- `utils/widgets/editors.py`: `FieldValues` gains `set(key, value)`. `FormValues` in `utils/widgets/param_form.py` is then identical; drop it and use `FieldValues`.

### 6. The three programs
Each is `plugins/programs/<key>/{__init__,program}.py`, registered with `program_registry` and imported in `plugins/programs/__init__.py`. `confocal/program.py` and `galvo_pinpoint/program.py` are the models. Keep `program.py` thin; logic lives in the building blocks.

**`dual_galvo_imaging`**
- `devices = [DualGalvo, DAQ]`; emits `intensity: ImageOutput`; runners `Single()`, `Continuous()`; `saves = [MASKS]`.
- `fixed` holds `SCAN_SCANNERS`, every coregistration input and the file field, with the scan settings, sample rate and AI channels. A live edit is not written into a part's parameters until the program reads it, and picks rely on those parameters being what the image was scanned with.
- `preflight` refuses a scan whose voltages leave ±10 V on any driven channel, lead-in and lag included. Nothing checks this today; NI raises mid-run.

**`dual_galvo_pinpoint`**
- `devices = [DualGalvo]` (the DAQ follows `backed_by`); inputs `PINPOINT_SCANNERS`, `GALVO_TARGET`, and the coregistration inputs; runners `Single()` and `ArmAndRun` with the dual `apply`.
- `run` parks the primary at the target and the secondary at `secondary_volts(target)`. No lag term.
- The dual `apply(pick, inputs)`: a `PixelPick` carries the picked image's own part parameters (`inputs/values/pixel_pick.py`). Read `scan_scanners` and the image's coregistration with `Coregistration.from_parameters`.
  - Image scanned by Primary or Both: the target is `scan.voltage_at(x, y)`.
  - Image scanned by Secondary alone: the target is `now.primary_volts(*then.secondary_volts(*scan.voltage_at(x, y)))`, where `then` is the image's coregistration and `now` the current inputs. Editing the parameters after a scan then never moves the target.
  - Image from any other program: refuse with a `ParameterError` ("… was not scanned with a dual galvo program, so its pixel does not say which scanner it belongs to"). `ArmAndRun` already shows it on the status line.
- `preflight` refuses a target that maps outside ±10 V.

**`dual_galvo_calibration`**
- `devices = [DualGalvo, DAQ, PriorStage]`; runner `Single()`; inputs: the scan settings, `SAMPLE_RATE_MHZ`, `AI_CHANNELS`, and the two secondary centre inputs; all fixed.
- Emits `coregistration: ScannerCoregistrationOutput`, `primary view: ImageOutput`, `secondary view: ImageOutput`, `log: CalibrationLogOutput`. It must not emit a `GalvoCalibrationOutput`.
- Phase 1 behaviour: run the existing stage calibration once per scanner and write the scale and flips.
  - The calibration is `calibrate(scope, scan, sink) -> GalvoCalibration` in `building_blocks/multisite/stages/calibration/measuring.py`. It moves the stage by known distances and registers each frame against the one before. Its `um_per_volt_x` and `um_per_volt_y` are signed; a negative value is a flipped axis.
  - Primary: `RigMicroscope(ctx, primary channels)` with the scan as entered.
  - Secondary: `RigMicroscope(ctx, secondary channels)` with `dataclasses.replace(scan, fast_axis_offset=centre_fast, slow_axis_offset=centre_slow)`, which is in the secondary's own volts.
  - Per axis, `ratio = primary um_per_volt / secondary um_per_volt`. The scale is `abs(ratio)` and the flip is `ratio < 0`.
  - `calibrate` picks the detector channel whose two successive frames agree best, so each scanner finds its own detector with every AI channel read. Record the chosen channel under `measurements`.
  - Write `secondary_swap_axes: false` (a swapped scanner makes `calibrate` fail; phase 2 handles it) and `null` for offsets, lag and lead-in factor.
  - Set Extra Steps Left to what the slower scanner needs for this run (1000 in the test data).
- Where the logic lives: `plugins/programs/building_blocks/coregistration/binding.py` holds a small sink that writes to named view and log outputs (the sink protocol is structural; leave `multisite/bindings/calibration.py::CalibrationOutputs` alone), the ratio, and the file content. Do not name a file there `program.py`.
- `building_blocks/multisite/__init__.py` exports `calibrate` and `CalibrationSink` for it. The import contract "Programs use multisite only through the package root" in `pyproject.toml` stays satisfied.

### 7. Docs
`.claude/CLAUDE.md` (add `dual_galvo.py` to the input file list and a line for `building_blocks/coregistration/`) and `building_blocks/multisite/README.md` (the new exports).

## Phase 2: automatic calibration

New code goes in `building_blocks/coregistration/` (`analysis.py` for image work, `measuring.py` for the loop), with numpy and cv2 only; scipy and scikit-image are not dependencies. After this phase a calibration run fills every parameter. The order below is the order the run takes.

1. **Swap probe.** Add `axes_swapped(scope, scan, sink) -> bool` beside `calibrate` and export it from the multisite root. Use `start_calibrating`, then `Calibrating.shift_px(axis, move, 0.0, room_px(scan, axis))`, which returns the shift along and across the axis. Grow the stage move by `GROWTH` until `hypot(along, across) >= ROUGH_SHIFT_PX`, then compare the two. If swapped, give the secondary's `RigMicroscope` its channels reversed and `calibrate` runs unchanged.
   - With reversed channels, the x-axis measurement belongs to the secondary's **slow** channel and the y-axis one to its **fast** channel. Assign scale, flip and centre accordingly.
   - Without this, a swapped scanner fails in `rough_scale` with "the view after a move did not match the view before it", which does not name the cause.
2. **Stage calibration per scanner**, as in phase 1.
3. **Lag, per scanner.** With one scanner and its own detector, scan the same place at pixel periods T, 2T and 4T (change `dwell_time_us`; compute the real period from `pixel_samples`). Register each against the first with `view_shift` on `structure` planes. Content sits at `x/pitch + lag/T` pixels, so the fast shift against `1/T` is a line whose slope is that scanner's lag. The parameter is secondary minus primary. Check on the rig first that the shift is linear in `1/T`; if it is not, stop and report, because the lag model does not hold.
4. **Lead-in, per scanner.** Take a reference frame with a long lead-in (as long as stays inside ±10 V), then frames with shorter ones. For each, measure the shift of the left tenth of the image and of the right half against the reference. The needed lead-in is the shortest whose two shifts agree within half a pixel. The factor is secondary needed over primary needed; cross-check it against the ratio of the two lags and record both.
5. **Offset, closed loop.** This is the only step that compares the two detectors.
   - Scan the primary alone. Scan the secondary alone through the scale, flips, swap, lag and lead-in measured so far, with the offset chosen so its scan is centred on the secondary centre inputs. Use the explicit `Raster` constructor from phase 1, step 4. The two images now share pitch and orientation and differ by a translation.
   - Match the two `edge_map`s by translation only with `overlap_scores` and `best_near` from `multisite/analysis/stitching.py` (export them from the multisite root). Do not use `view_shift`: its 0.4 floor is too strict across modalities. Accept a match only if its score is at least 0.25 and at least twice the best score more than 15 px away. Tune both on the test data.
   - Turn the pixel shift into primary volts with the scan's steps, into secondary volts through the mapping, and add it to the offset. Rescan and repeat until the shift is under half a pixel, four times at most. The shift must fall on the first repeat; if it grows, the sign is wrong.
6. **Check.** Scan Both through the final result. Record in `quality` the residual shift between the two detectors, whole-field and per quadrant, and the difference in off-axis angle between the two scanners (the model has no rotation, so this says how far it holds).
7. **Failure.** If the offset match is not clear, still write the file with everything else measured and `null` offsets, then raise an error that says to move the secondary centre or use a sample with outlines in both detectors.

## Verification

- **Checks** on every touched file: `uv run ruff check --fix <files>`, `uv run ruff format <files>`, `uv run pyright <files>`, `uv run lint-imports`. If `uv` tries to sync while the app is open, set `UV_NO_SYNC=1`; target `.venv`.
- **Pure functions, phase 1.** A scratch script outside the repo, run with `.venv/Scripts/python.exe`:
  - `primary_volts(secondary_volts(p)) == p` for all eight flip and swap combinations.
  - The AO rows have the right shape for one and two scanners; a scanner with the shorter lead-in holds, then follows the same volts through the image as when it scans alone; the lag shifts only the fast sweep.
  - The file written by the output reads back through `read_parameters`.
- **The app, phase 1.** Launch it, add a Dual Galvo in Devices, select each of the three programs, and check the cards against "What the user sees": order, labels, collapsed summaries, the Load button filling the rows from a hand-written file. Hardware is not needed to see the cards.
- **Offline, phase 2.** A scratch script runs `edge_map` and the offset match on the test data. Resize the visible image by the scales in the evidence table and flip the IR image's slow axis; the translation match must then score near 0.5 with a clear margin. A free search over orientation and scale must reproduce the table.
- **On the rig (the user runs these; ask for the saved recordings if something fails):**
  - Confocal and the multisite Galvo Calibration still work after step 1.
  - Four AO channels at the sample rates in use. Many NI cards lower the maximum AO rate as channels are added.
  - Calibrate, load the file, scan Both at two amplitudes and two dwell times: the ai0 and ai7 outlines coincide.
  - Pinpoint each scanner at a feature picked on the other's image.
  - Exchange the secondary's two channels in Devices and calibrate again: the result is the same with Swap Axes toggled.
