# Z-axis Profile panel

A quick check that a treatment is working: mean raw intensity per frame inside chosen regions, against the control, like ImageJ's *Plot Z-axis Profile*. It is listed under **Displays > Analysis**, and F6 shows or hides every open one together (see `docs/shortcuts.md`).

## What it shows
- **The image** (left): one channel of one frame. The slider picks the frame and stays on the newest while a run adds frames. Each region is tinted in its line colour.
- **The profile** (right): frame number (from 1) against mean intensity. Each region has its own colour, the **Control** is grey, and each channel has its own line style (solid, dashed, dotted, dash-dot). Tick boxes under the plot show or hide channels; the region list shows or hides regions. The legend lists only what shows.

## Regions
The box beside the source picker chooses where the regions come from:
- **Masks**: every mask drawn in a Mask Editor, followed as they change. A mask drawn on an image of another size is scaled to fit with `Mask.on_grid` (nearest neighbour), and the note under the image says so.
- **Lasso**: this window's own regions. Turn on **Draw** and drag round a region; draw as many as needed. **Remove Selected Regions** removes those selected in the list (Ctrl- or Shift-click to select several). Lasso regions belong to that window only: they are not shared, not saved with the session, and are dropped when a recording of another image size is shown. Switching to another recording of the same size keeps them, so runs can be compared region for region.

In both modes the **Control** is every pixel outside all regions, averaged.

## Data
It shows any `ImageOutput`, live while a run adds frames or recalled from the Data Library. Open several windows, each on its own recording, to compare runs side by side. Means are computed once per frame and kept, so a live run costs one frame's work per new frame; changing the regions recomputes all frames.

## Saving
**Save...** writes a CSV with columns `frame, region, channel, mean_intensity`, one row per frame, region and channel, every region and channel whether shown or not. It also writes the plot as shown to a PNG beside it with the same name. It suggests `<recording>_<output>_z_profile.csv` next to the recording's files, or the home folder for an unsaved run.

## Files
- `panel.py`: the panel. It is registered in `data_panel_registry` and imported in `plugins/panels/__init__.py`.
- `analysis.py`: the maths, numpy and OpenCV only: filling lasso outlines, the control, and `Profile`, the per-frame means.
- `lasso.py`: `LassoViewBox`, a pyqtgraph view box whose left drag draws an outline while drawing is on, and which pans and zooms otherwise.
- `export.py`: the CSV writer.

## Notes for review
- Its lasso is a new `LassoViewBox`, separate from Multisite's `Lasso`, which is tied to unit drawing. If a third panel needs freehand drawing, a shared one in `utils/widgets/` would fit.
- Masks drawn on another image size are scaled to fit with `Mask.on_grid`, which assumes the same field of view.
