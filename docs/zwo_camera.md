# ZWO camera (widefield)

pyrpoc drives a ZWO ASI camera, such as the cooled mono ASI294MM Pro, for fast widefield imaging. The work is ported from the standalone `zwo_widefield` app (https://github.com/Cappelapple/ZWO_software) and rebuilt in pyrpoc's own pieces: a device, two programs and two output types. That app's camera thread, RAM buffer pool, frame plan (interval and averaging), watchdog, auto gain, cooler and warm-up behave the same here.

## Using it

1. **Devices > ZWO Camera.** Its panel connects the camera and shows:
   - the model, serial number, sensor, binnings and trigger input;
   - a warning when the camera is on a USB2 link;
   - the sensor temperature, cooler power, gain and frame rate.

   Connecting starts the cooler toward **Target Temperature**.
   - **Set Temperature** applies a new target.
   - **Cooler Off** switches the cooler off at once.
   - **Warm Up** raises the set point by **Warm-up Rate** °C/min to 15 °C, then switches the cooler off.

   Disconnecting while the sensor is cold offers the warm-up first. Closing pyrpoc switches the cooler off at once.
2. **Widefield Live** shows the newest frame until **Stop**, for focusing and framing.
   - Exposure and gain edits take effect while it runs. **Auto Gain** steers the gain to about 40% of full scale.
   - Region, binning and bit depth apply at the next **Start**.
   - Nothing is kept, except that the last frame is saved when saving is on.
3. **Widefield Kinetics** records **Frames** frames.
   - **Interval (s)**: at 0, frames are taken as fast as the camera delivers them; otherwise one is taken at each time point.
   - **Average**: each saved frame is the mean of that many raw frames. Above 1, frames are saved as 32-bit floats.
   - **Magnification**: sets the pixel size at the sample in the saved stack.
   - **Saving must be on**, because frames go straight to disk.

   The status line shows the frame count, the frame rate and how full the RAM buffer is. At the end it says how many frames were saved, the rate reached, and any frames lost or late.

The image viewers, the Mask Editor and any other panel that shows images work on both programs' output, live and from the Data Library.

### Knowing the speed

- **While a run goes:**
  - The Acquisition status line shows the frame count, fps and how full the RAM buffer is.
  - The camera's panel shows the same under the cooler readout: `16.1 fps, buffer 12% full`.
- **After a Kinetics run:**
  - The status line gives the frames saved, the rate reached, and any frames lost or late.
  - `<name>_frames_camera.json` keeps the full results, under `results`: `raw_fps`, frames lost or dropped, and the interval reached.
- **Speed Test, in the camera's panel:**
  - **Test Camera** streams each readout for a few seconds at the shortest exposure, which takes about 40 s. The readouts are the full sensor in 8- and 16-bit, half height, half width, 2048×2048 in 8- and 16-bit, 1024×1024, 2×2 binning, and high-speed off. For each it lists fps, MB/s and frames dropped, then says what limits speed: rows, USB data, the port, or dropped frames.
  - **Test Save Folder...** writes 1.5 GB to a folder you pick, all the way to the disk, then deletes it.
  - With both done, the panel says, for full-frame 8- and 16-bit, whether saving keeps up or how many seconds and frames the **RAM Buffer** lasts before frames are lost.
  - **Stop Test** ends either test. Run the camera test while no program is using the camera.

  A run's own rate cannot pass 1 / exposure, so with long exposures the exposure, not the table, sets the rate.

### Getting the most speed

| What limits frames per second | What to do |
|---|---|
| Data per frame (USB3 carries about 380 MB/s) | Smaller region, **8-bit**, or 2x2 binning |
| Exposure | The rate cannot pass 1 / exposure |
| USB port or hub | Use a USB3 port on the PC itself; lower **USB Bandwidth** only if frames drop on a hub |
| Disk | Save to a local SSD, not OneDrive or a network drive. If **buffer** climbs during a run, the disk is behind; a bigger **RAM Buffer (GB)** helps with short bursts |

On the simulated camera, full-frame (4144x2822) runs reach about 30 fps at 8-bit and 16 fps at 16-bit, the USB3 limit, with no frames lost.

### Files

A Kinetics run saved as `<name>` writes, beside pyrpoc's usual `<name>_meta.json`:

| File | Contents |
|---|---|
| `<name>_frames.tif` | ImageJ stack (T, Y, X) in the camera's bit depth, with pixel size, frame interval and the run's details in Image > Show Info. Above 3.8 GB it becomes `_frames_part001.tif`, `_part002.tif`, ... |
| `<name>_frames_camera.json` | The camera, its controls and cooler, the region and settings at the start; each saved frame's first and last raw frame time (s) and how many raw frames it averages, under `frame_times`; the results: frames kept, fps, interval mean and spread, frames lost to the buffer, dropped by the camera, late time points, and the temperature log |

### Trying it without the camera

`uv run pyrpoc --simulated` adds **Simulated ZWO Camera** to Devices. It is an ASI294MM Pro whose frames are drifting, flickering cells. It is ported from the standalone app's simulator, with the same USB3 frame timing, dropped frames and cooler. Both programs run on it.

## For the developer

### What was added

| Where | What |
|---|---|
| `plugins/devices/zwo_camera/sdk.py` | ctypes binding of `ASICamera2.dll` (SDK 1.41), the `Backend` protocol, `CameraInfo`, `ControlRange`, `Roi` |
| `plugins/devices/zwo_camera/settings.py` | `FrameSettings`, `fit_roi` (centred, trimmed to the sensor and to multiples of 8x2), read timeout and watchdog |
| `plugins/devices/zwo_camera/capture.py` | `Plan` (interval, average, groups, auto gain) and `Capture`: the buffer pool, keep-or-skip per frame, overrun and late counts, `take`/`newest`/`release` for the program |
| `plugins/devices/zwo_camera/session.py` | `ZwoSession`: the one thread that calls the SDK. Commands run between frames; it also does streaming, the watchdog, telemetry every 1 s (2 s while capturing), auto gain and warm-up |
| `plugins/devices/zwo_camera/speedtest.py` | The speed test (Qt-free): readouts tried at minimum exposure, the folder write test (timed through `fsync`), and the advice drawn from both and the RAM buffer. Ported from the standalone app's `speedtest.py` |
| `plugins/devices/zwo_camera/device.py`, `panel.py` | `ZwoCamera` (session device) and its panel. The panel's `SpeedTestSection` runs a test on its own thread through `SpeedTestRunner`, whose signals carry results to the GUI thread |
| `plugins/devices/simulated/zwo_camera.py` | `SimulatedBackend` and `SimulatedZwoCamera`, registered only with `--simulated` |
| `plugins/program_io/inputs/widefield.py` | The `WIDEFIELD_*` program inputs. `NUM_FRAMES` is shared with the other programs |
| `plugins/program_io/outputs/camera_stack.py` | `CameraStackOutput(ImageOutput)`, type `camera_stack` |
| `plugins/program_io/outputs/latest_frame.py` | `LatestFrameOutput(ImageOutput)`, type `latest_frame` |
| `plugins/program_io/outputs/building_blocks/pacing.py` | `ReadPacer` |
| `plugins/programs/building_blocks/settings/widefield.py` | `frame_settings`, `WIDEFIELD_FRAME_INPUTS`, `WIDEFIELD_FRAME_SHAPE`, `WIDEFIELD_CHANNEL` |
| `plugins/programs/widefield_live/`, `widefield_kinetics/` | The two programs, group "Widefield" |
| `utils/assets/sdks/ASICamera2.dll` | The ZWO SDK, x64, from the standalone app |

**Changed:** the registration lists only. These are `plugins/devices/__init__.py`, `devices/simulated/__init__.py`, `devices/simulated/panel.py` (a `SimulatedZwoCameraPanel` subclass, since panels register by device key), `program_io/inputs/__init__.py`, `program_io/outputs/__init__.py`, `programs/__init__.py` and `programs/building_blocks/settings/__init__.py`. Nothing in `core/`, `engine/`, `app/` or any existing device, program or panel changed. No new dependencies: `zwoasi` and `psutil` are not used.

### Why it is built this way

- **Ported, not embedded.** The standalone app owns its own thread, disk writer, settings files and Qt widget. In pyrpoc those belong to the device, the outputs, the session and the panels, so it is rebuilt from those pieces.
- **Streamed to disk.** An `ImageOutput` holds float32 frames in RAM. One full ASI294MM Pro frame is about 47 MB that way, so 100 frames take about 4.7 GB, against the library's 1 GiB. `CameraStackOutput` therefore works differently:
  - It writes each frame in the camera's own dtype through a held-open `tifffile.TiffWriter` (contiguous, `returnoffset=True`).
  - It reads frames back with `np.fromfile` at the recorded offset.
  - It keeps only a copy of the newest frame in RAM, so `nbytes` is that one frame.
  - Panels still get `(1, H, W)` float32, so every `ImageOutput` panel works unchanged.
  - `add` is refused in favour of `add_frame(frame, FrameTiming)`, and `begin` refuses a run whose output has no `root`.
- **Two threads.** The session thread reads frames straight into pool buffers with no copy. The run's thread averages, writes and hands buffers back. If saving falls behind, the pool absorbs it. When the pool is empty, frames are counted as overruns and never silently lost. `Capture.take` calls `sleep(0)` each time, so Stop is felt even while frames arrive faster than they are taken.
- **Paced notifications.** The window refreshes every panel on every output change, and a Mask Editor redraw of a full frame takes about 0.35 s. At 16–30 fps the GUI fell ever further behind: a 12 s run kept the GUI busy for about 80 s. `ReadPacer` makes both new outputs tell subscribers of a new frame only once the last one they were told of has been read, or after 2 s. Every frame is still written.
- **Values outside the camera's range are refused** at start, as `ToupcamCamera` does, rather than clamped as the standalone app did. The region is still fitted to the sensor, as there.

### Checks

`ruff check`, `ruff format`, `pyright` on the whole project (0 errors) and `lint-imports` (17 kept) pass. Headless tests (`QT_QPA_PLATFORM=offscreen`) on the simulated camera passed. They covered:
- full-frame 8- and 16-bit speed;
- interval and averaging timing;
- Kinetics through the app: refused without a save folder; file layout; exact read-back; metadata with frame times; reload from disk; averaging to float32; stop partway with frames kept;
- a 200-frame full-frame run splitting into two parts, with zero lost frames and about 23 MB held;
- the Image and Mask Editor panels on the stack;
- Live following an exposure edit, stopping and saving its last frame;
- warm-up to cooler off;
- the panel's connect, readout, telemetry and warm-up offer.

**Not yet tried on the real camera:** the ctypes binding has only been loaded, not run against an ASI294MM Pro.

### Notes for review

- **Hardware test first.** Connect, run Live, then a short Kinetics run at full frame in 8- and 16-bit. Compare the fps with the standalone app.
- `ProgramOutput.nbytes` is "memory held", so a stack reports one frame, not its size on disk. The Data Library's size column therefore shows a small number for these recordings.
- `ReadPacer` sits in the two new outputs only. Coalescing refreshes in `MainWindow.on_output_changed` would help every fast output, but it is an engine change and is left to you.
- The camera speed test does not claim the device the way a run does. A program started during it is refused by the camera ("already capturing") and fails with that message. The panel is disabled while a run holds the camera.
- Closing pyrpoc switches the cooler off without a warm-up, because the app's exit has no place to wait. The standalone app offered a warm-up on quit.
- Each program declares the inputs it reads, so `frame_settings` reads only the frame inputs. Kinetics also reads interval, average and magnification; Live reads auto gain.
- Not ported:
  - DARK, BIAS and FLAT run types, and snapshots (not needed for now; Live with saving on keeps its last frame);
  - FITS output;
  - hardware triggering (the camera runs on its own for now);
  - the standalone app's fault-injection menu.
