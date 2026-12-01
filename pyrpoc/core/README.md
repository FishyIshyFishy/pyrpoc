# core: how pyrpoc fits together

`core/` defines the abstract pieces of pyrpoc and how they connect. Nothing
else lives here: no specific device, program, input, program output, value rule
or panel. Those are all built from these pieces somewhere else, and register
themselves so nothing in core has to list them.

Core should rarely change. Adding hardware, an experiment, a setting, a type
of program output or a panel never touches it. If core has to change, the
architecture is changing.

## In plain words

A **program** is one kind of experiment, such as a confocal scan or reading a
spectrum. It says which **devices** it needs and which settings it reads.
Those settings are its **program inputs**.

Every setting has one current value, kept in one place. The Acquisition panel
lets you edit the inputs of the program you've chosen. Other panels can set
inputs too: drawing masks in the Mask Editor sets the masks, and clicking an
image sets the picked pixel. A setting that two programs share keeps its value
when you switch between them.

Pressing run starts a **run**, and every run opens one **recording**. A run has
two phases.

**Preflight** comes first, before anything opens: one judge lists everything
the run still needs, all at once. That covers its devices being there and free,
somewhere to save, valid input values, every earlier output it reads being
in the folder, room in memory if it is not saved, and whatever the program's own
`preflight` asks for. The Acquisition panel shows that same list and asks again whenever
anything it looks at changes, the save folder's files included. The start asks
once more and is refused with that list, so a refused start leaves nothing
behind.

Then it is **running**. The run takes a snapshot of the program's input values,
claims its devices so no other run can use them, and fills the recording's
**program outputs**, such as an image or a spectrum. Single does the program's
work once. Continuous does it again and again into the same recording until
you stop it, so a long continuous run is still one recording.

Everything that changes for a running run goes to its **inbox**: edits to its
program inputs and edits to its devices. Each is applied at its own moment:
- an input is **live** unless its program lists it as `fixed`: its edit is
  applied the next time the program reads it, between its own steps;
- an edit to a **fixed** input, or to the devices, is applied between passes of
  a repeating run, where it begins a new **part** of the recording, with new
  outputs of the same types (`intensity`, then `intensity 2`), so each output was
  made with the settings that shape it. A run done once never applies one.

A program lists as fixed what a pass cannot follow, such as what sets the shape
of an image. A live input holds what the run should be doing now, such as the
units a loop runs on, so a panel steers a running program by setting it.

A saved recording is a metadata file beside the files its outputs write. Each
part's parameters hold the value of every input the run read, except
**sidecar** inputs: values too large or too structured for the metadata, such
as the drawn masks. A sidecar input is kept only when its program lists it in
`saves`, as a file of its own beside the metadata, which the parameters name.
Every edit the run applied is logged, with when it was made and when it was
applied, in a file of its own beside the metadata.

A program output is one named part of a recording, of one type: an
`ImageOutput`, a `SpectrumOutput`, a `MosaicOutput`. Its type decides what it
means: what it holds, how a program adds to it and how a panel reads it. Core
knows only that it has a name, belongs to a recording and can say it changed.

Where its content is kept is not the output's business. Every recording has
one **storage**, and its outputs keep everything they hold there, under their
own names. An output never holds an array itself: it hands each one to the
storage and reads it back when a program or a panel asks. So one answer covers
every output:
- a recording that is **not saved** keeps its data in memory;
- a **saved** recording keeps its data in its files, and only there, whether
  it was acquired now or opened from disk. However large it is, it takes no
  memory beyond what a panel is showing.

A storage keeps four kinds of thing for an output: its **facts** (small, JSON,
kept whole each time they change), its **lines** (JSON, one added at a time),
and stacks of **pictures** and of other **arrays**, each added one at a time
and read back alone. Pictures are kept where an image viewer opens them.
Programs and panels never see any of this: they call the output's own
methods. Saving a recording after its run moves what its storage holds into
files and gives it a storage of files; nothing about its outputs changes.

If a saved recording's files are moved or deleted while it is open, reading
from it raises a `StorageError` saying which file. A panel showing it closes
the recording and says why; a run reading it fails with that message.

The recordings saved into one folder form an **Experiment**: choosing where
runs save is choosing the Experiment. With no folder set, nothing is saved. A
note written before a run is saved with its recording. It is not a program
input: no program reads it.

A program can read the outputs of an earlier recording in the same folder. Such
an output is a program input like any other, whose `Field` names the type of
output it needs, not the program that made it, so programs never depend on each
other. The engine sets it to the newest output of that type in the save folder,
and the recording keeps which one it was among its parameters.

Open recordings collect in the **library**. Panels show what's in the library
and let you act on it, which sets more program inputs, and the loop repeats.

```
 ProgramInputs ──▶ Run ──▶ Recording ──▶ Library ──▶ panels show it
       ▲                   (its outputs)               │
       │                                               │
       └────────────── panels set program inputs ◀─────┘
```

## The collections

A **collection** is something the app keeps in memory while it runs, holding
the current set of one kind of thing. There are three:
- **Device inventory:** the hardware.
- **ProgramInputs:** every setting's current value.
- **Library:** the open recordings.

Any part of the app can look in a collection, change it through its own
operations, and be told when it changes. Collections are the only place parts
of the app meet.

## The pieces

### Running

| Piece | What it is |
|---|---|
| **Device** | A piece of hardware the microscope has: its identity, its settings (a `DeviceConfig`, whose fields each carry a `Field`) and maybe a connection. |
| **Program** | One kind of experiment: the devices it needs, the program inputs it reads, which of them it holds `fixed` and which sidecar inputs it `saves`, the outputs it fills and the runners that can start it. It has two phases: `preflight` says what else a run of it needs before it can start, and `run` does the work. |
| **PreflightContext** | What a program's `preflight` sees of a run about to start: the save folder and the recordings saved there, and the program input values. What every run needs is judged by the engine, not here. |
| **RunContext** | What a running program is handed for one part of its recording: its inputs (each live one as it is now, each fixed one as the part began), its devices, the part's outputs, status and cancel. |
| **Runner** | A way to start a program, such as once, continuously, or armed until a pixel is picked. The program declares it. It may offer the user a `Control` through its `RunnerContext`. Core says only that a control exists: what it is, such as a button or a toggle, is its type, and the panel showing the program draws each by its type. A runner may watch program inputs. |

A run is not a piece of core: it is the engine executing one recording.

### Program inputs: user → program

| Piece | What it is |
|---|---|
| **ProgramInput** | The declaration of one value a program reads: a key, a default, a `Field`, and whether a session restores it. **One key means one value everywhere.** The key names the value itself, never a group or a program, and is declared once with `declare`. A second declaration of a key fails. Every program and panel that uses the value imports that one declaration. |
| **SidecarProgramInput** | A program input whose value can be written to a file of its own beside a recording (its `InputFile`), declared with `declare_sidecar`. It never goes in a recording's metadata; a program that reads it chooses whether to save it. Only these can be listed in a program's `saves`. |
| **Field** | The rules a value follows: how it is checked (`coerce`), saved (`encode`) and loaded (`decode`). Bad values raise `ParameterError`. How a value is edited on screen is not part of its rules. |
| **ProgramInputs** | The collection of current values, by key. Any part of the app may read a value, set one (checked by its `Field`) or subscribe. It is saved with the session, except inputs declared `restored=False`, which start at their default each launch. |
| **ProgramInputValues** | A set of program input values, read as `values[SOME_INPUT]`: what a run about to start would be given, or what a recording's parameters hold. Both it and a running program's `ctx.inputs` are an `InputReader`. |

A program lists its inputs flat. It may also lay them out in `cards` for the
Acquisition panel, which is screen layout only: a card never appears in a
key, a session or a recording. An input on no card gets no row, and with no
cards every input is shown.

### Program outputs: program → user

| Piece | What it is |
|---|---|
| **Recording** | What one run produced: what made it (program, name, start time), its parts (each a `RecordingPart`: the input values and devices it ran with, and the outputs it filled), where it is saved (or nothing, when unsaved), its storage, its note, whether it is finished, and its program outputs. Two outputs are of the same recording when their `recording` is the same object. Its folder is its Experiment. |
| **ProgramOutput** | One named part of a recording, of one type. Each type is a subclass that says what it holds, how programs add to it and how panels read it, keeps all of it in its recording's storage, and takes it back from there in `restore` when a recording is opened from disk. Many programs may fill the same type. Types register in `program_output_registry`, which is how a recording on disk finds them again. |
| **Storage** | Where one recording keeps what its outputs hold: memory, or its files. Each output keeps facts, lines, and stacks of pictures and other arrays there under its own name. A `Stack` is arrays kept one after another, each read back alone. Core says only what a storage does; the engine has the two there are. |
| **Library** | The recordings that are open: acquired now, or loaded from disk. Nothing else. You can add one, close one, list them, and subscribe. |

### Views

| Piece | What it is |
|---|---|
| **Panel** | A dock widget: something the user sees and acts in. It reads the collections and calls their operations. The Acquisition panel is one like any other. What a panel shows, and how it picks what to show, is its own business. |

## The rules

1. **Data flows one way.** Only a run, or loading a recording, creates a
   `Recording`.
2. **Panels and programs never call each other.** They meet only through the
   collections.
3. **Every panel is equal.** None is special in code. The app hands each
   panel the collections it needs.
4. **Working state and screen state are separate.** Working state is what the
   app is: the collections, and where runs save. Screen state is only how it's
   shown: dock layout, zoom, which program a panel shows. The session saves
   them separately.

## Where the specific things live

Each kind of thing registers through the registry in the file that defines
its base, in core or, for panels, in `utils/widgets/`. Nothing else lists them.

| To add | Put it in | Registers with |
|---|---|---|
| A device | `plugins/devices/` | `device_registry` |
| A program | `plugins/programs/` | `program_registry` |
| A program input, shared by programs and panels | the file of its subject in `plugins/program_io/inputs/`; a value type it holds in `inputs/values/` | `declare`, or `declare_sidecar` |
| A file format, like TIFF pages or a growing `.npy` | `utils/file_formats/` | (none: the storage of files and sidecar inputs call it directly) |
| A type of program output | `plugins/program_io/outputs/`, one file each | `program_output_registry` |
| A kind of thing a storage keeps, or a place to keep it | `core/storage.py`, and both storages in `engine/data_library/` | (none: the engine gives each recording its storage) |
| A panel showing program outputs | `plugins/panels/` | `data_panel_registry` (`utils/widgets/data_panel.py`) |
| A device's own panel | beside its device in `plugins/devices/` | `device_panel_registry` (`utils/widgets/device_panel.py`) |
| A common value rule, like a whole number or a choice | `utils/value_rules/` | (none: inputs and device settings use them directly) |
| The on-screen editor of a kind of `Field` | beside that `Field` | `editor_for` (`utils/widgets/editors.py`) |
| A kind of runner `Control`, like a button or a toggle | `utils/controls.py` | its view, with `control_view_for` (`utils/widgets/control_views.py`) |

The bases panels build on live in `utils/widgets/`: `DataPanel` with its
`SourcePicker`, and `DevicePanel`, given its device and a `DeviceLink` to it.
A `DataPanel` is also given a `StageLink`, the one thing it may do to hardware
outside a run: send the XY stage somewhere. It never sees the device, and the
engine refuses the move while a run holds the stage.
Each keeps its own registry, since each is built from different collections.

## The files

| File | Holds |
|---|---|
| `registry.py` | `Registry` |
| `device.py` | `Device` + `device_registry`, and `DeviceConfig`, whose fields carry their `Field` |
| `program.py` | `Program`, `PreflightContext`, `RunContext` + `program_registry` |
| `runner.py` | `Runner`, `RunnerContext`, `Control` |
| `program_input.py` | `ProgramInput` + `declare`, `SidecarProgramInput` + `declare_sidecar`, `InputFile`, `Field`, `InputReader`, `ProgramInputValues`, `ProgramInputs` |
| `recording.py` | `Recording`, `RecordingPart` |
| `program_output.py` | `ProgramOutput` + `program_output_registry` |
| `storage.py` | `Storage`, `Stack`, `StorageError` |
| `library.py` | `Library` |
| `panels.py` | `Panel`. The only file here that uses Qt. |
