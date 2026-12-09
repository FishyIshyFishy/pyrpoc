"""The scanner coregistration bound to a run: each scanner calibrated against the stage, then
timed and placed on the other, and the file the result is written to."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field, replace
from typing import Any

import numpy as np

from pyrpoc.core.program import RunContext
from pyrpoc.core.program_input import InputReader
from pyrpoc.core.program_output import ProgramOutput
from pyrpoc.plugins.devices import DualGalvo
from pyrpoc.plugins.program_io.inputs import (
    AI_CHANNELS,
    SECONDARY_CENTRE_FAST_V,
    SECONDARY_CENTRE_SLOW_V,
    SECONDARY_EXTRA_LEFT_FACTOR,
    SECONDARY_FAST_LAG_US,
    SECONDARY_FLIP_FAST,
    SECONDARY_FLIP_SLOW,
    SECONDARY_OFFSET_FAST_V,
    SECONDARY_OFFSET_SLOW_V,
    SECONDARY_SCALE_FAST,
    SECONDARY_SCALE_SLOW,
    SECONDARY_SWAP_AXES,
)
from pyrpoc.plugins.program_io.outputs import (
    AxisPrecision,
    CalibrationEvent,
    CalibrationLogOutput,
    GalvoCalibration,
    ImageOutput,
    ScannerCoregistration,
    ScannerCoregistrationOutput,
)
from pyrpoc.plugins.programs.building_blocks.settings import (
    Coregistration,
    ScanGeometry,
    Scanners,
    rate_hz,
)

from ..functions.dual_galvo_raster import beyond_limit, dual_raster, swept_corners
from ..functions.galvo_raster import ai_labels
from ..multisite import RigMicroscope, axes_swapped, calibrate
from .analysis import LagLine
from .measuring import (
    PRIMARY_ALONE,
    SECONDARY_ALONE,
    Alone,
    CoregistrationError,
    DualRig,
    centred_on,
    check,
    find_offset,
    measure_lag,
    measure_lead_in,
    own_frame,
)

# What a coregistration fills: the result, every frame each scanner looked at, and what it did.
COREGISTRATION_EMITS: dict[str, type[ProgramOutput]] = {
    "coregistration": ScannerCoregistrationOutput,
    "primary view": ImageOutput,
    "secondary view": ImageOutput,
    "log": CalibrationLogOutput,
}


class ScannerOutputs:
    """One scanner's view and the run's log, as that scanner's calibration sink. Each event is
    also the run's status, naming the scanner; each axis's precision is kept for the file."""

    def __init__(self, ctx: RunContext, scanner: str, channels: list[str]):
        self.ctx = ctx
        self.scanner = scanner
        self.channels = channels
        self.view = ctx.output(f"{scanner} view", ImageOutput)
        self.events = ctx.output("log", CalibrationLogOutput)
        self.precision: dict[str, AxisPrecision] = {}

    def show(self, frame: np.ndarray) -> None:
        self.view.add(frame, self.channels)

    def log(self, event: CalibrationEvent) -> None:
        self.events.log(event)
        self.ctx.status(f"{self.scanner}: {event.text()}")
        if isinstance(event, AxisPrecision):
            self.precision[event.axis] = event


class RunRig:
    """The run's dual galvo, scanning with either scanner or both and showing each frame in the
    view of the scanner it is about."""

    def __init__(self, ctx: RunContext):
        self.ctx = ctx
        self.channel_labels = ai_labels(ctx.inputs[AI_CHANNELS])

    def frame(
        self, scan: ScanGeometry, scanners: Scanners, coregistration: Coregistration
    ) -> np.ndarray:
        self.ctx.check_cancel()
        frame = dual_raster(self.ctx, scan, scanners, coregistration).frame()
        view = "primary view" if scanners.primary else "secondary view"
        self.ctx.output(view, ImageOutput).add(frame, self.channel_labels)
        return frame

    def say(self, text: str) -> None:
        self.ctx.status(text)


@dataclass(frozen=True)
class ScannerMeasured:
    """One scanner's calibration against the stage, how well each axis is known, the AO
    channels and scan it was measured with, and whether those channels were crossed, so that
    its x measured its slow channel."""

    calibration: GalvoCalibration
    precision: dict[str, AxisPrecision]
    ao_channels: tuple[int, ...]
    scan: ScanGeometry
    swapped: bool

    def um_per_volt(self) -> tuple[float, float]:
        """Its fast and then slow channel's signed µm per volt."""
        x, y = self.calibration.um_per_volt_x, self.calibration.um_per_volt_y
        return (y, x) if self.swapped else (x, y)

    def to_dict(self) -> dict[str, Any]:
        fast, slow = self.um_per_volt()
        return {
            "channel": self.calibration.channel,
            "um_per_volt_fast": fast,
            "um_per_volt_slow": slow,
            "points": [asdict(point) for point in self.calibration.points],
        }

    def rotation_degrees(self) -> tuple[float, float]:
        """How far the scanner's frame is turned from the stage's, in degrees, as its x and
        then its y moves measured it."""
        # The image's angle off the axis is in this scanner's pixels; each pixel's µm, signed,
        # puts it on the dish, where both scanners' angles can be compared.
        scan, cal = self.scan, self.calibration
        um_x = 2.0 * scan.fast_axis_amplitude / scan.x_pixels * cal.um_per_volt_x
        um_y = 2.0 * scan.slow_axis_amplitude / scan.y_pixels * cal.um_per_volt_y
        tan_x = math.tan(math.radians(self.precision["x"].degrees_off_axis))
        tan_y = math.tan(math.radians(self.precision["y"].degrees_off_axis))
        return (
            math.degrees(math.atan(-tan_x * um_y / um_x)),
            math.degrees(math.atan(tan_y * um_x / um_y)),
        )


def measure_scanner(
    ctx: RunContext,
    scanner: str,
    ao_channels: tuple[int, ...],
    scan: ScanGeometry,
    swapped: bool,
) -> ScannerMeasured:
    """Calibrate the scanner on ``ao_channels`` against the stage with ``scan``, on whichever
    analog input shows its view best."""
    scope = RigMicroscope(ctx, ao_channels)
    sink = ScannerOutputs(ctx, scanner, scope.channel_labels)
    calibration = calibrate(scope, scan, sink)
    return ScannerMeasured(calibration, sink.precision, ao_channels, scan, swapped)


def centred(scan: ScanGeometry, centre_v: tuple[float, float]) -> ScanGeometry:
    """``scan`` centred on ``centre_v``, in the secondary's own volts: nothing relates it to the
    primary yet."""
    return replace(scan, fast_axis_offset=centre_v[0], slow_axis_offset=centre_v[1])


def measure_secondary(
    ctx: RunContext, dual: DualGalvo, scan: ScanGeometry, centre_v: tuple[float, float]
) -> ScannerMeasured:
    """The secondary calibrated against the stage, first finding whether its fast channel
    follows the stage's y; if so its channels are crossed, so the calibration sees it as
    unswapped."""
    channels = dual.ao_channels(False, True)
    probe = RigMicroscope(ctx, channels)
    sink = ScannerOutputs(ctx, "secondary", probe.channel_labels)
    swapped = axes_swapped(probe, centred(scan, centre_v), sink)
    if swapped:
        ctx.status("secondary: its fast channel follows the primary's slow axis")
        channels, centre_v = channels[::-1], (centre_v[1], centre_v[0])
    return measure_scanner(ctx, "secondary", channels, centred(scan, centre_v), swapped)


@dataclass(frozen=True)
class AxisRatio:
    """The secondary's volts per primary volt along one axis, whether it runs the other way,
    and how well the scale is known."""

    scale: float
    flip: bool
    uncertainty: float

    @classmethod
    def of(cls, primary: tuple[float, float], secondary: tuple[float, float]) -> AxisRatio:
        """From each scanner's signed µm per volt along the axis and its fractional
        uncertainty."""
        ratio = primary[0] / secondary[0]
        return cls(abs(ratio), ratio < 0, abs(ratio) * math.hypot(primary[1], secondary[1]))


def axis_ratios(
    primary: ScannerMeasured, secondary: ScannerMeasured
) -> tuple[AxisRatio, AxisRatio]:
    """The secondary's fast and then slow channel against the primary axis each follows."""
    p, s = primary, secondary
    along_x = AxisRatio.of(
        (p.calibration.um_per_volt_x, p.precision["x"].uncertainty),
        (s.calibration.um_per_volt_x, s.precision["x"].uncertainty),
    )
    along_y = AxisRatio.of(
        (p.calibration.um_per_volt_y, p.precision["y"].uncertainty),
        (s.calibration.um_per_volt_y, s.precision["y"].uncertainty),
    )
    # Crossed, the secondary's x was its slow channel, which follows the primary's fast axis.
    return (along_y, along_x) if s.swapped else (along_x, along_y)


@dataclass
class Found:
    """What a coregistration has measured so far: each scanner against the stage, then each
    one's lag and lead-in, then the offset and how well it all holds."""

    primary: ScannerMeasured
    secondary: ScannerMeasured
    centre_v: tuple[float, float]
    lags: dict[str, LagLine] = field(default_factory=dict)
    lead_ins: dict[str, int] = field(default_factory=dict)
    offsets_v: tuple[float, float] | None = None
    checked: dict[str, object] = field(default_factory=dict)

    @property
    def ratios(self) -> tuple[AxisRatio, AxisRatio]:
        return axis_ratios(self.primary, self.secondary)

    @property
    def lag_us(self) -> float | None:
        if len(self.lags) < 2:
            return None
        return self.lags["secondary"].lag_us - self.lags["primary"].lag_us

    @property
    def extra_left_factor(self) -> float | None:
        if len(self.lead_ins) < 2:
            return None
        # Never below 1: the line's lead-in is the longer of the two anyway.
        return max(1.0, self.lead_ins["secondary"] / self.lead_ins["primary"])

    def coregistration(self) -> Coregistration:
        """The coregistration measured so far, what is not yet measured neutral."""
        fast, slow = self.ratios
        offsets = self.offsets_v or (0.0, 0.0)
        factor = self.extra_left_factor or 1.0
        return Coregistration(
            scale_fast=fast.scale,
            scale_slow=slow.scale,
            offset_fast_v=offsets[0],
            offset_slow_v=offsets[1],
            fast_lag_us=self.lag_us or 0.0,
            extra_left_factor=factor,
            flip_fast=fast.flip,
            flip_slow=slow.flip,
            swap_axes=self.secondary.swapped,
        )

    def detector_channels(self, labels: list[str]) -> tuple[int, int]:
        """Each scanner's detector, as found by its calibration, as an index into ``labels``."""
        return (
            labels.index(self.primary.calibration.channel),
            labels.index(self.secondary.calibration.channel),
        )


def own_scan(found: Found, scan: ScanGeometry) -> ScanGeometry:
    """``scan`` as the secondary alone takes it in its own volts: centred where the inputs say,
    spanning what it spans when it follows the primary."""
    fast, slow = found.ratios
    if found.secondary.swapped:
        centre_v, scales = (found.centre_v[1], found.centre_v[0]), (slow.scale, fast.scale)
    else:
        centre_v, scales = found.centre_v, (fast.scale, slow.scale)
    return replace(
        centred(scan, centre_v),
        fast_axis_amplitude=scan.fast_axis_amplitude * scales[0],
        slow_axis_amplitude=scan.slow_axis_amplitude * scales[1],
    )


def alones(found: Found, scan: ScanGeometry, labels: list[str]) -> tuple[Alone, Alone]:
    """Each scanner scanning by itself, read on its own detector."""
    channels = found.detector_channels(labels)
    return (
        Alone("primary", PRIMARY_ALONE, own_frame(False), scan, channels[0]),
        Alone(
            "secondary",
            SECONDARY_ALONE,
            own_frame(found.secondary.swapped),
            own_scan(found, scan),
            channels[1],
        ),
    )


def time_and_place(rig: DualRig, found: Found, scan: ScanGeometry, sample_rate_hz: float) -> None:
    """Each scanner's lag and lead-in, then the offset that lays the secondary's image on the
    primary's, and how well that holds, into ``found`` as each is measured."""
    each = alones(found, scan, rig.channel_labels)
    for alone in each:
        found.lags[alone.name] = measure_lag(rig, alone, sample_rate_hz)
    for alone in each:
        found.lead_ins[alone.name] = measure_lead_in(rig, alone)
    # With the lead-in the primary needs, as the program will scan once Extra Steps Left is set
    # to it.
    working = replace(scan, extra_left=found.lead_ins["primary"])
    start = centred_on(working, found.coregistration(), found.centre_v)
    channels = found.detector_channels(rig.channel_labels)
    placed, _ = find_offset(rig, working, start, channels, sample_rate_hz)
    found.offsets_v = (float(placed.offset_fast_v), float(placed.offset_slow_v))
    found.checked = check(rig, working, placed, channels)


def parameters(found: Found) -> dict[str, Any]:
    """The values to enter, by program input key, None where not measured."""
    fast, slow = found.ratios
    offsets = found.offsets_v or (None, None)
    return {
        SECONDARY_SCALE_FAST.key: fast.scale,
        SECONDARY_SCALE_SLOW.key: slow.scale,
        SECONDARY_OFFSET_FAST_V.key: offsets[0],
        SECONDARY_OFFSET_SLOW_V.key: offsets[1],
        SECONDARY_FLIP_FAST.key: fast.flip,
        SECONDARY_FLIP_SLOW.key: slow.flip,
        SECONDARY_SWAP_AXES.key: found.secondary.swapped,
        SECONDARY_FAST_LAG_US.key: found.lag_us,
        SECONDARY_EXTRA_LEFT_FACTOR.key: found.extra_left_factor,
    }


def quality(found: Found) -> dict[str, Any]:
    """How well the values are known, and how far the model holds across the field."""
    fast, slow = found.ratios
    turned = np.subtract(found.secondary.rotation_degrees(), found.primary.rotation_degrees())
    lags = found.lags
    from_lags = None
    if len(lags) == 2 and lags["primary"].lag_us > 0:
        # A lead-in is the time a mirror takes to settle, so it should scale as the lag does.
        from_lags = lags["secondary"].lag_us / lags["primary"].lag_us
    return {
        "scale_uncertainty_fast": fast.uncertainty,
        "scale_uncertainty_slow": slow.uncertainty,
        "off_axis_degrees": float(np.max(np.abs(turned))),
        "extra_left_factor_from_lags": from_lags,
        **found.checked,
    }


def measurements(found: Found) -> dict[str, Any]:
    """What each scanner measured: against the stage, and its own lag and lead-in."""
    measured = {}
    for name, scanner in (("primary", found.primary), ("secondary", found.secondary)):
        lag = found.lags.get(name)
        measured[name] = {
            **scanner.to_dict(),
            "lag_us": None if lag is None else lag.lag_us,
            "lag_residual_px": None if lag is None else lag.residual_px,
            "lead_in_px": found.lead_ins.get(name),
        }
    return measured


def coregistration_file(found: Found) -> ScannerCoregistration:
    """What the file holds: the values to enter, how well they are known, what each scanner
    measured, and what with."""
    taken_with = {
        "scan": asdict(found.primary.scan),
        "secondary_centre_v": list(found.centre_v),
        "ao_channels": {
            "primary": list(found.primary.ao_channels),
            "secondary": list(found.secondary.ao_channels),
        },
    }
    return ScannerCoregistration(parameters(found), quality(found), measurements(found), taken_with)


def result_text(found: Found) -> str:
    """The result in one line, such as "scale 1.093 / 1.166, flip slow"."""
    fast, slow = found.ratios
    flips = [name for name, ratio in (("fast", fast), ("slow", slow)) if ratio.flip]
    turned = ["swap"] if found.secondary.swapped else []
    if flips:
        turned.append(f"flip {' and '.join(flips)}")
    return f"scale {fast.scale:.3f} / {slow.scale:.3f}, {', '.join(turned) or 'no flip'}"


def secondary_centre(inputs: InputReader) -> tuple[float, float]:
    return (inputs[SECONDARY_CENTRE_FAST_V], inputs[SECONDARY_CENTRE_SLOW_V])


def calibration_beyond_limit(inputs: InputReader) -> list[str]:
    """What each scanner's calibration scan needs to stay within the AO range."""
    scan = ScanGeometry.from_inputs(inputs)
    secondary_scan = centred(scan, secondary_centre(inputs))
    return [
        *beyond_limit("primary", "scan", *swept_corners(scan, scan.extra_left, 0.0)),
        *beyond_limit("secondary", "scan", *swept_corners(secondary_scan, scan.extra_left, 0.0)),
    ]


def run_coregistration(ctx: RunContext) -> None:
    """Calibrate each scanner against the stage, time each, then place the secondary on the
    primary by their detectors' outlines, and write the result. A step that fails still writes
    what came before it."""
    scan = ScanGeometry.from_inputs(ctx.inputs)
    dual = ctx.devices[DualGalvo]
    centre_v = secondary_centre(ctx.inputs)
    primary = measure_scanner(ctx, "primary", dual.ao_channels(True, False), scan, False)
    found = Found(primary, measure_secondary(ctx, dual, scan, centre_v), centre_v)
    output = ctx.output("coregistration", ScannerCoregistrationOutput)
    try:
        time_and_place(RunRig(ctx), found, scan, rate_hz(ctx.inputs))
    except CoregistrationError:
        output.set(coregistration_file(found))
        raise
    output.set(coregistration_file(found))
    ctx.status(result_text(found))
