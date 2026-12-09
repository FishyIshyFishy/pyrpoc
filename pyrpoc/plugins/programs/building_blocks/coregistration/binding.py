"""The scanner coregistration bound to a run: each scanner calibrated against the stage, the
secondary's scale and flips from the two, and the file they are written to."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, replace

import numpy as np

from pyrpoc.core.program import RunContext
from pyrpoc.core.program_input import InputReader
from pyrpoc.core.program_output import ProgramOutput
from pyrpoc.plugins.devices import DualGalvo
from pyrpoc.plugins.program_io.inputs import (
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
from pyrpoc.plugins.programs.building_blocks.settings import ScanGeometry

from ..functions.dual_galvo_raster import beyond_limit, swept_corners
from ..multisite import RigMicroscope, calibrate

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


@dataclass(frozen=True)
class ScannerMeasured:
    """One scanner's calibration against the stage, how well each axis is known, and the AO
    channels and scan it was measured with."""

    calibration: GalvoCalibration
    precision: dict[str, AxisPrecision]
    ao_channels: tuple[int, ...]
    scan: ScanGeometry

    def to_dict(self) -> dict:
        return {
            "channel": self.calibration.channel,
            "um_per_volt_fast": self.calibration.um_per_volt_x,
            "um_per_volt_slow": self.calibration.um_per_volt_y,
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
    ctx: RunContext, scanner: str, ao_channels: tuple[int, ...], scan: ScanGeometry
) -> ScannerMeasured:
    """Calibrate the scanner on ``ao_channels`` against the stage with ``scan``, on whichever
    analog input shows its view best."""
    scope = RigMicroscope(ctx, ao_channels)
    sink = ScannerOutputs(ctx, scanner, scope.channel_labels)
    return ScannerMeasured(calibrate(scope, scan, sink), sink.precision, ao_channels, scan)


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
    """The secondary's fast and then slow channel against the primary's same axis."""
    p, s = primary, secondary
    return (
        AxisRatio.of(
            (p.calibration.um_per_volt_x, p.precision["x"].uncertainty),
            (s.calibration.um_per_volt_x, s.precision["x"].uncertainty),
        ),
        AxisRatio.of(
            (p.calibration.um_per_volt_y, p.precision["y"].uncertainty),
            (s.calibration.um_per_volt_y, s.precision["y"].uncertainty),
        ),
    )


def coregistration_file(
    primary: ScannerMeasured, secondary: ScannerMeasured, centre_v: tuple[float, float]
) -> ScannerCoregistration:
    """What the file holds: the values to enter, None where not measured yet, how well they are
    known, and what each scanner measured."""
    fast, slow = axis_ratios(primary, secondary)
    turned = np.subtract(secondary.rotation_degrees(), primary.rotation_degrees())
    parameters = {
        SECONDARY_SCALE_FAST.key: fast.scale,
        SECONDARY_SCALE_SLOW.key: slow.scale,
        SECONDARY_OFFSET_FAST_V.key: None,
        SECONDARY_OFFSET_SLOW_V.key: None,
        SECONDARY_FLIP_FAST.key: fast.flip,
        SECONDARY_FLIP_SLOW.key: slow.flip,
        SECONDARY_SWAP_AXES.key: False,
        SECONDARY_FAST_LAG_US.key: None,
        SECONDARY_EXTRA_LEFT_FACTOR.key: None,
    }
    quality: dict[str, float | None] = {
        "scale_uncertainty_fast": fast.uncertainty,
        "scale_uncertainty_slow": slow.uncertainty,
        "off_axis_degrees": float(np.max(np.abs(turned))),
    }
    measurements = {"primary": primary.to_dict(), "secondary": secondary.to_dict()}
    taken_with = {
        "scan": asdict(primary.scan),
        "secondary_centre_v": list(centre_v),
        "ao_channels": {
            "primary": list(primary.ao_channels),
            "secondary": list(secondary.ao_channels),
        },
    }
    return ScannerCoregistration(parameters, quality, measurements, taken_with)


def result_text(fast: AxisRatio, slow: AxisRatio) -> str:
    """The result in one line, such as "scale 1.093 / 1.166, flip slow"."""
    flips = [name for name, ratio in (("fast", fast), ("slow", slow)) if ratio.flip]
    flipped = f"flip {' and '.join(flips)}" if flips else "no flip"
    return f"scale {fast.scale:.3f} / {slow.scale:.3f}, {flipped}"


def secondary_centre(inputs: InputReader) -> tuple[float, float]:
    return (inputs[SECONDARY_CENTRE_FAST_V], inputs[SECONDARY_CENTRE_SLOW_V])


def centred(scan: ScanGeometry, centre_v: tuple[float, float]) -> ScanGeometry:
    """``scan`` centred on ``centre_v``, in the secondary's own volts: nothing relates it to the
    primary yet."""
    return replace(scan, fast_axis_offset=centre_v[0], slow_axis_offset=centre_v[1])


def calibration_beyond_limit(inputs: InputReader) -> list[str]:
    """What each scanner's calibration scan needs to stay within the AO range."""
    scan = ScanGeometry.from_inputs(inputs)
    secondary_scan = centred(scan, secondary_centre(inputs))
    return [
        *beyond_limit("primary", "scan", *swept_corners(scan, scan.extra_left, 0.0)),
        *beyond_limit("secondary", "scan", *swept_corners(secondary_scan, scan.extra_left, 0.0)),
    ]


def run_coregistration(ctx: RunContext) -> None:
    """Calibrate the primary over the scan as entered and the secondary over the same scan
    centred where the inputs say, then write the secondary relative to the primary."""
    scan = ScanGeometry.from_inputs(ctx.inputs)
    dual = ctx.devices[DualGalvo]
    centre_v = secondary_centre(ctx.inputs)
    primary = measure_scanner(ctx, "primary", dual.ao_channels(True, False), scan)
    secondary_scan = centred(scan, centre_v)
    secondary = measure_scanner(ctx, "secondary", dual.ao_channels(False, True), secondary_scan)
    ctx.output("coregistration", ScannerCoregistrationOutput).set(
        coregistration_file(primary, secondary, centre_v)
    )
    ctx.status(result_text(*axis_ratios(primary, secondary)))
