"""What a run is set to, read from its program inputs: the scan's geometry and volts, the
second scanner relative to the first, the analog inputs' range, the camera, FLIM's histograms
and lines, the delay sweep and the focus search."""

from __future__ import annotations

from .camera import CameraSettings
from .coregistration import COREGISTRATION_INPUTS, Coregistration, Scanners
from .scan import (
    SCAN_GEOMETRY_INPUTS,
    AiRange,
    FocusSearch,
    ScanGeometry,
    TriggerLines,
    rate_hz,
    values_from_parameters,
)
from .spectroscopy import DelaySweep, HistogramSettings, SplitWindows

__all__ = [
    "COREGISTRATION_INPUTS",
    "SCAN_GEOMETRY_INPUTS",
    "AiRange",
    "CameraSettings",
    "Coregistration",
    "DelaySweep",
    "FocusSearch",
    "HistogramSettings",
    "ScanGeometry",
    "Scanners",
    "SplitWindows",
    "TriggerLines",
    "rate_hz",
    "values_from_parameters",
]
