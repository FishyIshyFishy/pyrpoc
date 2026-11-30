"""What a run is set to, read from its program inputs: the scan's geometry and volts, the
camera, FLIM's histograms and lines, the delay sweep, the focus search and widefield imaging."""

from __future__ import annotations

from .camera import CameraSettings
from .scan import (
    SCAN_GEOMETRY_INPUTS,
    FocusSearch,
    ScanGeometry,
    TriggerLines,
    rate_hz,
    values_from_parameters,
)
from .spectroscopy import DelaySweep, HistogramSettings, SplitWindows
from .widefield import (
    WIDEFIELD_CHANNEL,
    WIDEFIELD_FRAME_INPUTS,
    WIDEFIELD_FRAME_SHAPE,
    frame_settings,
)

__all__ = [
    "SCAN_GEOMETRY_INPUTS",
    "WIDEFIELD_CHANNEL",
    "WIDEFIELD_FRAME_INPUTS",
    "WIDEFIELD_FRAME_SHAPE",
    "CameraSettings",
    "DelaySweep",
    "FocusSearch",
    "HistogramSettings",
    "ScanGeometry",
    "SplitWindows",
    "TriggerLines",
    "rate_hz",
    "frame_settings",
    "values_from_parameters",
]
