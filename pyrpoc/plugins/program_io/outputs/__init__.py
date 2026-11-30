"""The types of program output programs fill, each with the files it is saved in. Importing
this package registers them all."""

from __future__ import annotations

from .calibration_log import (
    AxisMeasured,
    AxisMeasuring,
    AxisPrecision,
    CalibrationEvent,
    CalibrationLogOutput,
    FeatureFound,
    StageMoved,
)
from .camera_stack import CameraStackOutput, FrameTiming, StackLayout
from .focus_stack import FocusResult, FocusStackOutput, FocusStep
from .galvo_calibration import CalibrationPoint, GalvoCalibration, GalvoCalibrationOutput
from .histogram import HistogramOutput
from .hyperspectral import HyperspectralOutput
from .image import ImageOutput
from .latest_frame import LatestFrameOutput
from .log import LogEvent, LogOutput, event_from_dict, event_to_dict
from .loop_events import (
    LOOP_EVENTS,
    FocusChecked,
    FocusingAtUnit,
    FocusingBeside,
    FocusNotFound,
    LoopActivity,
    LoopEvent,
    LoopFinished,
    LoopResumed,
    LoopStarted,
    Measured,
    MovingToUnit,
    RoutineEnded,
    RoutineFailed,
    RunNowAsked,
    ScanningUnit,
    StepDue,
    UnitEdited,
    UnitJoined,
    UnitLeft,
    UnitPaused,
    UnitRefused,
    UnitResumed,
    UnitScanned,
)
from .loop_log import LoopLogOutput
from .loop_view import LoopFold, LoopView, QueueEntry, Series, UnitState, UnitView
from .mosaic import MosaicOutput, MosaicTile, Placement
from .samples import SamplesOutput
from .spectrum import SpectrumOutput
from .spectrum_series import SpectrumSeriesOutput
from .survey import (
    FocusDrift,
    FocusPlane,
    MotionRate,
    SurveyFinding,
    SurveyOutput,
    SurveyTile,
)
from .survey_log import (
    FocusDriftMeasured,
    FocusWidened,
    MotionMeasured,
    MotionRevisiting,
    Stitching,
    SurveyEnded,
    SurveyEvent,
    SurveyLogOutput,
    TileFocusing,
    TileTaken,
    TileVisiting,
)
from .unit_frames import FrameTag, UnitFramesOutput
from .units import Outline, Unit, UnitRecord, UnitsOutput

__all__ = [
    "LOOP_EVENTS",
    "AxisMeasured",
    "AxisPrecision",
    "AxisMeasuring",
    "CameraStackOutput",
    "FrameTiming",
    "LatestFrameOutput",
    "StackLayout",
    "CalibrationEvent",
    "CalibrationLogOutput",
    "FeatureFound",
    "FocusingAtUnit",
    "FocusingBeside",
    "FocusNotFound",
    "LogEvent",
    "LogOutput",
    "LoopActivity",
    "MotionMeasured",
    "FocusDrift",
    "FocusDriftMeasured",
    "MotionRevisiting",
    "MovingToUnit",
    "ScanningUnit",
    "StageMoved",
    "Stitching",
    "SurveyEnded",
    "SurveyEvent",
    "SurveyLogOutput",
    "FocusWidened",
    "TileFocusing",
    "TileTaken",
    "TileVisiting",
    "event_from_dict",
    "event_to_dict",
    "FocusChecked",
    "LoopFinished",
    "LoopResumed",
    "LoopStarted",
    "Measured",
    "Outline",
    "RoutineEnded",
    "RoutineFailed",
    "RunNowAsked",
    "Series",
    "StepDue",
    "UnitEdited",
    "UnitJoined",
    "UnitLeft",
    "UnitPaused",
    "UnitRecord",
    "UnitRefused",
    "UnitResumed",
    "UnitScanned",
    "UnitState",
    "CalibrationPoint",
    "FocusPlane",
    "FrameTag",
    "GalvoCalibration",
    "GalvoCalibrationOutput",
    "LoopEvent",
    "LoopLogOutput",
    "LoopFold",
    "LoopView",
    "MotionRate",
    "Placement",
    "QueueEntry",
    "SurveyFinding",
    "SurveyOutput",
    "SurveyTile",
    "Unit",
    "UnitFramesOutput",
    "UnitsOutput",
    "UnitView",
    "FocusResult",
    "FocusStackOutput",
    "FocusStep",
    "HistogramOutput",
    "HyperspectralOutput",
    "ImageOutput",
    "MosaicOutput",
    "MosaicTile",
    "SamplesOutput",
    "SpectrumOutput",
    "SpectrumSeriesOutput",
]
