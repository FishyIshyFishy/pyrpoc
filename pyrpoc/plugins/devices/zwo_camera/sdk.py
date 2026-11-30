"""The ZWO ASI camera SDK (``ASICamera2.dll``) over ctypes: one DLL per process, cameras opened by
index. ``Backend`` is the camera as the session drives it, here or simulated."""

from __future__ import annotations

import ctypes
import functools
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np

from pyrpoc.core.device import DeviceError

# ``pyrpoc/utils/assets/sdks``, reached from ``pyrpoc``, three folders up.
DLL_PATH = Path(__file__).resolve().parents[3] / "utils" / "assets" / "sdks" / "ASICamera2.dll"

IMG_RAW8 = 0
IMG_RAW16 = 2
SUCCESS = 0
TIMEOUT = 11
# Closes the list of modes a camera supports.
MODE_END = -1

ERRORS = {
    1: "invalid camera index",
    2: "invalid camera id",
    3: "invalid control",
    4: "camera closed",
    5: "camera removed (USB disconnected?)",
    6: "invalid path",
    7: "invalid file format",
    8: "invalid size",
    9: "invalid image type",
    10: "outside the sensor",
    11: "timed out",
    12: "invalid sequence",
    13: "buffer too small",
    14: "video mode active",
    15: "exposure in progress",
    16: "general SDK error",
    17: "invalid mode",
}

TRIGGER_MODES = {
    0: "normal (free-running)",
    1: "software trigger (edge)",
    2: "hardware trigger, rising edge",
    3: "hardware trigger, falling edge",
    4: "software trigger (level)",
    5: "hardware trigger, high level",
    6: "hardware trigger, low level",
}


class ZwoError(DeviceError):
    """A ZWO SDK call failed, or the camera stopped answering."""


class CameraInfoStruct(ctypes.Structure):
    _fields_ = [
        ("Name", ctypes.c_char * 64),
        ("CameraID", ctypes.c_int),
        ("MaxHeight", ctypes.c_long),
        ("MaxWidth", ctypes.c_long),
        ("IsColorCam", ctypes.c_int),
        ("BayerPattern", ctypes.c_int),
        ("SupportedBins", ctypes.c_int * 16),
        ("SupportedVideoFormat", ctypes.c_int * 8),
        ("PixelSize", ctypes.c_double),
        ("MechanicalShutter", ctypes.c_int),
        ("ST4Port", ctypes.c_int),
        ("IsCoolerCam", ctypes.c_int),
        ("IsUSB3Host", ctypes.c_int),
        ("IsUSB3Camera", ctypes.c_int),
        ("ElecPerADU", ctypes.c_float),
        ("BitDepth", ctypes.c_int),
        ("IsTriggerCam", ctypes.c_int),
        ("Unused", ctypes.c_char * 16),
    ]


class ControlCapsStruct(ctypes.Structure):
    _fields_ = [
        ("Name", ctypes.c_char * 64),
        ("Description", ctypes.c_char * 128),
        ("MaxValue", ctypes.c_long),
        ("MinValue", ctypes.c_long),
        ("DefaultValue", ctypes.c_long),
        ("IsAutoSupported", ctypes.c_int),
        ("IsWritable", ctypes.c_int),
        ("ControlType", ctypes.c_int),
        ("Unused", ctypes.c_char * 32),
    ]


class SerialStruct(ctypes.Structure):
    _fields_ = [("id", ctypes.c_ubyte * 8)]


class SupportedModeStruct(ctypes.Structure):
    _fields_ = [("SupportedCameraMode", ctypes.c_int * 16)]


@dataclass(frozen=True)
class CameraInfo:
    """What a camera is: its model, sensor, binnings, cooler, USB link and trigger input."""

    name: str
    serial: str
    max_width: int
    max_height: int
    pixel_um: float
    bins: tuple[int, ...]
    bit_depth: int
    electrons_per_adu: float
    color: bool
    cooled: bool
    usb3_camera: bool
    usb3_host: bool
    trigger_modes: tuple[str, ...]


@dataclass(frozen=True)
class ControlRange:
    """One control's SDK id and the values it takes."""

    control_type: int
    minimum: int
    maximum: int
    default: int
    writable: bool

    def clamp(self, value: int) -> int:
        return int(min(max(value, self.minimum), self.maximum))


@dataclass(frozen=True)
class Roi:
    """The part of the sensor read out, in binned pixels from its top-left corner, and how."""

    start_x: int
    start_y: int
    width: int
    height: int
    bins: int
    image_type: int

    @property
    def dtype(self) -> type[np.uint8] | type[np.uint16]:
        return np.uint8 if self.image_type == IMG_RAW8 else np.uint16

    @property
    def frame_bytes(self) -> int:
        return self.width * self.height * np.dtype(self.dtype).itemsize


class Backend(Protocol):
    """One open camera, called only from its session's thread."""

    info: CameraInfo
    controls: dict[str, ControlRange]

    def get(self, name: str) -> int: ...

    def set(self, name: str, value: int) -> None: ...

    def set_roi(self, roi: Roi) -> None: ...

    def start_video(self) -> None: ...

    def stop_video(self) -> None: ...

    def read_frame(self, out: np.ndarray, timeout_ms: int) -> bool:
        """Fill ``out`` with the next frame; False when none came within ``timeout_ms``."""
        ...

    def dropped_frames(self) -> int: ...

    def close(self) -> None: ...


def describe(code: int) -> str:
    return ERRORS.get(code, f"SDK error {code}")


def trigger_summary(info: CameraInfo) -> str:
    """Whether the camera has a trigger input, and of which kinds."""
    if not info.trigger_modes:
        return "no trigger input (free-running only)"
    hardware = [mode for mode in info.trigger_modes if mode.startswith("hardware")]
    if not hardware:
        return "software trigger only"
    return "hardware trigger input: " + ", ".join(
        mode.removeprefix("hardware trigger, ") for mode in hardware
    )


class AsiSdk:
    """The ZWO DLL, with its exports' C signatures declared."""

    # So ctypes neither guesses argument types nor truncates a pointer.

    def __init__(self, dll: ctypes.WinDLL):
        self.dll = dll
        int_p = ctypes.POINTER(ctypes.c_int)
        long_p = ctypes.POINTER(ctypes.c_long)
        signatures = {
            "ASIGetNumOfConnectedCameras": [],
            "ASIGetCameraProperty": [ctypes.POINTER(CameraInfoStruct), ctypes.c_int],
            "ASIOpenCamera": [ctypes.c_int],
            "ASIInitCamera": [ctypes.c_int],
            "ASICloseCamera": [ctypes.c_int],
            "ASIGetNumOfControls": [ctypes.c_int, int_p],
            "ASIGetControlCaps": [ctypes.c_int, ctypes.c_int, ctypes.POINTER(ControlCapsStruct)],
            "ASIGetControlValue": [ctypes.c_int, ctypes.c_int, long_p, int_p],
            "ASISetControlValue": [ctypes.c_int, ctypes.c_int, ctypes.c_long, ctypes.c_int],
            "ASISetROIFormat": [ctypes.c_int] * 5,
            "ASISetStartPos": [ctypes.c_int] * 3,
            "ASIStartVideoCapture": [ctypes.c_int],
            "ASIStopVideoCapture": [ctypes.c_int],
            "ASIGetVideoData": [ctypes.c_int, ctypes.c_void_p, ctypes.c_long, ctypes.c_int],
            "ASIGetDroppedFrames": [ctypes.c_int, int_p],
            "ASIGetSerialNumber": [ctypes.c_int, ctypes.POINTER(SerialStruct)],
            "ASIGetCameraSupportMode": [ctypes.c_int, ctypes.POINTER(SupportedModeStruct)],
        }
        for name, argtypes in signatures.items():
            function = getattr(dll, name)
            function.argtypes = argtypes
            function.restype = ctypes.c_int

    def check(self, what: str, code: int) -> None:
        if code != SUCCESS:
            raise ZwoError(f"could not {what}: {describe(code)}")

    def count(self) -> int:
        return self.dll.ASIGetNumOfConnectedCameras()

    def property(self, index: int) -> CameraInfoStruct:
        found = CameraInfoStruct()
        self.check("read the camera's properties", self.dll.ASIGetCameraProperty(found, index))
        return found


@functools.cache
def load_sdk() -> AsiSdk:
    """The one ``AsiSdk`` for this process."""
    if not DLL_PATH.is_file():
        raise ZwoError(f"the ZWO SDK is missing: {DLL_PATH} not found")
    return AsiSdk(ctypes.WinDLL(str(DLL_PATH)))


def find_camera(sdk: AsiSdk, wanted: str) -> int:
    """The index of the camera whose name contains ``wanted``, or of the first when it is
    blank."""
    count = sdk.count()
    if count == 0:
        raise ZwoError("no ZWO camera found; check its USB3 cable and power")
    names = [sdk.property(index).Name.decode(errors="replace") for index in range(count)]
    if not wanted:
        return 0
    for index, name in enumerate(names):
        if wanted.lower() in name.lower():
            return index
    raise ZwoError(f"no ZWO camera called {wanted!r}; found {', '.join(names)}")


class AsiCamera:
    """One camera opened through the DLL: the ``Backend`` a real camera gives."""

    def __init__(self, sdk: AsiSdk, index: int):
        self.sdk = sdk
        found = sdk.property(index)
        self.id = found.CameraID
        sdk.check("open the camera", sdk.dll.ASIOpenCamera(self.id))
        sdk.check("start the camera", sdk.dll.ASIInitCamera(self.id))
        self.controls = self.read_controls()
        self.info = self.describe(found)

    def read_controls(self) -> dict[str, ControlRange]:
        count = ctypes.c_int()
        self.sdk.check("count the controls", self.sdk.dll.ASIGetNumOfControls(self.id, count))
        controls: dict[str, ControlRange] = {}
        for index in range(count.value):
            caps = ControlCapsStruct()
            self.sdk.check("read a control", self.sdk.dll.ASIGetControlCaps(self.id, index, caps))
            controls[caps.Name.decode()] = ControlRange(
                caps.ControlType,
                caps.MinValue,
                caps.MaxValue,
                caps.DefaultValue,
                bool(caps.IsWritable),
            )
        return controls

    def describe(self, found: CameraInfoStruct) -> CameraInfo:
        bins = tuple(each for each in found.SupportedBins if each > 0)
        return CameraInfo(
            name=found.Name.decode(errors="replace"),
            serial=self.serial(),
            max_width=found.MaxWidth,
            max_height=found.MaxHeight,
            pixel_um=found.PixelSize,
            bins=bins,
            bit_depth=found.BitDepth,
            electrons_per_adu=found.ElecPerADU,
            color=bool(found.IsColorCam),
            cooled=bool(found.IsCoolerCam),
            usb3_camera=bool(found.IsUSB3Camera),
            usb3_host=bool(found.IsUSB3Host),
            trigger_modes=self.trigger_modes() if found.IsTriggerCam else (),
        )

    def serial(self) -> str:
        found = SerialStruct()
        # Older cameras keep no serial number, and say so with an error.
        if self.sdk.dll.ASIGetSerialNumber(self.id, found) != SUCCESS:
            return ""
        return bytes(found.id).hex().upper()

    def trigger_modes(self) -> tuple[str, ...]:
        found = SupportedModeStruct()
        self.sdk.check(
            "read the trigger modes", self.sdk.dll.ASIGetCameraSupportMode(self.id, found)
        )
        modes = []
        for mode in found.SupportedCameraMode:
            if mode == MODE_END:
                break
            modes.append(TRIGGER_MODES.get(mode, f"mode {mode}"))
        return tuple(modes)

    def get(self, name: str) -> int:
        value, auto = ctypes.c_long(), ctypes.c_int()
        control = self.controls[name].control_type
        self.sdk.check(
            f"read {name}", self.sdk.dll.ASIGetControlValue(self.id, control, value, auto)
        )
        return value.value

    def set(self, name: str, value: int) -> None:
        control = self.controls[name].control_type
        code = self.sdk.dll.ASISetControlValue(self.id, control, int(value), 0)
        self.sdk.check(f"set {name} to {value}", code)

    def set_roi(self, roi: Roi) -> None:
        size = f"{roi.width}x{roi.height} at bin {roi.bins}"
        code = self.sdk.dll.ASISetROIFormat(
            self.id, roi.width, roi.height, roi.bins, roi.image_type
        )
        self.sdk.check(f"read out {size}", code)
        code = self.sdk.dll.ASISetStartPos(self.id, roi.start_x, roi.start_y)
        self.sdk.check(f"place {size}", code)

    def start_video(self) -> None:
        self.sdk.check("start streaming", self.sdk.dll.ASIStartVideoCapture(self.id))

    def stop_video(self) -> None:
        self.sdk.check("stop streaming", self.sdk.dll.ASIStopVideoCapture(self.id))

    def read_frame(self, out: np.ndarray, timeout_ms: int) -> bool:
        # Straight into ``out``, so a frame is never copied on its way in.
        code = self.sdk.dll.ASIGetVideoData(self.id, out.ctypes.data, out.nbytes, timeout_ms)
        if code == TIMEOUT:
            return False
        self.sdk.check("read a frame", code)
        return True

    def dropped_frames(self) -> int:
        dropped = ctypes.c_int()
        self.sdk.check("count dropped frames", self.sdk.dll.ASIGetDroppedFrames(self.id, dropped))
        return dropped.value

    def close(self) -> None:
        self.sdk.check("close the camera", self.sdk.dll.ASICloseCamera(self.id))
