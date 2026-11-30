"""A ZWO ASI camera, such as the cooled mono ASI294MM Pro, for fast widefield imaging."""

# The session stays open between runs: the app opens it at launch, which starts the cooler, and
# closes it on exit, which switches the cooler off. Only one process can hold the camera, so
# ASIStudio or the standalone widefield app cannot use it while pyrpoc is running. Exposure, gain,
# region and timing are program inputs; this configuration says which camera to open, where to
# cool it, how hard to drive its USB link and how much RAM a capture may buffer.

from __future__ import annotations

import threading
from collections.abc import Callable
from dataclasses import asdict, dataclass
from typing import Any

from pyrpoc.core.device import Connection, Device, DeviceConfig, device_registry
from pyrpoc.utils.value_rules import float_field, int_field, text_field

from .capture import Capture, Plan
from .sdk import AsiCamera, Backend, CameraInfo, ZwoError, find_camera, load_sdk, trigger_summary
from .session import Telemetry, ZwoSession
from .settings import FrameSettings
from .speedtest import SpeedResult, run_camera_test

GIB = 1 << 30


@dataclass
class ZwoConfig(DeviceConfig):
    camera: str = text_field(
        "Camera",
        "",
        tooltip="Part of the camera's name, such as ASI294MM; blank opens the first one found",
    )
    target_temp_c: int = int_field(
        "Target Temperature (°C)",
        -10,
        minimum=-40,
        maximum=30,
        tooltip="The cooler aims here from connect on; Set Temperature applies a change",
    )
    bandwidth_pct: int = int_field(
        "USB Bandwidth (%)",
        100,
        minimum=40,
        maximum=100,
        tooltip="Share of the USB link the camera may use; lower it if frames drop on a hub",
    )
    buffer_gb: float = float_field(
        "RAM Buffer (GB)",
        2.0,
        minimum=0.1,
        maximum=64.0,
        step=0.5,
        decimals=1,
        tooltip="Room for frames not yet on disk. If it fills, frames are lost and counted",
    )
    warm_up_c_per_min: float = float_field(
        "Warm-up Rate (°C/min)",
        5.0,
        minimum=0.5,
        maximum=20.0,
        step=0.5,
        decimals=1,
        tooltip="How fast Warm Up raises the set point before switching the cooler off",
    )


@device_registry.register("zwo_camera")
class ZwoCamera(Device):
    display_name = "ZWO Camera"
    connection = Connection.SESSION
    config_cls = ZwoConfig

    config: ZwoConfig

    def __init__(self, instance_id: str | None = None):
        super().__init__(instance_id=instance_id)
        self.session: ZwoSession | None = None

    def connection_info(self) -> str:
        """The camera opened, or the one asked for until then."""
        if self.session is not None:
            info = self.session.backend.info
            return f"{info.name} #{info.serial}" if info.serial else info.name
        return self.config.camera or "first camera found"

    @property
    def session_open(self) -> bool:
        return self.session is not None

    def open_session(self) -> None:
        if self.session is not None:
            raise ZwoError(f"{self.display_name} is already connected")
        self.session = ZwoSession(self.open_backend(), self.config.target_temp_c)

    def open_backend(self) -> Backend:
        sdk = load_sdk()
        return AsiCamera(sdk, find_camera(sdk, self.config.camera))

    def close_session(self) -> None:
        # Dropped first, so a camera that faults on close still leaves the device closed.
        session = self.require_session()
        self.session = None
        session.close()

    def require_session(self) -> ZwoSession:
        if self.session is None:
            raise ZwoError(f"{self.display_name} is not connected; connect it in the Devices panel")
        return self.session

    @property
    def info(self) -> CameraInfo:
        return self.require_session().backend.info

    def telemetry(self) -> Telemetry:
        return self.require_session().telemetry

    def start(self, settings: FrameSettings, plan: Plan) -> Capture:
        """Apply ``settings`` and stream, keeping the frames ``plan`` asks for."""
        session = self.require_session()
        buffer_bytes = int(self.config.buffer_gb * GIB)
        return session.start(settings, plan, self.config.bandwidth_pct, buffer_bytes)

    def adjust(self, exposure_us: int, gain: int | None) -> None:
        """Change the exposure, and the gain unless it is None, while streaming."""
        self.require_session().adjust(exposure_us, gain)

    def stop(self) -> None:
        if self.session is not None:
            self.session.stop()

    def speed_test(
        self, stopped: threading.Event, on_result: Callable[[SpeedResult], None]
    ) -> list[SpeedResult]:
        """Measure the frame rate of several readouts, as ``speedtest`` describes."""
        return run_camera_test(
            self.require_session(), self.config.bandwidth_pct, stopped, on_result
        )

    def apply_target_temperature(self) -> None:
        session = self.require_session()
        session.call(lambda: session.cool_to(self.config.target_temp_c))

    def cooler_off(self) -> None:
        session = self.require_session()
        session.call(session.cooler_off)

    def warm_up(self) -> str:
        """Start a gradual warm-up, saying what it will do."""
        session = self.require_session()
        return session.call(lambda: session.begin_warm_up(self.config.warm_up_c_per_min))

    def metadata(self) -> dict[str, Any]:
        """The camera, its trigger input, every control's value and the cooler, as of now."""
        session = self.require_session()
        return {
            "camera": asdict(session.backend.info),
            "trigger": trigger_summary(session.backend.info),
            "controls": session.call(session.control_values),
            # Not the frame rate or buffer: they belong to a capture, and a run reports its own.
            "cooler": {
                key: value
                for key, value in asdict(session.telemetry).items()
                if key not in ("fps", "buffer_used")
            },
        }
