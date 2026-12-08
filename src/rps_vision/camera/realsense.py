"""Intel RealSense D400-series frame source built on pyrealsense2."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass

import cv2
import numpy as np
import pyrealsense2 as rs

from rps_vision.camera.base import CameraError, FrameSource
from rps_vision.types import Frame

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class DeviceInfo:
    """Identifying details of a connected RealSense device."""

    name: str
    serial: str
    firmware: str
    usb_type: str


@dataclass(frozen=True, slots=True)
class RealSenseConfig:
    """Stream settings for a RealSense source."""

    width: int = 640
    height: int = 480
    fps: int = 30
    enable_depth: bool = True
    serial: str | None = None
    queue_size: int = 2
    start_attempts: int = 3
    start_retry_delay_s: float = 1.0


def _camera_info(device: rs.device, field: rs.camera_info) -> str:
    """Read one camera_info field, or an empty string when the device lacks it."""
    return device.get_info(field) if device.supports(field) else ""


def _device_info(device: rs.device) -> DeviceInfo:
    """Read the identifying details of an opened device."""
    return DeviceInfo(
        name=_camera_info(device, rs.camera_info.name),
        serial=_camera_info(device, rs.camera_info.serial_number),
        firmware=_camera_info(device, rs.camera_info.firmware_version),
        usb_type=_camera_info(device, rs.camera_info.usb_type_descriptor),
    )


def device_count() -> int:
    """Return how many RealSense devices librealsense can see, without opening them."""
    try:
        return len(rs.context().query_devices())
    except RuntimeError as exc:
        raise CameraError(f"Could not query RealSense devices: {exc}") from exc


def _stop_quietly(pipeline: rs.pipeline) -> None:
    """Stop a pipeline and log any SDK error instead of raising it."""
    try:
        pipeline.stop()
    except RuntimeError as exc:
        logger.warning("Ignoring error while stopping the RealSense pipeline: %s", exc)


class RealSenseSource(FrameSource):
    """Streams RGB color and, optionally, depth aligned to the color image."""

    def __init__(self, config: RealSenseConfig | None = None) -> None:
        self._config = config or RealSenseConfig()
        self._pipeline: rs.pipeline | None = None
        self._align: rs.align | None = None
        self._depth_scale: float | None = None
        self._device_info: DeviceInfo | None = None

    @property
    def config(self) -> RealSenseConfig:
        """The stream settings this source was created with."""
        return self._config

    @property
    def depth_scale(self) -> float | None:
        """Meters per raw depth unit, available after start()."""
        return self._depth_scale

    @property
    def device_info(self) -> DeviceInfo | None:
        """Details of the streaming device, available after start()."""
        return self._device_info

    def start(self) -> None:
        """Start the pipeline, retrying while the camera is busy and stopping it if setup fails."""
        if self._pipeline is not None:
            return
        if device_count() == 0:
            raise CameraError(
                "No RealSense device detected. On macOS, librealsense needs root to claim "
                "the USB device, so run with sudo."
            )

        pipeline, profile = self._start_pipeline()
        try:
            depth_scale, align, device_info = self._configure_device(profile)
        except BaseException:
            _stop_quietly(pipeline)
            raise

        self._pipeline = pipeline
        self._align = align
        self._depth_scale = depth_scale
        self._device_info = device_info
        cfg = self._config
        logger.info(
            "RealSense streaming %dx%d@%d (depth=%s, depth_scale=%s)",
            cfg.width,
            cfg.height,
            cfg.fps,
            cfg.enable_depth,
            depth_scale,
        )

    def read(self, timeout_s: float = 1.0) -> Frame:
        """Wait for the next frameset and return it as an RGB Frame with aligned depth."""
        if self._pipeline is None:
            raise CameraError("RealSenseSource.read() called while the camera is not running")
        try:
            frameset = self._pipeline.wait_for_frames(int(timeout_s * 1000))
        except RuntimeError as exc:
            raise CameraError(f"No frame within {timeout_s:.1f}s: {exc}") from exc
        received_at = time.monotonic()

        # Copy depth and color out of SDK-owned buffers.
        depth = None
        if self._align is not None and frameset.get_depth_frame():
            frameset = self._align.process(frameset)
            depth = np.asanyarray(frameset.get_depth_frame().get_data()).copy()
        color_frame = frameset.get_color_frame()
        if not color_frame:
            raise CameraError("Frameset arrived without a color frame")
        rgb = cv2.cvtColor(np.asanyarray(color_frame.get_data()), cv2.COLOR_BGR2RGB)

        return Frame(
            frame_id=int(color_frame.get_frame_number()),
            timestamp=received_at,
            rgb=rgb,
            depth=depth,
            depth_scale=self._depth_scale,
            capture_ms=float(color_frame.get_timestamp()),
            capture_clock=color_frame.get_frame_timestamp_domain().name,
        )

    def stop(self) -> None:
        """Stop the pipeline if it is running."""
        if self._pipeline is None:
            return
        try:
            self._pipeline.stop()
        finally:
            self._pipeline = None
            self._align = None

    def _start_pipeline(self) -> tuple[rs.pipeline, rs.pipeline_profile]:
        """Start a new pipeline, retrying up to start_attempts times."""
        cfg = self._config
        for attempt in range(1, cfg.start_attempts + 1):
            pipeline = rs.pipeline()
            try:
                return pipeline, pipeline.start(self._stream_config())
            except RuntimeError as exc:
                if attempt == cfg.start_attempts:
                    raise CameraError(f"Failed to start RealSense pipeline: {exc}") from exc
                logger.warning("RealSense pipeline did not start (%s), retrying", exc)
                time.sleep(cfg.start_retry_delay_s)
        raise CameraError("start_attempts must be at least 1")

    def _stream_config(self) -> rs.config:
        """Build the SDK stream request from this source's settings."""
        cfg = self._config
        rs_config = rs.config()
        if cfg.serial:
            rs_config.enable_device(cfg.serial)
        rs_config.enable_stream(rs.stream.color, cfg.width, cfg.height, rs.format.bgr8, cfg.fps)
        if cfg.enable_depth:
            rs_config.enable_stream(rs.stream.depth, cfg.width, cfg.height, rs.format.z16, cfg.fps)
        return rs_config

    def _configure_device(
        self, profile: rs.pipeline_profile
    ) -> tuple[float | None, rs.align | None, DeviceInfo]:
        """Apply sensor options and return the depth scale, aligner, and device details."""
        cfg = self._config
        try:
            device = profile.get_device()
            info = _device_info(device)
            for sensor in device.query_sensors():
                if sensor.supports(rs.option.frames_queue_size):
                    sensor.set_option(rs.option.frames_queue_size, cfg.queue_size)
            if not cfg.enable_depth:
                return None, None, info
            depth_scale = device.first_depth_sensor().get_depth_scale()
            return depth_scale, rs.align(rs.stream.color), info
        except RuntimeError as exc:
            raise CameraError(f"RealSense setup failed after the pipeline started: {exc}") from exc
