import time
from collections.abc import Iterator
from types import SimpleNamespace

import numpy as np
import pytest

rs = pytest.importorskip("pyrealsense2")

from rps_vision.camera import realsense  # noqa: E402
from rps_vision.camera.base import CameraError  # noqa: E402
from rps_vision.camera.realsense import DeviceInfo, RealSenseConfig, RealSenseSource  # noqa: E402
from rps_vision.types import Frame  # noqa: E402

DEPTH_SCALE = 0.001
CAMERA_INFO = {
    rs.camera_info.name: "Intel RealSense D435I",
    rs.camera_info.serial_number: "332322074201",
    rs.camera_info.firmware_version: "5.17.0.10",
    rs.camera_info.usb_type_descriptor: "3.2",
}
# Blue pixel next to a red pixel.
SCENE_RGB = [[[0, 0, 255], [255, 0, 0]]]
# Raw depth [[501, 0]] shifted one column right by the fake aligner.
FIRST_FRAMESET_ALIGNED_DEPTH = [[0, 501]]
# Color capture time of the first frameset.
FIRST_COLOR_CAPTURE_MS = 1033.0


def raw_depth(frameset_number: int) -> np.ndarray:
    """Raw depth that differs on every frameset."""
    return np.array([[500 + frameset_number, 0]], dtype=np.uint16)


class FakeFrame:
    """Stand-in for rs.video_frame and rs.depth_frame."""

    def __init__(self, data: np.ndarray, number: int, timestamp_ms: float) -> None:
        self._data = data
        self._number = number
        self._timestamp_ms = timestamp_ms

    def get_data(self) -> np.ndarray:
        return self._data

    def get_frame_number(self) -> int:
        return self._number

    def get_timestamp(self) -> float:
        return self._timestamp_ms

    def get_frame_timestamp_domain(self) -> object:
        return rs.timestamp_domain.global_time


class FakeFrameset:
    """Stand-in for rs.composite_frame, with None for a missing stream."""

    def __init__(self, color: FakeFrame | None, depth: FakeFrame | None) -> None:
        self._color = color
        self._depth = depth

    def get_color_frame(self) -> FakeFrame | None:
        return self._color

    def get_depth_frame(self) -> FakeFrame | None:
        return self._depth


class FakeCamera:
    """Stand-in for the D435i, with flags that inject failures."""

    def __init__(self) -> None:
        self.visible = True
        self.claimed = False
        self.color_format = None
        self.depth_enabled = False
        self.depth_sensor_failures = 0
        self.drop_depth = False
        self.drop_color = False
        self.stalled = False
        self.busy_starts = 0
        self.device_list_opens = 0
        self.frames_delivered = 0
        self.sdk_buffers: list[np.ndarray] = []

    def supports(self, info: rs.camera_info) -> bool:
        return info in CAMERA_INFO

    def get_info(self, info: rs.camera_info) -> str:
        return CAMERA_INFO[info]

    def query_sensors(self) -> list[SimpleNamespace]:
        return [
            SimpleNamespace(supports=lambda option: True, set_option=lambda option, value: None)
        ]

    def first_depth_sensor(self) -> SimpleNamespace:
        if self.depth_sensor_failures > 0:
            self.depth_sensor_failures -= 1
            raise RuntimeError("depth sensor did not respond")
        return SimpleNamespace(get_depth_scale=lambda: DEPTH_SCALE)

    def next_frameset(self) -> FakeFrameset:
        self.frames_delivered += 1
        number = self.frames_delivered
        color_ms = 1000.0 + 33.0 * number
        color = None
        if not self.drop_color:
            color = FakeFrame(self._scene_in_color_format(), number, color_ms)
        depth = None
        if self.depth_enabled and not self.drop_depth:
            depth = FakeFrame(raw_depth(number), 1000 + number, color_ms + 4.0)
        self.sdk_buffers = [frame.get_data() for frame in (color, depth) if frame is not None]
        return FakeFrameset(color, depth)

    def _scene_in_color_format(self) -> np.ndarray:
        scene = np.array(SCENE_RGB, dtype=np.uint8)
        if self.color_format == rs.format.rgb8:
            return scene
        if self.color_format == rs.format.bgr8:
            return np.ascontiguousarray(scene[..., ::-1])
        raise AssertionError(f"fake camera does not deliver {self.color_format}")


class FakeDeviceList:
    """Stand-in for rs.device_list, where reading a device opens the camera."""

    def __init__(self, camera: FakeCamera) -> None:
        self._camera = camera

    def __len__(self) -> int:
        return 1 if self._camera.visible else 0

    def __iter__(self) -> Iterator[FakeCamera]:
        for _ in range(len(self)):
            self._camera.device_list_opens += 1
            yield self._camera


class FakeAlign:
    """Stand-in for rs.align that shifts depth one column right."""

    def __init__(self, camera: FakeCamera) -> None:
        self._camera = camera

    def process(self, frameset: FakeFrameset) -> FakeFrameset:
        depth = frameset.get_depth_frame()
        aligned = np.roll(depth.get_data(), 1, axis=1)
        self._camera.sdk_buffers.append(aligned)
        aligned_frame = FakeFrame(aligned, depth.get_frame_number(), depth.get_timestamp())
        return FakeFrameset(frameset.get_color_frame(), aligned_frame)


class FakeConfig:
    """Stand-in for rs.config that records the requested streams."""

    def __init__(self) -> None:
        self.color_format = None
        self.depth_enabled = False

    def enable_device(self, serial: str) -> None:
        pass

    def enable_stream(self, stream: object, width: int, height: int, fmt: object, fps: int) -> None:
        if stream == rs.stream.color:
            self.color_format = fmt
        elif stream == rs.stream.depth:
            self.depth_enabled = True


class FakePipeline:
    """Stand-in for rs.pipeline that claims the camera on start() and releases it on stop()."""

    def __init__(self, camera: FakeCamera) -> None:
        self._camera = camera
        self._running = False

    def start(self, config: FakeConfig) -> SimpleNamespace:
        if self._camera.busy_starts > 0:
            self._camera.busy_starts -= 1
            raise RuntimeError("failed to set power state")
        if self._camera.claimed:
            raise RuntimeError("Device or resource busy")
        self._camera.claimed = True
        self._camera.color_format = config.color_format
        self._camera.depth_enabled = config.depth_enabled
        self._running = True
        return SimpleNamespace(get_device=lambda: self._camera)

    def stop(self) -> None:
        if not self._running:
            raise RuntimeError("stop() cannot be called before start()")
        self._running = False
        self._camera.claimed = False

    def wait_for_frames(self, timeout_ms: int) -> FakeFrameset:
        if self._camera.stalled:
            raise RuntimeError(f"Frame didn't arrive within {timeout_ms}")
        return self._camera.next_frameset()


@pytest.fixture
def camera(monkeypatch) -> FakeCamera:
    """Point realsense.py at a fake SDK wired to one fake camera."""
    camera = FakeCamera()
    fake_sdk = SimpleNamespace(
        stream=rs.stream,
        format=rs.format,
        option=rs.option,
        camera_info=rs.camera_info,
        config=FakeConfig,
        context=lambda: SimpleNamespace(query_devices=lambda: FakeDeviceList(camera)),
        pipeline=lambda: FakePipeline(camera),
        align=lambda stream: FakeAlign(camera),
    )
    monkeypatch.setattr(realsense, "rs", fake_sdk)
    return camera


def read_one_frame(config: RealSenseConfig | None = None) -> Frame:
    """Start a source, read one frame, and stop the source."""
    with RealSenseSource(config) as source:
        return source.read()


def test_read_hands_off_true_rgb(camera):
    assert read_one_frame().rgb.tolist() == SCENE_RGB


def test_read_copies_images_out_of_sdk_buffers(camera):
    frame = read_one_frame()
    for buffer in camera.sdk_buffers:
        buffer.fill(7)
    assert frame.rgb.tolist() == SCENE_RGB
    assert frame.depth.tolist() == FIRST_FRAMESET_ALIGNED_DEPTH


def test_read_keeps_aligned_depth_scale_and_timing_from_the_same_frameset(camera):
    before = time.monotonic()
    frame = read_one_frame()
    after = time.monotonic()
    assert frame.frame_id == 1
    assert frame.depth.tolist() == FIRST_FRAMESET_ALIGNED_DEPTH
    assert frame.depth_scale == DEPTH_SCALE
    assert before <= frame.timestamp <= after


def test_read_reports_the_color_image_capture_time_and_clock(camera):
    frame = read_one_frame()
    assert frame.capture_ms == FIRST_COLOR_CAPTURE_MS
    assert frame.capture_clock == "global_time"


def test_read_without_a_depth_frame_still_returns_rgb(camera):
    camera.drop_depth = True
    frame = read_one_frame()
    assert frame.depth is None
    assert frame.rgb.tolist() == SCENE_RGB


def test_color_only_capture_never_touches_the_depth_sensor(camera):
    camera.depth_sensor_failures = 1
    frame = read_one_frame(RealSenseConfig(enable_depth=False))
    assert frame.depth is None
    assert frame.depth_scale is None
    assert frame.rgb.tolist() == SCENE_RGB


def test_read_timeout_raises_camera_error(camera):
    camera.stalled = True
    with RealSenseSource() as source, pytest.raises(CameraError):
        source.read(timeout_s=0.1)


def test_frameset_without_color_raises_camera_error(camera):
    camera.drop_color = True
    with RealSenseSource() as source, pytest.raises(CameraError):
        source.read()


def test_read_after_stop_raises_camera_error(camera):
    source = RealSenseSource()
    with source:
        source.read()
    with pytest.raises(CameraError):
        source.read()


def test_start_without_a_visible_device_raises_camera_error(camera):
    camera.visible = False
    with pytest.raises(CameraError, match="sudo"):
        RealSenseSource().start()
    assert not camera.claimed


def test_start_opens_the_camera_only_through_the_pipeline(camera):
    read_one_frame()
    assert camera.device_list_opens == 0


def test_start_retries_while_the_camera_is_briefly_busy(camera):
    camera.busy_starts = 2
    frame = read_one_frame(RealSenseConfig(start_retry_delay_s=0.0))
    assert frame.rgb.tolist() == SCENE_RGB


def test_start_waits_between_attempts(camera, monkeypatch):
    waits = []
    monkeypatch.setattr(realsense.time, "sleep", waits.append)
    camera.busy_starts = 2
    read_one_frame(RealSenseConfig(start_retry_delay_s=0.25))
    assert waits == [0.25, 0.25]


def test_start_gives_up_after_the_last_attempt(camera):
    camera.busy_starts = 10
    source = RealSenseSource(RealSenseConfig(start_attempts=3, start_retry_delay_s=0.0))
    with pytest.raises(CameraError, match="failed to set power state"):
        source.start()
    assert camera.busy_starts == 7
    assert not camera.claimed


def test_device_info_describes_the_started_camera(camera):
    with RealSenseSource() as source:
        info = source.device_info
    assert info == DeviceInfo(
        name="Intel RealSense D435I", serial="332322074201", firmware="5.17.0.10", usb_type="3.2"
    )


def test_setup_error_after_start_releases_the_camera(camera):
    camera.depth_sensor_failures = 1
    with pytest.raises(CameraError, match="depth sensor did not respond"):
        RealSenseSource().start()
    assert not camera.claimed


def test_start_can_be_retried_after_a_setup_error(camera):
    camera.depth_sensor_failures = 1
    source = RealSenseSource()
    with pytest.raises(CameraError):
        source.start()
    with source:
        frame = source.read()
    assert frame.rgb.tolist() == SCENE_RGB
    assert not camera.claimed
