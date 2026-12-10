"""OpenCV webcam frame source, for testing gesture recognition without the RealSense."""

from __future__ import annotations

import time

import cv2

from rps_vision.camera.base import CameraError, FrameSource
from rps_vision.types import Frame


class WebcamSource(FrameSource):
    """Streams RGB frames from a webcam. Frames have no depth."""

    def __init__(self, index: int = 0) -> None:
        self._index = index
        self._capture: cv2.VideoCapture | None = None
        self._frame_id = 0

    def start(self) -> None:
        """Open the webcam."""
        self._capture = cv2.VideoCapture(self._index)
        if not self._capture.isOpened():
            raise CameraError(f"Could not open webcam {self._index}")

    def read(self, timeout_s: float = 1.0) -> Frame:
        """Return the next frame as RGB.

        timeout_s is ignored: OpenCV's read() has no timeout and blocks until a frame arrives.
        """
        if self._capture is None:
            raise CameraError("WebcamSource.read() called while the camera is not running")
        ok, bgr = self._capture.read()
        if not ok:
            raise CameraError("Webcam returned no frame")
        self._frame_id += 1
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        return Frame(frame_id=self._frame_id, timestamp=time.monotonic(), rgb=rgb)

    def stop(self) -> None:
        """Release the webcam."""
        if self._capture is not None:
            self._capture.release()
            self._capture = None
