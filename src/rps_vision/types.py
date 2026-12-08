"""Data types shared by the camera, gesture recognition, and game layers."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True, slots=True)
class Frame:
    """One RGB-D capture handed from the camera to gesture recognition."""

    frame_id: int
    timestamp: float  # host time.monotonic() when the frameset arrived, in seconds
    rgb: np.ndarray  # HxWx3 uint8 in RGB order, C-contiguous
    depth: np.ndarray | None = None  # HxW uint16 raw units aligned to rgb, 0 means no reading
    depth_scale: float | None = None  # meters per raw depth unit
    capture_ms: float | None = None  # camera capture time of the color image, in milliseconds
    capture_clock: str | None = None  # librealsense timestamp domain of capture_ms

    def __post_init__(self) -> None:
        """Validate the rgb and depth arrays."""
        rgb = self.rgb
        is_rgb_image = rgb.dtype == np.uint8 and rgb.ndim == 3 and rgb.shape[2] == 3
        if not is_rgb_image or not rgb.flags.c_contiguous:
            raise ValueError(
                "rgb must be a C-contiguous HxWx3 uint8 array, got "
                f"shape={rgb.shape} dtype={rgb.dtype} contiguous={rgb.flags.c_contiguous}"
            )
        if self.depth is None:
            return
        if self.depth.dtype != np.uint16 or self.depth.shape != rgb.shape[:2]:
            raise ValueError(
                f"depth must be a uint16 array aligned to rgb with shape {rgb.shape[:2]}, "
                f"got shape={self.depth.shape} dtype={self.depth.dtype}"
            )
        if self.depth_scale is None or self.depth_scale <= 0:
            raise ValueError(f"depth needs a positive depth_scale, got {self.depth_scale}")

    @property
    def has_depth(self) -> bool:
        """Whether this frame has an aligned depth image."""
        return self.depth is not None

    def depth_meters(self) -> np.ndarray | None:
        """Return depth as float32 meters, with missing readings left at 0."""
        if self.depth is None:
            return None
        return self.depth.astype(np.float32) * np.float32(self.depth_scale)
