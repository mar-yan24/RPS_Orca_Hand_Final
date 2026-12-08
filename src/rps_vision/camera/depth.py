"""Near/far depth masking for RGB-D frames."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from rps_vision.types import Frame

# Margin in raw depth units added outside each band edge.
_BOUND_TOLERANCE_UNITS = 0.01


@dataclass(frozen=True, slots=True)
class DepthRange:
    """Band of distances from the camera in meters, inclusive at both ends."""

    near_m: float
    far_m: float

    def __post_init__(self) -> None:
        """Reject bounds that are negative, not finite, or out of order."""
        finite = math.isfinite(self.near_m) and math.isfinite(self.far_m)
        if not finite or not 0.0 <= self.near_m < self.far_m:
            raise ValueError(
                "DepthRange needs finite bounds with 0 <= near_m < far_m, "
                f"got near_m={self.near_m} far_m={self.far_m}"
            )


def depth_mask(frame: Frame, depth_range: DepthRange) -> np.ndarray | None:
    """Return a bool mask of pixels with nonzero depth inside depth_range, or None without depth."""
    if frame.depth is None or frame.depth_scale is None:
        return None
    near_raw = depth_range.near_m / frame.depth_scale - _BOUND_TOLERANCE_UNITS
    far_raw = depth_range.far_m / frame.depth_scale + _BOUND_TOLERANCE_UNITS
    depth = frame.depth
    return (depth > 0) & (depth >= near_raw) & (depth <= far_raw)


def apply_depth_mask(frame: Frame, depth_range: DepthRange) -> np.ndarray:
    """Return a copy of frame.rgb with pixels outside depth_range set to black."""
    mask = depth_mask(frame, depth_range)
    if mask is None:
        return frame.rgb.copy()
    return np.where(mask[..., np.newaxis], frame.rgb, np.uint8(0))
