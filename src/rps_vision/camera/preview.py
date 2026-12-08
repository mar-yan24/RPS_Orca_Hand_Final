"""Save frames as PNG preview images."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from rps_vision.camera.depth import DepthRange, apply_depth_mask
from rps_vision.types import Frame

PREVIEW_MAX_DEPTH_M = 2.0


def colorize_depth(depth_m: np.ndarray, max_depth_m: float = PREVIEW_MAX_DEPTH_M) -> np.ndarray:
    """Map metric depth to a BGR color image with invalid pixels black."""
    clipped = np.clip(depth_m / max_depth_m, 0.0, 1.0)
    preview = cv2.applyColorMap((255 * (1.0 - clipped)).astype(np.uint8), cv2.COLORMAP_TURBO)
    preview[depth_m <= 0] = 0
    return preview


def save_previews(frame: Frame, output: Path, depth_range: DepthRange | None = None) -> list[Path]:
    """Write PNG previews of frame into output and return the written paths."""
    images: dict[str, np.ndarray] = {"color.png": cv2.cvtColor(frame.rgb, cv2.COLOR_RGB2BGR)}
    depth_m = frame.depth_meters()
    if frame.depth is not None and depth_m is not None:
        images["depth.png"] = frame.depth
        images["depth_preview.png"] = colorize_depth(depth_m)
        if depth_range is not None:
            masked = apply_depth_mask(frame, depth_range)
            images["color_masked.png"] = cv2.cvtColor(masked, cv2.COLOR_RGB2BGR)

    output.mkdir(parents=True, exist_ok=True)
    written = []
    for name, image in images.items():
        path = output / name
        if not cv2.imwrite(str(path), image):
            raise OSError(f"Could not write {path}")
        written.append(path)
    return written
