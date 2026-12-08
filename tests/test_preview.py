import os

import cv2
import numpy as np
import pytest

from rps_vision.camera.depth import DepthRange
from rps_vision.camera.preview import save_previews
from rps_vision.types import Frame

# Pixel values as cv2.imread returns them, in BGR order.
RED_ON_DISK = [0, 0, 255]
BLUE_ON_DISK = [255, 0, 0]
BLACK = [0, 0, 0]


def red_blue_frame(depth: np.ndarray | None = None) -> Frame:
    """A one-row frame with a red pixel and a blue pixel."""
    rgb = np.array([[[255, 0, 0], [0, 0, 255]]], dtype=np.uint8)
    depth_scale = None if depth is None else 0.001
    return Frame(frame_id=0, timestamp=0.0, rgb=rgb, depth=depth, depth_scale=depth_scale)


def test_color_preview_keeps_true_colors(tmp_path):
    save_previews(red_blue_frame(), tmp_path)
    assert cv2.imread(str(tmp_path / "color.png")).tolist() == [[RED_ON_DISK, BLUE_ON_DISK]]


def test_masked_preview_keeps_true_colors_inside_the_band(tmp_path):
    # red pixel at 0.5 m, blue pixel with no depth reading
    frame = red_blue_frame(depth=np.array([[500, 0]], dtype=np.uint16))
    save_previews(frame, tmp_path, DepthRange(near_m=0.2, far_m=0.8))
    assert cv2.imread(str(tmp_path / "color_masked.png")).tolist() == [[RED_ON_DISK, BLACK]]


def test_depth_png_keeps_raw_sensor_units(tmp_path):
    save_previews(red_blue_frame(depth=np.array([[1000, 4000]], dtype=np.uint16)), tmp_path)
    saved = cv2.imread(str(tmp_path / "depth.png"), cv2.IMREAD_UNCHANGED)
    assert saved.dtype == np.uint16
    assert saved.tolist() == [[1000, 4000]]


def test_frame_without_depth_writes_only_the_color_preview(tmp_path):
    written = save_previews(red_blue_frame(), tmp_path, DepthRange(near_m=0.2, far_m=0.8))
    assert [path.name for path in written] == ["color.png"]
    assert sorted(path.name for path in tmp_path.iterdir()) == ["color.png"]


@pytest.mark.skipif(os.geteuid() == 0, reason="root ignores directory permissions")
def test_failed_image_write_raises(tmp_path):
    tmp_path.chmod(0o500)
    try:
        with pytest.raises(OSError, match="color.png"):
            save_previews(red_blue_frame(), tmp_path)
    finally:
        tmp_path.chmod(0o700)
