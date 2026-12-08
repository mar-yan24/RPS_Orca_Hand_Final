import math

import numpy as np
import pytest

from rps_vision.camera.depth import DepthRange, apply_depth_mask, depth_mask
from rps_vision.types import Frame

# 16 raw units per meter.
DEPTH_SCALE = 0.0625
# 1 mm and 0.1 mm depth units as float32, the way the SDK reports them.
MM_DEPTH_SCALE = float(np.float32(0.001))
TENTH_MM_DEPTH_SCALE = float(np.float32(0.0001))
HAND_BAND = DepthRange(near_m=0.25, far_m=0.5)


def frame_with_depth(raw_depth: list[list[int]], depth_scale: float = DEPTH_SCALE) -> Frame:
    """A frame with the given raw depth and pixel values counting up from 1."""
    depth = np.array(raw_depth, dtype=np.uint16)
    height, width = depth.shape
    rgb = np.arange(1, height * width * 3 + 1, dtype=np.uint8).reshape(height, width, 3)
    return Frame(frame_id=0, timestamp=0.0, rgb=rgb, depth=depth, depth_scale=depth_scale)


def frame_without_depth() -> Frame:
    """A frame from a frameset that arrived without a depth image."""
    return Frame(frame_id=0, timestamp=0.0, rgb=np.full((1, 2, 3), 200, dtype=np.uint8))


@pytest.mark.parametrize(
    ("near_m", "far_m"),
    [(0.8, 0.2), (0.5, 0.5), (-0.1, 0.5), (0.2, math.inf), (math.nan, 0.5)],
)
def test_depth_range_rejects_invalid_bounds(near_m, far_m):
    with pytest.raises(ValueError, match="near_m"):
        DepthRange(near_m=near_m, far_m=far_m)


def test_depth_mask_keeps_valid_pixels_inside_the_inclusive_band():
    # 0 is no reading, then 0.1875, 0.25, 0.375, 0.5 and 0.5625 m
    frame = frame_with_depth([[0, 3, 4, 6, 8, 9]])
    assert depth_mask(frame, HAND_BAND).tolist() == [[False, False, True, True, True, False]]


@pytest.mark.parametrize(
    ("depth_scale", "raw_depth"),
    [
        pytest.param(MM_DEPTH_SCALE, [[199, 200, 450, 700, 701]], id="1 mm units"),
        pytest.param(TENTH_MM_DEPTH_SCALE, [[1999, 2000, 4500, 7000, 7001]], id="0.1 mm units"),
    ],
)
def test_depth_mask_includes_both_edges_at_real_sdk_depth_scales(depth_scale, raw_depth):
    frame = frame_with_depth(raw_depth, depth_scale=depth_scale)
    mask = depth_mask(frame, DepthRange(near_m=0.2, far_m=0.7))
    assert mask.tolist() == [[False, True, True, True, False]]


def test_depth_mask_excludes_zero_depth_even_when_near_is_zero():
    frame = frame_with_depth([[0, 4]])
    mask = depth_mask(frame, DepthRange(near_m=0.0, far_m=1.0))
    assert mask.tolist() == [[False, True]]


def test_depth_mask_is_none_without_depth():
    assert depth_mask(frame_without_depth(), HAND_BAND) is None


def test_apply_depth_mask_blacks_out_pixels_outside_the_band():
    # no reading, 0.25 m (inside), 0.5625 m (outside)
    frame = frame_with_depth([[0, 4, 9]])
    masked = apply_depth_mask(frame, HAND_BAND)
    assert masked.tolist() == [[[0, 0, 0], [4, 5, 6], [0, 0, 0]]]
    assert masked.dtype == np.uint8
    assert masked.flags.c_contiguous


def test_apply_depth_mask_leaves_frame_rgb_unfiltered():
    frame = frame_with_depth([[0, 4, 9]])
    apply_depth_mask(frame, HAND_BAND)
    assert frame.rgb.tolist() == [[[1, 2, 3], [4, 5, 6], [7, 8, 9]]]


def test_apply_depth_mask_without_depth_returns_an_unfiltered_copy():
    frame = frame_without_depth()
    masked = apply_depth_mask(frame, HAND_BAND)
    assert masked.tolist() == [[[200, 200, 200], [200, 200, 200]]]
    assert not np.shares_memory(masked, frame.rgb)
