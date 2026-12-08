import numpy as np
import pytest

from rps_vision.types import Frame


def blank_rgb(height: int = 2, width: int = 3) -> np.ndarray:
    """A black RGB image that satisfies the Frame contract."""
    return np.zeros((height, width, 3), dtype=np.uint8)


@pytest.mark.parametrize(
    "rgb",
    [
        pytest.param(blank_rgb()[..., ::-1], id="channel-flipped view, not contiguous"),
        pytest.param(np.zeros((2, 3, 3), dtype=np.float32), id="float pixels"),
        pytest.param(np.zeros((2, 3), dtype=np.uint8), id="single channel"),
        pytest.param(np.zeros((2, 3, 4), dtype=np.uint8), id="four channels"),
    ],
)
def test_frame_rejects_rgb_outside_the_handoff_contract(rgb):
    with pytest.raises(ValueError, match="rgb"):
        Frame(frame_id=0, timestamp=0.0, rgb=rgb)


@pytest.mark.parametrize(
    ("depth", "depth_scale"),
    [
        pytest.param(np.zeros((3, 2), dtype=np.uint16), 0.001, id="not aligned to rgb"),
        pytest.param(np.zeros((2, 3), dtype=np.float32), 0.001, id="not raw uint16 units"),
        pytest.param(np.zeros((2, 3), dtype=np.uint16), None, id="missing depth scale"),
        pytest.param(np.zeros((2, 3), dtype=np.uint16), 0.0, id="non-positive depth scale"),
    ],
)
def test_frame_rejects_inconsistent_depth(depth, depth_scale):
    with pytest.raises(ValueError, match="depth"):
        Frame(frame_id=0, timestamp=0.0, rgb=blank_rgb(), depth=depth, depth_scale=depth_scale)


def test_depth_meters_scales_raw_units_and_leaves_missing_readings_at_zero():
    depth = np.array([[0, 1000, 250], [4000, 0, 1]], dtype=np.uint16)
    frame = Frame(frame_id=0, timestamp=0.0, rgb=blank_rgb(), depth=depth, depth_scale=0.001)
    expected = [[0.0, 1.0, 0.25], [4.0, 0.0, 0.001]]
    np.testing.assert_allclose(frame.depth_meters(), expected, rtol=1e-6)


def test_depth_meters_is_none_without_depth():
    assert Frame(frame_id=0, timestamp=0.0, rgb=blank_rgb()).depth_meters() is None
