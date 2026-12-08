"""Check RealSense capture: find the camera, measure frame rate, and save preview images."""

from __future__ import annotations

import argparse
import logging
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from rps_vision.camera.base import CameraError, FrameSource
from rps_vision.camera.depth import DepthRange, depth_mask
from rps_vision.camera.preview import save_previews
from rps_vision.camera.realsense import DeviceInfo, RealSenseConfig, RealSenseSource, device_count
from rps_vision.types import Frame

logger = logging.getLogger("check_camera")


@dataclass(frozen=True, slots=True)
class CaptureStats:
    """Results of a timed capture run, plus the last frame it read."""

    last_frame: Frame
    fps: float
    dropped: int
    frames_without_depth: int
    capture_interval_ms: float | None


def parse_args() -> argparse.Namespace:
    """Parse command-line options, turning --depth-range into a DepthRange."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--frames", type=int, default=90, help="frames to time after warmup")
    parser.add_argument("--warmup", type=int, default=30, help="frames discarded for auto-exposure")
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument(
        "--depth-range",
        type=float,
        nargs=2,
        metavar=("NEAR_M", "FAR_M"),
        help="also report and save the near/far mask for this band, in meters",
    )
    parser.add_argument("--output", type=Path, default=Path("data/camera_check"))
    args = parser.parse_args()
    if args.frames < 2:
        parser.error("--frames must be at least 2 to measure a frame rate")
    if args.depth_range is not None:
        try:
            args.depth_range = DepthRange(*args.depth_range)
        except ValueError as exc:
            parser.error(str(exc))
    return args


def hand_ownership_back_to_user(paths: list[Path]) -> None:
    """Under sudo, chown the given paths to the invoking user."""
    uid, gid = os.environ.get("SUDO_UID"), os.environ.get("SUDO_GID")
    if os.geteuid() != 0 or uid is None or gid is None:
        return
    for path in paths:
        os.chown(path, int(uid), int(gid))


def center_depth_m(frame: Frame, half_size: int = 20) -> float | None:
    """Median valid depth in a small window at the image center, in meters."""
    depth_m = frame.depth_meters()
    if depth_m is None:
        return None
    h, w = depth_m.shape
    cy, cx = h // 2, w // 2
    patch = depth_m[cy - half_size : cy + half_size, cx - half_size : cx + half_size]
    valid = patch[patch > 0]
    return float(np.median(valid)) if valid.size else None


def capture_interval_ms(first: Frame, last: Frame) -> float | None:
    """Average camera time between frames from their capture timestamps, in milliseconds."""
    if first.capture_ms is None or last.capture_ms is None or last.frame_id <= first.frame_id:
        return None
    return (last.capture_ms - first.capture_ms) / (last.frame_id - first.frame_id)


def measure(source: FrameSource, frames: int, warmup: int) -> CaptureStats:
    """Discard warmup frames, then time the next frames and count gaps and missing depth."""
    for _ in range(warmup):
        source.read(timeout_s=5.0)

    first = source.read(timeout_s=2.0)
    start = time.monotonic()
    last = first
    frames_without_depth = int(not first.has_depth)
    for _ in range(frames - 1):
        last = source.read(timeout_s=2.0)
        frames_without_depth += int(not last.has_depth)
    elapsed = time.monotonic() - start

    fps = (frames - 1) / elapsed if elapsed > 0 else 0.0
    dropped = max(0, (last.frame_id - first.frame_id) - (frames - 1))
    return CaptureStats(last, fps, dropped, frames_without_depth, capture_interval_ms(first, last))


def report(stats: CaptureStats, frames: int, depth_range: DepthRange | None) -> None:
    """Log the frame rate, frame shapes, camera timestamps, and depth coverage."""
    frame = stats.last_frame
    logger.info(
        "Measured %.1f fps over %d frames (%d device frames dropped, %d without depth)",
        stats.fps,
        frames,
        stats.dropped,
        stats.frames_without_depth,
    )
    depth_text = "none" if frame.depth is None else f"{frame.depth.shape} {frame.depth.dtype}"
    logger.info(
        "RGB %s %s C-contiguous=%s, depth %s, depth_scale=%s m/unit",
        frame.rgb.shape,
        frame.rgb.dtype,
        frame.rgb.flags.c_contiguous,
        depth_text,
        frame.depth_scale,
    )
    if stats.capture_interval_ms is not None:
        logger.info(
            "Camera timestamps on the %s clock, %.1f ms between frames",
            frame.capture_clock,
            stats.capture_interval_ms,
        )
    if frame.depth is None:
        logger.warning("The last frame arrived without depth, so depth stats were skipped")
        return

    valid_fraction = np.count_nonzero(frame.depth) / frame.depth.size
    center = center_depth_m(frame)
    center_text = f"{center:.3f} m" if center is not None else "no valid depth"
    logger.info("Valid depth %.1f%% of pixels, center depth %s", 100 * valid_fraction, center_text)
    in_band = None if depth_range is None else depth_mask(frame, depth_range)
    if depth_range is not None and in_band is not None:
        logger.info(
            "%.1f%% of pixels inside %.2f-%.2f m",
            100 * in_band.mean(),
            depth_range.near_m,
            depth_range.far_m,
        )


def missing_root_on_macos() -> bool:
    """Whether the script is running on macOS without root."""
    return sys.platform == "darwin" and os.geteuid() != 0


def log_device(info: DeviceInfo | None) -> None:
    """Log the streaming device and warn when it is not on USB 3."""
    if info is None:
        return
    logger.info(
        "Found %s serial=%s firmware=%s usb=%s",
        info.name,
        info.serial,
        info.firmware,
        info.usb_type,
    )
    if info.usb_type and not info.usb_type.startswith("3"):
        logger.warning("Device is on USB %s. Depth at 30 fps needs USB 3.", info.usb_type)


def main() -> int:
    """Run the camera check and return a process exit code."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    args = parse_args()

    if missing_root_on_macos():
        logger.error("On macOS the camera can only be opened as root. Rerun with sudo.")
        return 2
    config = RealSenseConfig(width=args.width, height=args.height, fps=args.fps)
    try:
        if device_count() == 0:
            logger.error(
                "No RealSense device visible (euid=%d). On macOS rerun with sudo.", os.geteuid()
            )
            return 2
        with RealSenseSource(config) as source:
            log_device(source.device_info)
            stats = measure(source, args.frames, args.warmup)
    except CameraError as exc:
        logger.error("%s", exc)
        return 1
    report(stats, args.frames, args.depth_range)

    created_dirs = [path for path in (args.output, *args.output.parents) if not path.exists()]
    written: list[Path] = []
    try:
        written = save_previews(stats.last_frame, args.output, args.depth_range)
    except OSError as exc:
        logger.error("%s", exc)
        return 1
    finally:
        hand_ownership_back_to_user([path for path in (*created_dirs, *written) if path.exists()])
    logger.info("Saved %s to %s", ", ".join(p.name for p in written), args.output.resolve())
    return 0


if __name__ == "__main__":
    sys.exit(main())
