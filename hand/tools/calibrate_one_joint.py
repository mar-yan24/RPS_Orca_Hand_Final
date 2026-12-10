"""Calibrate one joint with a health check before and after.

Run from the repo root (see docs/setup.md for $PY):
    $PY hand/tools/calibrate_one_joint.py index_pip
    $PY hand/tools/calibrate_one_joint.py index_pip --mock

The result is written back into hand/config/calibration.yaml (--calibration), so
commit that file afterwards and every computer drives the hand with it.

Before calibration, every motor's goal position is synced to where it is now.
orca_core's routine turns torque on for the whole hand before it drives
anything, so a stale goal in a motor's RAM would make it jump.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from orca_core import load_hand
from orca_core.utils.cli import (
    connect_hand,
    print_calibration_progress,
    push_calibration_to_board,
    shutdown_hand,
)

HAND_DIR = Path(__file__).resolve().parents[1]

TEMP_LIMIT_C = 60.0


def health(hand, label: str) -> bool:
    ids = hand.config.motor_ids
    m2j = hand.config.motor_to_joint_dict
    st = hand.get_motor_state()
    read_ok = hand.motor_client.last_read_ok
    temps = hand.get_motor_temp()
    faults = hand.poll_faults()
    absent = hand.absent_motor_ids
    print(f"[{label}] read_ok={read_ok} absent={absent} faults={faults}")
    print("   " + "  ".join(f"{m}:{m2j[m]} {c:+.0f}mA {t:.0f}C" for m, c, t in zip(ids, st.current, temps)))
    hot = [m for m, t in zip(ids, temps) if t >= TEMP_LIMIT_C]
    if hot:
        print(f"   HOT motors (>= {TEMP_LIMIT_C} C): {hot}")
    return read_ok and not absent and not faults and not hot


def sync_goals_to_present(hand) -> None:
    pos = hand.get_motor_pos()
    if not hand.motor_client.last_read_ok:
        raise RuntimeError("position read failed; not syncing goals from a stale read")
    hand.write_motor_pos(list(hand.config.motor_ids), pos)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("joint")
    ap.add_argument("--config", default=str(HAND_DIR / "config" / "config.yaml"))
    ap.add_argument("--calibration", default=str(HAND_DIR / "config" / "calibration.yaml"))
    ap.add_argument("--mock", action="store_true")
    args = ap.parse_args()

    hand = load_hand(config_path=args.config, mock=args.mock,
                     calibration_path=None if args.mock else args.calibration)
    finished = []

    def progress(event):
        if event.get("event") == "calibration_done":
            finished.append(event)
        print_calibration_progress(event)

    try:
        connect_hand(hand, interactive=False)
        if args.joint not in hand.config.joint_ids:
            print(f"unknown joint {args.joint!r}", file=sys.stderr)
            return 2
        if not health(hand, "before"):
            print("Health check failed; not calibrating.", file=sys.stderr)
            return 1
        sync_goals_to_present(hand)
        hand.set_max_current(hand.config.max_current)
        hand.calibrate(joints=[args.joint], progress_callback=progress)
        hand.disable_torque()
        ok = health(hand, "after")
        motor = hand.config.joint_to_motor_map[args.joint]
        print(f"{args.joint}: motor {motor} limits={hand.motor_limits_dict.get(motor)} "
              f"travel={hand.calibration.motor_travel_measured_dict.get(args.joint)} deg "
              f"drive={hand.calibration.drive_current_measured_dict.get(args.joint)}")
        print(f"is_calibrated()={hand.is_calibrated(verbose=True)} stored flag={hand.calibrated}")
        return 0 if ok and finished else 1
    except KeyboardInterrupt:
        print("\nInterrupted.")
        return 130
    finally:
        shutdown_hand(hand)
        if finished and not args.mock:
            push_calibration_to_board(hand)


if __name__ == "__main__":
    raise SystemExit(main())
