"""Move one joint in orca_core's positive direction, hold, and return, to check its sign.

orca_core's convention: positive mcp/pip/dip = more flexed (curled toward the palm);
positive finger abduction = fingertip toward the pinky side (away from the thumb).
Only the tested motor gets torque, at a low current cap; every other motor stays limp.

Run from the repo root (see docs/setup.md for $PY):
    $PY hand/tools/direction_test.py pinky_pip
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

from orca_core import load_hand
from orca_core.utils.cli import connect_hand, shutdown_hand

HAND_DIR = Path(__file__).resolve().parents[1]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("joint")
    ap.add_argument("--config", default=str(HAND_DIR / "config" / "config.yaml"))
    ap.add_argument("--calibration", default=str(HAND_DIR / "config" / "calibration.yaml"))
    ap.add_argument("--delta", type=float, default=0.45, help="fraction of ROM to move in the positive direction")
    ap.add_argument("--cap", type=float, default=150.0, help="current cap for the tested motor, mA")
    ap.add_argument("--hold", type=float, default=3.0)
    ap.add_argument("--move-s", type=float, default=1.5)
    ap.add_argument("--mock", action="store_true")
    args = ap.parse_args()

    hand = load_hand(config_path=args.config, mock=args.mock,
                     calibration_path=None if args.mock else args.calibration)
    energized = False
    try:
        connect_hand(hand, interactive=False)
        cfg = hand.config
        m = cfg.joint_to_motor_map[args.joint]
        ids = list(cfg.motor_ids)
        idx = cfg.motor_id_to_idx_dict[m]
        if hand.absent_motor_ids or not hand.calibration._motor_ready(m):
            print(f"refusing: absent={hand.absent_motor_ids}, motor {m} calibrated={hand.calibration._motor_ready(m)}")
            return 1
        hand._compute_wrap_offsets_dict()
        lo, hi = cfg.joint_roms_dict[args.joint]
        span = hi - lo

        def joint_angle(st):
            return hand._motor_to_joint_pos(st.position)[args.joint]

        st = hand.get_motor_state()
        start = joint_angle(st)
        target = min(start + args.delta * span, lo + 0.9 * span)
        if target - start < 0.15 * span:
            print(f"refusing: {args.joint} is at {(start - lo) / span:.0%} of its range, too close to the "
                  "positive end to show a clear positive move. Move it back toward the other end first.")
            return 1
        print(f"{args.joint} (motor {m}, sign {'-' if cfg.joint_inversion_dict.get(args.joint) else '+'}): "
              f"now {start:.1f} deg ({(start - lo) / span:.0%} of ROM) -> {target:.1f} deg "
              f"({(target - lo) / span:.0%}), orca_core's positive direction")

        hand.write_motor_pos([m], [st.position[idx]])
        hand.set_max_current(args.cap)
        energized = True
        if hand.enable_torque([m]):
            print("torque enable not acknowledged")
            return 1

        peak, fails, motor_start = 0.0, 0, float(st.position[idx])

        def sample():
            nonlocal peak, fails
            s = hand.get_motor_state()
            if not hand.motor_client.last_read_ok:
                fails += 1
                if fails >= 3:
                    raise RuntimeError("motor reads failed 3x in a row")
                return None
            fails = 0
            peak = max(peak, abs(float(s.current[idx])))
            if peak > args.cap + 150:
                raise RuntimeError(f"current {peak:.0f} mA far above the {args.cap:.0f} mA cap")
            return s

        def move(a, b, seconds):
            n = max(2, round(seconds / 0.03))
            for k in range(1, n + 1):
                hand.set_joint_positions({args.joint: a + (b - a) * k / n})
                sample()
                time.sleep(0.03)

        print(f"moving for {args.move_s:.1f}s, holding {args.hold:.1f}s, then returning")
        move(start, target, args.move_s)
        t_end = time.perf_counter() + args.hold
        while time.perf_counter() < t_end:
            sample()
            time.sleep(0.05)
        s = hand.get_motor_state()
        reached = joint_angle(s)
        motor_moved = float(s.position[idx]) - motor_start
        temps = dict(zip(ids, hand.get_motor_temp()))
        errs = hand.motor_client.read_hardware_errors([m])
        move(reached, start, args.move_s)
        print(f"reached {reached:.1f} deg ({(reached - lo) / span:.0%} of ROM); motor turned {motor_moved:+.3f} rad; "
              f"peak {peak:.0f} mA; {temps[m]:.0f} C; hw error {errs.get(m)}")
        return 0
    except Exception as exc:
        print(f"STOP: {exc}")
        return 3
    finally:
        if energized:
            hand.disable_torque()
        shutdown_hand(hand)


if __name__ == "__main__":
    raise SystemExit(main())
