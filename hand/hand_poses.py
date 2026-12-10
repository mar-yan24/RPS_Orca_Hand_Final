"""Hardcoded poses for the physical ORCA hand (or orca_core's mock hand).

Runs inside orca_core's environment, so nobody who isn't touching hardware
has to install orca_core:

    cd ../orca_core
    uv run python ../RPS_Orca_Hand_Final/hand/hand_poses.py --mock            # no hardware
    uv run python ../RPS_Orca_Hand_Final/hand/hand_poses.py --list
    uv run python ../RPS_Orca_Hand_Final/hand/hand_poses.py orca_core/models/v2/orcahand-right/config.yaml
    uv run python ../RPS_Orca_Hand_Final/hand/hand_poses.py CONFIG --pose fist point open

Poses are written as fractions of each joint's range of motion (0 = one
hardstop, 1 = the other), the same convention as orca_core's demo_poses.yaml.
That keeps them valid across hands whose calibrated ranges differ slightly;
``pose_from_fractions`` turns them into degrees and clamps into the ROM.
For MCP/PIP joints, higher = more flexed. Every pose lists all 17 joints:
anything it does not set is filled from NEUTRAL (orca-right's neutral_position
as fractions), so the sim (hand/sim_poses.py) and the real hand agree.

Order on hardware: configure_motor_chain -> (tendons wound) -> guided_tension
-> calibrate -> this script. It refuses to run on an uncalibrated hand rather
than letting init_joints() silently start a calibration.
"""

from __future__ import annotations

import argparse
import sys
import time

FINGERS = ("index", "middle", "ring", "pinky")


def _fingers(mcp: float, pip: float, names=FINGERS) -> dict[str, float]:
    return {f"{n}_{j}": v for n in names for j, v in (("mcp", mcp), ("pip", pip))}


# Fractions stay within ~0.1-0.9 so nothing is driven into a hardstop.
CURLED = _fingers(0.85, 0.9)
EXTENDED = _fingers(0.15, 0.1)
# Thumb values tuned by eye in hand/sim_poses.py; the thumb's joint directions
# match between sim and orca_core (checked against orca_core's kinematics).
THUMB_OUT = {"thumb_cmc": 0.3, "thumb_abd": 0.4, "thumb_mcp": 0.15, "thumb_dip": 0.15}
THUMB_UP = {"thumb_cmc": 0.2, "thumb_abd": 0.8, "thumb_mcp": 0.15, "thumb_dip": 0.1}
THUMB_TUCKED = {"thumb_cmc": 0.75, "thumb_abd": 0.6, "thumb_mcp": 0.65, "thumb_dip": 0.6}
SPLAY = {"index_abd": 0.1, "middle_abd": 0.5, "ring_abd": 0.7, "pinky_abd": 0.85}

# orcahand-right's config.yaml neutral_position, as fractions of v2 shared.yaml ROMs.
NEUTRAL = {
    "wrist": 0.43,
    "thumb_cmc": 0.58, "thumb_abd": 0.94, "thumb_mcp": 0.43, "thumb_dip": 0.26,
    "index_abd": 0.16, "index_mcp": 0.2, "index_pip": 0.13,
    "middle_abd": 0.46, "middle_mcp": 0.22, "middle_pip": 0.14,
    "ring_abd": 0.76, "ring_mcp": 0.17, "ring_pip": 0.18,
    "pinky_abd": 0.9, "pinky_mcp": 0.14, "pinky_pip": 0.09,
}  # fmt: skip

_POSES: dict[str, dict[str, float]] = {
    "open": {**EXTENDED, **THUMB_OUT, **SPLAY, "wrist": 0.4},
    "fist": {**CURLED, **THUMB_TUCKED, "wrist": 0.5},
    "pinch": {  # thumb-index tip pinch, from orca_core's demo
        "thumb_cmc": 0.45,
        "thumb_abd": 0.65,
        "thumb_mcp": 0.4,
        "thumb_dip": 0.75,
        "index_abd": 0.3,
        "index_mcp": 0.7,
        "index_pip": 0.75,
        **_fingers(0.25, 0.15, ("middle", "ring", "pinky")),
        "wrist": 0.45,
    },
    "point": {**CURLED, **_fingers(0.15, 0.1, ("index",)), **THUMB_TUCKED, "wrist": 0.45},
    "peace": {  # index + middle up in a V
        **CURLED,
        **_fingers(0.15, 0.1, ("index", "middle")),
        **THUMB_TUCKED,
        "index_abd": 0.1,
        "middle_abd": 0.7,
        "wrist": 0.45,
    },
    "thumbs_up": {**CURLED, **THUMB_UP, "wrist": 0.45},
}

POSES = {name: {**NEUTRAL, **pose} for name, pose in _POSES.items()}

DEFAULT_SEQUENCE = ("open", "fist", "open", "pinch", "point", "peace", "thumbs_up")


def main() -> int:
    from orca_core.utils.cli import (  # lazy: only hardware runs need orca_core
        add_hand_arguments,
        connect_hand,
        create_hand_from_args,
        shutdown_hand,
    )

    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    add_hand_arguments(parser)
    parser.add_argument(
        "--pose",
        nargs="+",
        choices=sorted(POSES),
        metavar="NAME",
        help=f"Poses to play in order (default: {' '.join(DEFAULT_SEQUENCE)}).",
    )
    parser.add_argument("--list", action="store_true", help="Print the pose names and exit.")
    parser.add_argument("--hold", type=float, default=1.5, help="Seconds to hold each pose.")
    parser.add_argument(
        "--num-steps",
        type=int,
        default=40,
        help="Interpolation waypoints per move (more = slower, gentler).",
    )
    parser.add_argument("--step-size", type=float, default=0.02, help="Seconds between waypoints.")
    args = parser.parse_args()

    if args.list:
        for name in POSES:
            print(name)
        return 0

    sequence = args.pose or DEFAULT_SEQUENCE
    hand = create_hand_from_args(args)
    try:
        connect_hand(hand)
        if not args.mock and not hand.is_calibrated(verbose=True):
            print(
                "Hand is not calibrated. Run orca_core's scripts/calibrate.py first.",
                file=sys.stderr,
            )
            return 1
        hand.init_joints()  # torque on, control mode, current limit, move to neutral

        targets = {name: hand.pose_from_fractions(POSES[name]) for name in sequence}
        for name in sequence:
            print(f"-> {name}")
            hand.set_joint_positions(
                targets[name], num_steps=args.num_steps, step_size=args.step_size
            )
            time.sleep(args.hold)

        print("-> neutral")
        hand.set_neutral_position(num_steps=args.num_steps, step_size=args.step_size)
        return 0
    except KeyboardInterrupt:
        print("\nInterrupted.")
        return 0
    finally:
        shutdown_hand(hand)


if __name__ == "__main__":
    raise SystemExit(main())
