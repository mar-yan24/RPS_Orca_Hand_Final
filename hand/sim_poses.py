"""Play the hardcoded poses from hand/hand_poses.py in the MuJoCo sim.

Same pose data the real hand runs, so you can check a pose here before sending
it to hardware. Needs mujoco, imageio and orca_sim; does not need orca_core.

    python hand/sim_poses.py                      # MP4 + contact sheet in hand/runs/poses/
    python hand/sim_poses.py --pose open fist
    mjpython hand/sim_poses.py --view             # live viewer (macOS needs mjpython)

A pose fraction becomes degrees exactly as orca_core does it on the hand (over
orca_core's v2 ROM), then goes through the sim<->real joint table below: name,
and sign. The sign matters: checked against orca_core's URDF-derived kinematics
(2026-12-09), every finger ABDUCTION joint turns the opposite way in the sim
(orca_core: + is toward the pinky; sim: + is toward the thumb). Thumb, MCP, PIP
and wrist agree. A calibrated hand's ROM differs a little from the defaults.
"""

from __future__ import annotations

import argparse
import pathlib
import sys
import time

import imageio
import mujoco
import numpy as np
from orca_sim import OrcaHandRight

sys.path.insert(0, str(pathlib.Path(__file__).parent))
from hand_poses import DEFAULT_SEQUENCE, POSES

# orca_core v2 default ROMs (degrees), from orca_core/models/v2/shared.yaml.
CORE_ROMS = {
    "wrist": (-64.46, 38.51),
    "thumb_cmc": (-40.86, 29.43), "thumb_abd": (-14.72, 53.97),
    "thumb_mcp": (-21.26, 103.93), "thumb_dip": (-12.57, 106.29),
    "index_abd": (-22.07, 28.64), "index_mcp": (-22.75, 103.69), "index_pip": (-9.01, 106.43),
    "middle_abd": (-28.6, 24.72), "middle_mcp": (-24.91, 100.0), "middle_pip": (-12.5, 106.93),
    "ring_abd": (-27.31, 21.48), "ring_mcp": (-23.74, 101.55), "ring_pip": (-12.8, 104.21),
    "pinky_abd": (-30.86, 27.76), "pinky_mcp": (-21.4, 100.76), "pinky_pip": (-12.62, 108.4),
}  # fmt: skip


def sim_sign(joint: str) -> int:
    """orca_core angle -> sim angle. Abduction is mirrored; everything else agrees."""
    return -1 if joint.endswith("_abd") and joint != "thumb_abd" else 1


# orca_core joint name -> sim actuator. The sim calls the thumb's last joint "pip".
_ABBR = {"thumb": "t", "index": "i", "middle": "m", "ring": "r", "pinky": "p"}


def sim_actuator(joint: str) -> str:
    if joint == "wrist":
        return "right_wrist_actuator"
    finger, part = joint.split("_")
    if joint == "thumb_dip":
        part = "pip"
    return f"right_{_ABBR[finger]}-{part}_actuator"


def pose_to_ctrl(model: mujoco.MjModel, pose: dict[str, float], warn: bool = True) -> np.ndarray:
    ctrl = np.zeros(model.nu)
    seen = set()
    for joint, frac in pose.items():
        idx = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, sim_actuator(joint))
        if idx < 0:
            raise KeyError(f"no sim actuator for {joint} ({sim_actuator(joint)})")
        core_lo, core_hi = CORE_ROMS[joint]
        target = np.radians(sim_sign(joint) * (core_lo + frac * (core_hi - core_lo)))
        lo, hi = model.actuator_ctrlrange[idx]
        ctrl[idx] = np.clip(target, lo, hi)
        if warn and abs(ctrl[idx] - target) > np.radians(2):
            print(
                f"  note: {joint} clipped by {np.degrees(abs(ctrl[idx] - target)):.0f} deg in sim"
            )
        seen.add(idx)
    missing = set(range(model.nu)) - seen
    if missing:
        raise KeyError(f"pose leaves sim actuators unset: {sorted(missing)}")
    return ctrl


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--pose", nargs="+", choices=sorted(POSES), metavar="NAME")
    ap.add_argument("--move-s", type=float, default=0.8, help="Seconds per move.")
    ap.add_argument("--hold-s", type=float, default=0.7, help="Seconds to hold each pose.")
    ap.add_argument("--zoom", type=float, default=1.4, help="Camera distance x model extent.")
    ap.add_argument("--azimuth", type=float, default=110.0, help="Camera angle (90 ~ palm).")
    ap.add_argument("--view", action="store_true", help="Live viewer instead of files.")
    ap.add_argument("--out", type=pathlib.Path, default=pathlib.Path(__file__).parent / "runs" / "poses")
    args = ap.parse_args()
    sequence = list(args.pose or DEFAULT_SEQUENCE)

    env = OrcaHandRight(version="v2", render_mode="human" if args.view else None)
    model, data = env.unwrapped.model, env.unwrapped.data
    dt = model.opt.timestep * env.unwrapped.frame_skip
    env.reset(seed=0)
    qadr = model.jnt_qposadr[model.actuator_trnid[:, 0]]  # each actuator's joint in qpos
    targets = {name: pose_to_ctrl(model, POSES[name]) for name in sequence}

    renderer = None if args.view else mujoco.Renderer(model, 480, 640)
    cam = mujoco.MjvCamera()  # free camera framed on the hand; the v2 scene has no named one
    mujoco.mjv_defaultFreeCamera(model, cam)
    cam.distance = model.stat.extent * args.zoom
    cam.azimuth, cam.elevation = args.azimuth, -15.0
    cam.lookat[2] = model.stat.center[2] * 1.4  # aim at the fingers, not the forearm
    fps = round(1 / dt)
    frames, stills = [], []

    def step(ctrl: np.ndarray) -> None:
        start = time.perf_counter()
        env.step(ctrl.astype(np.float32))
        if renderer is not None:
            renderer.update_scene(data, camera=cam)
            frames.append(renderer.render())
        else:
            time.sleep(max(0.0, dt - (time.perf_counter() - start)))

    current = data.ctrl.copy()
    for name in sequence:
        target = targets[name]
        n_move = max(1, round(args.move_s / dt))
        for k in range(1, n_move + 1):  # linear interpolation, like set_joint_positions
            step(current + (target - current) * k / n_move)
        for _ in range(round(args.hold_s / dt)):
            step(target)
        current = target
        err = np.degrees(np.abs(data.qpos[qadr] - target))
        worst = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, int(err.argmax()))
        print(f"{name:10s} max tracking error {err.max():5.1f} deg ({worst})")
        if renderer is not None:  # second angle for the sheet: palm side, thumb in view
            cam.azimuth = args.azimuth + 120
            renderer.update_scene(data, camera=cam)
            stills.append((name, frames[-1], renderer.render()))
            cam.azimuth = args.azimuth
    env.close()

    if renderer is None:
        return 0
    args.out.mkdir(parents=True, exist_ok=True)
    video = args.out / "poses.mp4"
    imageio.mimsave(video, frames[:: max(1, fps // 30)], fps=min(fps, 30))
    sheet = np.concatenate(
        [np.concatenate([back, palm], axis=0) for _, back, palm in stills], axis=1
    )
    imageio.imwrite(args.out / "poses_sheet.png", sheet)
    print(f"wrote {video} and {args.out / 'poses_sheet.png'} ({', '.join(sequence)})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
