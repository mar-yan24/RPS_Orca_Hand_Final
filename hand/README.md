# hand/: the robot's throw on the ORCA hand

Makes the ORCA hand throw rock, paper, or scissors, on the physical hand or in the MuJoCo sim.

| File | What it does |
|---|---|
| `rock_paper_scissors.py` | `perform(hand, move)`: three fist pumps for the countdown, then the throw. Also a command line: type 1, 2 or 3 |
| `hand_poses.py` | The poses (open, fist, pinch, point, peace, thumbs_up), set as fractions of each joint's range. Rock is `fist`, paper is `open`, scissors is `peace` |
| `sim_poses.py` | Plays every pose in the sim and saves a video plus a contact sheet to `hand/runs/poses/` |
| `config/config.yaml` | Our hand's orca_core config (see [Our hand's config](#our-hands-config)) |
| `safe_rps.py` | The throws on the physical hand with current monitoring and automatic torque-off. Use this for demos (see [HARDWARE.md](HARDWARE.md)) |
| `config/calibration.yaml` | Our hand's calibration, loaded by `safe_rps.py` so any laptop can drive the hand |
| `tools/` | `direction_test.py` (check a joint's sign) and `calibrate_one_joint.py` |

## Calling it from the game

```python
import sys
sys.path.insert(0, "hand")
from rock_paper_scissors import make_hand, perform

hand = make_hand("real")   # or "sim", or "mock" (orca_core's fake hand, no hardware)
perform(hand, 2)           # 1 rock, 2 paper, 3 scissors
hand.close()               # torque off
```

`perform` blocks until the throw is finished. Make the hand once and reuse it for every round, because connecting takes a few seconds and moves the hand to its neutral pose.

## Running it

**Physical hand.** This runs in [orca_core](https://github.com/orcahand/orca_core)'s environment. Clone orca_core next to this repo and run `uv sync` inside it, then:

```sh
cd ../orca_core
VIRTUAL_ENV= uv run python ../RPS_Orca_Hand_Final/hand/rock_paper_scissors.py --backend real
VIRTUAL_ENV= uv run python ../RPS_Orca_Hand_Final/hand/rock_paper_scissors.py --backend mock   # no hardware
```

The hand has to be tensioned and calibrated first. The script refuses to run on an uncalibrated hand.

For demos, run `hand/safe_rps.py` instead. It watches motor currents, cuts torque if anything strains, and brings our hand's calibration with it. See [HARDWARE.md](HARDWARE.md).

**Sim.** This needs `mujoco`, `imageio[ffmpeg]` and [orca_sim](https://github.com/orcahand/orca_sim), installed from source:

```sh
git clone https://github.com/orcahand/orca_sim.git ../orca_sim
git -C ../orca_sim checkout 05e00dafd0a6eb2186d69d4e351c252a7bcffadd
pip install -e ../orca_sim "mujoco>=3.13" "imageio[ffmpeg]"

mjpython hand/rock_paper_scissors.py          # opens a viewer; type 1/2/3 (on Linux, use python)
python hand/sim_poses.py                      # render every pose
```

## Our hand's config

`config/config.yaml` is orca_core's `orcahand-right` config written out as a standalone file, with two changes. `thumb_mcp: -15` instead of `15`: on our build the thumb's proximal phalanx (PP) is wound the opposite way. That was confirmed on hardware: driving motor 15 in its positive direction moves the thumb outward. `index_abd: -4` instead of `4`: a direction test showed `+4` swings the index toward the thumb ([HARDWARE.md](HARDWARE.md)).

Pass this config to every orca_core script for our hand, calibration included. Calibration uses the sign to tell flexing from extending, so calibrating with orca_core's stock config would swap the thumb's limits. `rock_paper_scissors.py` uses this config by default.

## Sim and hardware joint directions

Finger abduction turns the opposite way in the sim and in orca_core, as checked against orca_core's kinematics. `sim_poses.py` flips it, so the same pose data works in both.
