# Running the physical hand

`safe_rps.py` plays the same throws as `rock_paper_scissors.py` (same `perform()`, same poses) on
the real hand. It also watches every motor's current the whole time and cuts torque if anything
strains. Use it instead of `rock_paper_scissors.py --backend real` on hardware.

## Demo quick start

1. Set up the venv with steps 1 and 2 of [docs/setup.md](../docs/setup.md). The hand only needs
   numpy and orca_core; the camera and gesture steps aren't needed to run the hand.
2. Turn on the 12 V supply and plug the hand's USB-C into the laptop (a data cable, not charge-only).
3. From the repo root, run a slow check first, then play:

```sh
$PY hand/safe_rps.py --gestures --move-s 2.0       # open, fist, open, peace, open, slowly
$PY hand/safe_rps.py --move-s 0.35 --settle 0.1    # type 1 rock, 2 paper, 3 scissors; q quits
```

Ctrl+C at any time opens the hand and turns torque off. If you see `!!! SAFETY STOP`, torque is
already off on every motor. The line says why.

## What safe_rps.py does

- **No surprise calibration.** It never calls orca_core's `init_joints()`, which silently starts a
  full calibration (every joint driven into its hardstops) when the calibration on file is incomplete.
- **No jump at power-on.** Before torque comes on, it points each motor's goal at where the motor
  is, so nothing jumps toward an old target.
- **Current cap.** 300 mA per finger motor (`--cap`). Every joint stays 5% of its range away from
  either hardstop (`--margin`).
- **Ease on stall.** A motor at 270 mA or more that has stopped moving for 0.3 s gets its goal
  reset to where it is, so it holds the pose instead of pushing. It remembers how far that joint got
  in that pose, so the countdown fist pumps don't strain the same joint again.
- **Torque off on every motor** if a motor stays at 270 mA or more for 1.5 s, reads 450 mA once,
  stops answering (3 failed bus reads), sets a hardware error flag, or reaches 60 °C, or if the
  wrist ends more than 20° off target. The wrist motor has no current sensor, so it's checked by position.
- **Watchdog.** A background thread keeps sampling during holds and while the prompt waits for input.
- **Logs.** Every sample (current and position per motor) goes to `hand/runs/rps_*.csv`, which git ignores.

Run `$PY hand/safe_rps.py --help` for every limit.

## Our hand's config and calibration

- **`config/config.yaml`** is orcahand-right with two signs flipped for our build:
  - `thumb_mcp: -15`: the thumb PP is wound the opposite way.
  - `index_abd: -4`: on 2026-12-10 a direction test showed that `+4` swings the index toward the
    thumb, while orca_core's right-hand model puts positive abduction toward the pinky side.

  `pinky_pip` stays at the stock `-11`, which the same test confirmed.
- **`config/calibration.yaml`** is the hand's calibration, made with that config on 2026-12-10.
  `safe_rps.py` and the tools load it by default, so any laptop can drive the hand without
  calibrating it. The hand's own board holds an older calibration from before the sign fixes.
  Without this file, orca_core falls back to the board's copy, finds index_pip, index_abd and
  pinky_pip uncalibrated, and `safe_rps.py` refuses to start. Pass `--local-calibration` to use a
  computer's own orca store instead.
- **Changing a sign** in `config.yaml` makes orca_core drop that joint's calibration: each joint's
  calibration records its signed motor. Recalibrate the joint, then commit `config/calibration.yaml`:

```sh
$PY hand/tools/direction_test.py index_abd        # watch which way it moves
$PY hand/tools/calibrate_one_joint.py index_abd   # writes into config/calibration.yaml
```

- **`tools/direction_test.py JOINT`** moves one joint in orca_core's positive direction and back,
  at 150 mA with every other motor limp. Positive means more flexed for mcp/pip/dip joints, and
  toward the pinky side for finger abduction. Watching which way the joint actually moves is the
  only way to check a sign: calibration records both hardstops whichever way the sign points.
- **`tools/calibrate_one_joint.py JOINT`** runs orca_core's calibration for that one joint. It
  checks the bus before and after and points every motor's goal at where it is first. Calibration
  presses each hardstop at the motor's ceiling (910 mA on the finger motors).

## What to expect (2026-12-10 runs)

- **Rock:** thumb_cmc, thumb_mcp, pinky_mcp and index_mcp stop short of a full fist at 300 mA.
  They get eased and hold at low current. pinky_mcp is over-tensioned: at calibration its motor
  turned 35°, against about 110° on a typical hand.
- **pinky_abd:** about 15% short of its target in every pose.
- **Paper:** holding it draws a steady ~200 mA on thumb_mcp, index_mcp and middle_pip.
- **Full speed:** all three throws ran at 0.35 s per move with no safety stop. Motors stayed
  under 40 °C.

Not done yet: `scripts/try_throw.py` (the camera game) can only play against the sim. To play the
real hand against the camera, it needs a real-hand opponent that runs the countdown pumps in the
background while the camera keeps reading.
