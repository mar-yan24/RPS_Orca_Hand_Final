"""Monitored rock-paper-scissors on the ORCA hand.

Plays the repo's throws (rock_paper_scissors.perform, poses from hand_poses.py)
through a hand wrapper that reads every motor's current on each control step,
and in a background watchdog between moves (holds, and while waiting for input):

- a finger motor at >= --stall-ma that has stopped moving for --ease-s is
  eased: its goal is reset to where it is, so it holds the pose without pushing.
  The angle it reached is remembered for that pose, so later repeats of the pose
  (the countdown pumps) aim there instead of straining again
- a motor still at >= --stall-ma for --stall-s, one reading above --spike-ma,
  failed bus reads (a motor dropped out), a latched hardware error, a motor at
  --temp-abort degrees, or the wrist (no current sensor) lagging its target by
  --wrist-err degrees: torque off on every motor and stop

Startup never calibrates (orca_core's init_joints() would, on a hand whose
calibration file is incomplete) and syncs each motor's goal to where it is
before torque comes on, so nothing jumps. Every joint is kept --margin of its
range away from either hardstop. Each run logs all samples to runs/*.csv.

Uses hand/config/config.yaml and hand/config/calibration.yaml, so any computer can
drive our hand without calibrating it first. Run from the repo root (see docs/setup.md
for $PY):
    $PY hand/safe_rps.py --move-s 0.35 --settle 0.1     # type 1/2/3, q to quit
    $PY hand/safe_rps.py --moves 1 2 3                  # three throws, slower
    $PY hand/safe_rps.py --gestures --move-s 2.0        # slow open/fist/peace check
    $PY hand/safe_rps.py --mock --gestures              # no hardware
"""

from __future__ import annotations

import argparse
import csv
import datetime
import pathlib
import sys
import threading
import time
from dataclasses import dataclass

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from hand_poses import NEUTRAL, POSES  # noqa: E402
from rock_paper_scissors import MOVES, perform  # noqa: E402

DEFAULT_CONFIG = HERE / "config" / "config.yaml"
DEFAULT_CALIBRATION = HERE / "config" / "calibration.yaml"
GESTURE_TEST = ("open", "fist", "open", "peace", "open")


@dataclass
class Limits:
    current_cap_ma: float = 300.0
    stall_ma: float = 270.0
    stall_speed_rad_s: float = 0.3
    ease_s: float = 0.3
    stall_s: float = 1.5
    spike_ma: float = 450.0
    temp_warn_c: float = 50.0
    temp_abort_c: float = 60.0
    wrist_err_deg: float = 20.0
    frac_margin: float = 0.05
    max_read_failures: int = 3


class SafetyAbort(RuntimeError):
    pass


class MonitoredHand:
    """Drop-in for rock_paper_scissors.OrcaCoreHand: go(pose, seconds) and close()."""

    def __init__(self, config: pathlib.Path, limits: Limits, move_s: float,
                 settle_s: float = 0.4, mock: bool = False, log_dir: pathlib.Path | None = None,
                 calibration: pathlib.Path | None = None):
        from orca_core import load_hand

        self.limits, self.move_s, self.settle_s, self.mock = limits, move_s, settle_s, mock
        self.log_dir = log_dir
        self.dt = 0.03
        cal = None if mock or calibration is None else str(calibration)
        self.hand = load_hand(config_path=str(config), calibration_path=cal, mock=mock)
        print(f"Config {config}; calibration "
              + ("synthetic (mock)" if mock else cal or "from this computer's orca store"))
        self.energized = False
        self.stopped = False
        self.tripped: str | None = None
        self.sensed: list[int] = []
        self.eased: dict[int, float] = {}
        self.reach: dict[tuple[str, str], float] = {}
        self.pose_label = "startup"
        self.pose_peaks: dict[int, float] = {}
        self._log = None
        self._last_state = None
        self._busy = threading.Lock()
        self._stop_watch = threading.Event()
        self._watcher: threading.Thread | None = None

    def start(self) -> None:
        """Connect, check, energize in place, then ease to neutral. Raises SafetyAbort."""
        from orca_core.utils.cli import connect_hand

        h, limits = self.hand, self.limits
        connect_hand(h, interactive=False)
        self.ids = list(h.config.motor_ids)
        self.m2j = h.config.motor_to_joint_dict
        self.j2m = h.config.joint_to_motor_map
        self.wrist_id = self.j2m.get("wrist")

        if h.absent_motor_ids:
            raise SafetyAbort(f"motors {h.absent_motor_ids} did not answer at connect")
        if not (h.is_calibrated(verbose=True) and h.calibrated):
            raise SafetyAbort("hand is not fully calibrated; this runner never calibrates")

        # Motors with no current register (the wrist here) read 0 mA; they are position-checked.
        ceilings = h.motor_client.read_current_limits() or {}
        self.sensed = [m for m in self.ids if ceilings.get(m) is not None and m != self.wrist_id]
        if self.mock:
            print("Mock hand: its currents are synthetic, so current checks are off.")
            self.sensed = []
        self.peaks = {m: 0.0 for m in self.ids}
        self.stall_t = {m: 0.0 for m in self.ids}
        self.strain_t = {m: 0.0 for m in self.ids}
        self.ease_count = {m: 0 for m in self.ids}
        self.read_failures = 0
        self.phase = "startup"
        self._last_t = time.perf_counter()
        self._log = self._open_log(self.log_dir) if self.log_dir else None

        self._check_temps_and_errors()
        pos = h.get_motor_pos()
        if not h.motor_client.last_read_ok:
            raise SafetyAbort("position read failed before torque-on")
        h.write_motor_pos(self.ids, pos)
        h.set_max_current(limits.current_cap_ma)
        self.energized = True
        h.set_control_mode(h.config.control_mode)
        h.set_max_current(limits.current_cap_ma)
        failed = h.enable_torque()
        if failed:
            raise SafetyAbort(f"torque enable not acknowledged by motors {failed}")
        h._compute_wrap_offsets_dict()
        print(f"Torque on, holding in place. Cap {limits.current_cap_ma:.0f} mA; ease a stalled motor "
              f"after {limits.ease_s:.1f}s at >= {limits.stall_ma:.0f} mA; torque off after "
              f"{limits.stall_s:.1f}s there or {limits.spike_ma:.0f} mA once.")
        self._watcher = threading.Thread(target=self._watch, daemon=True)
        self._watcher.start()
        self.go(NEUTRAL, seconds=max(2.5, 2 * self.move_s), label="neutral")

    def _open_log(self, log_dir: pathlib.Path):
        log_dir.mkdir(parents=True, exist_ok=True)
        path = log_dir / f"rps_{datetime.datetime.now():%Y%m%d_%H%M%S}.csv"
        f = path.open("w", newline="")
        w = csv.writer(f)
        w.writerow(["t", "phase"] + [f"{self.m2j[m]}_mA" for m in self.ids]
                   + [f"{self.m2j[m]}_rad" for m in self.ids])
        print(f"Logging every sample to {path}")
        self._t0 = time.perf_counter()
        return f, w

    def _watch(self) -> None:
        """Keep sampling whenever no move is running, so holds are watched too."""
        last_health = time.perf_counter()
        while not self._stop_watch.wait(0.05):
            if self.stopped or not self._busy.acquire(blocking=False):
                continue
            try:
                self._sample()
                if time.perf_counter() - last_health > 2.0:
                    self._check_temps_and_errors()
                    last_health = time.perf_counter()
            except SafetyAbort as exc:
                self.tripped = str(exc)
                self.emergency_stop(self.tripped)
            except Exception as exc:
                self.tripped = f"monitor could not read the hand ({exc})"
                self.emergency_stop(self.tripped)
            finally:
                self._busy.release()

    def _sample(self):
        h, lim = self.hand, self.limits
        st = h.get_motor_state()
        now = time.perf_counter()
        dt, self._last_t = min(now - self._last_t, 0.2), now
        if not h.motor_client.last_read_ok:
            self.read_failures += 1
            if self.read_failures >= lim.max_read_failures:
                raise SafetyAbort(f"motor reads failed {self.read_failures}x in a row "
                                  "(a motor likely dropped off the bus)")
            return self._last_state
        self.read_failures = 0
        if self._log:
            self._log[1].writerow([f"{now - self._t0:.3f}", self.phase]
                                  + [f"{c:.0f}" for c in st.current]
                                  + [f"{p:.4f}" for p in st.position])
        for i, m in enumerate(self.ids):
            if m not in self.sensed:
                continue
            a = abs(float(st.current[i]))
            self.peaks[m] = max(self.peaks[m], a)
            self.pose_peaks[m] = max(self.pose_peaks.get(m, 0.0), a)
            if a >= lim.spike_ma:
                raise SafetyAbort(f"{self.m2j[m]} (motor {m}) spiked to {a:.0f} mA")
            high = a >= lim.stall_ma
            slow = abs(float(st.velocity[i])) < lim.stall_speed_rad_s
            self.stall_t[m] = self.stall_t[m] + dt if high else 0.0
            self.strain_t[m] = self.strain_t[m] + dt if (high and slow) else 0.0
            if self.strain_t[m] >= lim.ease_s and m not in self.eased:
                self._ease(m, float(st.position[i]), st.position)
            elif self.stall_t[m] >= lim.stall_s:
                raise SafetyAbort(f"{self.m2j[m]} (motor {m}) held >= {lim.stall_ma:.0f} mA "
                                  f"for {self.stall_t[m]:.1f}s: straining against something")
        self._last_state = st
        return st

    def _ease(self, motor_id: int, present_rad: float, all_positions) -> None:
        """Hold a stalled motor where it stopped, and remember that reach for this pose."""
        self.hand.write_motor_pos([motor_id], [present_rad])
        self.eased[motor_id] = present_rad
        joint = self.m2j[motor_id]
        angle = self.hand._motor_to_joint_pos(all_positions).get(joint)
        if angle is not None:
            self.reach[(self.pose_label, joint)] = angle
        self.ease_count[motor_id] += 1
        self.stall_t[motor_id] = self.strain_t[motor_id] = 0.0

    def _check_temps_and_errors(self) -> float:
        h, lim = self.hand, self.limits
        errors = h.motor_client.read_hardware_errors(self.ids)
        bad = {self.m2j[m]: e for m, e in errors.items() if e}
        if bad:
            raise SafetyAbort(f"hardware error flags set: {bad}")
        temps = dict(zip(self.ids, h.get_motor_temp()))
        if self.mock:
            return max(temps.values())
        hottest = max(temps, key=temps.get)
        if temps[hottest] >= lim.temp_abort_c:
            raise SafetyAbort(f"{self.m2j[hottest]} at {temps[hottest]:.0f} C")
        if temps[hottest] >= lim.temp_warn_c:
            print(f"  WARNING: {self.m2j[hottest]} at {temps[hottest]:.0f} C")
        return temps[hottest]

    def go(self, pose: dict[str, float], seconds: float | None = None, label: str | None = None) -> None:
        if self.tripped:
            raise SafetyAbort(self.tripped)
        with self._busy:
            self._go(pose, seconds or self.move_s, label or self._name(pose))

    def _go(self, pose: dict[str, float], seconds: float, label: str) -> None:
        h, lim = self.hand, self.limits
        self.phase, self.pose_label, self.pose_peaks, self.eased = label, label, {}, {}
        fracs = {j: min(max(v, lim.frac_margin), 1 - lim.frac_margin) for j, v in pose.items()}
        wanted = h.pose_from_fractions(fracs).as_dict()
        target = dict(wanted)
        limited = []
        for j in target:
            if (label, j) in self.reach and target[j] is not None:
                target[j] = self.reach[(label, j)]
                limited.append(j)
        st = self._sample()
        start = h._motor_to_joint_pos(st.position)
        joints = [j for j in target if start.get(j) is not None and target[j] is not None]

        t_begin = time.perf_counter()
        n = max(2, round(seconds / self.dt))
        for k in range(1, n + 1):
            t0 = time.perf_counter()
            s = k / n
            s = s * s * (3 - 2 * s)
            wp = {j: start[j] + (target[j] - start[j]) * s for j in joints
                  if self.j2m.get(j) not in self.eased}
            if wp:
                h.set_joint_positions(wp)
            self._sample()
            time.sleep(max(0.0, self.dt - (time.perf_counter() - t0)))
        settle_end = time.perf_counter() + self.settle_s
        while time.perf_counter() < settle_end:
            self._sample()
            time.sleep(self.dt)

        reached = h._motor_to_joint_pos(self._sample().position)
        lag = self._lag(target, reached)
        short = self._lag(wanted, reached)
        if "wrist" in lag and lag["wrist"][1] > lim.wrist_err_deg:
            raise SafetyAbort(f"wrist {lag['wrist'][1]:.0f} deg off target after settling")
        hottest = self._check_temps_and_errors()
        top = sorted(self.pose_peaks.items(), key=lambda kv: -kv[1])[:4]
        eased = [f"{self.m2j[m]} -{short[self.m2j[m]][0]:.0%}" for m in self.eased if self.m2j[m] in short]
        capped = [f"{j} -{short[j][0]:.0%}" for j in limited if self.j2m.get(j) not in self.eased and j in short]
        lagging = [f"{j} {frac:.0%}" for j, (frac, _) in lag.items()
                   if frac > 0.12 and j != "wrist" and self.j2m.get(j) not in self.eased and j not in limited]
        print(f"  {label:<9} {time.perf_counter() - t_begin:4.1f}s  peak "
              + ", ".join(f"{self.m2j[m]} {a:.0f}" for m, a in top)
              + f" mA | hottest {hottest:.0f} C"
              + (f" | eased (stalled, holding): {', '.join(eased)}" if eased else "")
              + (f" | aimed at learned reach: {', '.join(capped)}" if capped else "")
              + (f" | short of target: {', '.join(lagging)}" if lagging else ""))
        self.phase = f"{label}-hold"

    def _lag(self, target, reached) -> dict[str, tuple[float, float]]:
        roms = self.hand.config.joint_roms_dict
        out = {}
        for j, want in target.items():
            got = reached.get(j)
            if want is None or got is None or j not in roms:
                continue
            span = abs(roms[j][1] - roms[j][0]) or 1.0
            out[j] = (abs(want - got) / span, abs(want - got))
        return out

    @staticmethod
    def _name(pose: dict[str, float]) -> str:
        body = {k: v for k, v in pose.items() if k != "wrist"}
        for name, p in POSES.items():
            if all(abs(p[k] - body[k]) < 1e-9 for k in body if k in p):
                return name
        return "pose"

    def emergency_stop(self, reason: str) -> None:
        if self.stopped:
            return
        self.stopped = True
        print(f"\n!!! SAFETY STOP: {reason}", flush=True)
        try:
            failed = self.hand.disable_torque()
            print("    Torque off on every motor." if not failed
                  else f"    Torque off, but motors {failed} did not acknowledge.")
        except Exception as exc:
            print(f"    Torque-off failed: {exc}. Cut the 12 V supply.")
        st = self._last_state
        if st is not None:
            print("    last currents: " + "  ".join(
                f"{self.m2j[m]} {abs(c):.0f}" for m, c in zip(self.ids, st.current) if m in self.sensed),
                flush=True)

    def summary(self) -> None:
        if not self.sensed:
            return
        print("Peak current per joint this run (mA), and times eased:")
        rows = [f"{self.m2j[m]:<11}{self.peaks[m]:5.0f}" + (f" e{self.ease_count[m]}" if self.ease_count[m] else "   ")
                for m in self.sensed]
        for i in range(0, len(rows), 4):
            print("   " + "   ".join(rows[i:i + 4]))

    def close(self) -> None:
        from orca_core.utils.cli import shutdown_hand

        self._stop_watch.set()
        if self._watcher is not None:
            self._watcher.join(timeout=1.0)
        if self._log:
            self._log[0].close()
            self._log = None
        shutdown_hand(self.hand)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--config", type=pathlib.Path, default=DEFAULT_CONFIG)
    ap.add_argument("--calibration", type=pathlib.Path, default=DEFAULT_CALIBRATION,
                    help="calibration.yaml to drive with (default: the one committed beside the config)")
    ap.add_argument("--local-calibration", action="store_true",
                    help="use this computer's own orca calibration store instead of --calibration")
    ap.add_argument("--mock", action="store_true", help="orca_core's simulated hand")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--gestures", action="store_true", help=f"play {' -> '.join(GESTURE_TEST)}")
    mode.add_argument("--moves", type=int, nargs="+", choices=sorted(MOVES), help="throws to play, then exit")
    ap.add_argument("--move-s", type=float, default=1.2, help="seconds per move (repo's speed is 0.35)")
    ap.add_argument("--hold", type=float, default=1.5, help="seconds to hold each throw or gesture")
    ap.add_argument("--settle", type=float, default=0.4, help="seconds watched after each move before the next")
    ap.add_argument("--no-countdown", action="store_true", help="skip the three fist pumps")
    ap.add_argument("--cap", type=float, default=300.0, help="goal-current limit per finger motor, mA")
    ap.add_argument("--stall-ma", type=float, default=270.0)
    ap.add_argument("--ease-s", type=float, default=0.3)
    ap.add_argument("--stall-s", type=float, default=1.5)
    ap.add_argument("--spike-ma", type=float, default=450.0)
    ap.add_argument("--temp-abort", type=float, default=60.0)
    ap.add_argument("--wrist-err", type=float, default=20.0, help="degrees")
    ap.add_argument("--margin", type=float, default=0.05, help="fraction of ROM kept from each hardstop")
    args = ap.parse_args()

    if args.stall_ma >= args.cap:
        ap.error("--stall-ma must be below --cap, or a stalled motor can never trip it")
    limits = Limits(current_cap_ma=args.cap, stall_ma=args.stall_ma, ease_s=args.ease_s,
                    stall_s=args.stall_s, spike_ma=args.spike_ma, temp_abort_c=args.temp_abort,
                    wrist_err_deg=args.wrist_err, frac_margin=args.margin)

    hand = MonitoredHand(args.config, limits, args.move_s, settle_s=args.settle,
                         mock=args.mock, log_dir=HERE / "runs",
                         calibration=None if args.local_calibration else args.calibration)
    try:
        hand.start()
        if args.gestures:
            for name in GESTURE_TEST:
                hand.go(POSES[name], label=name)
                time.sleep(args.hold)
        elif args.moves:
            for move in args.moves:
                print(f"-> {MOVES[move]}")
                perform(hand, move, countdown=not args.no_countdown)
                time.sleep(args.hold)
        else:
            while True:
                raw = input("1 = rock, 2 = paper, 3 = scissors, q = quit: ").strip().lower()
                if raw in ("q", "quit", "exit"):
                    break
                if raw not in ("1", "2", "3"):
                    print("  type 1, 2 or 3")
                    continue
                print(f"  -> {perform(hand, int(raw), countdown=not args.no_countdown)}")
        hand.go(POSES["open"], seconds=max(1.5, args.move_s), label="open")
        if hand.tripped:
            raise SafetyAbort(hand.tripped)
        hand.summary()
        return 0
    except SafetyAbort as exc:
        if hand.energized:
            hand.emergency_stop(str(exc))
            hand.summary()
        else:
            print(f"Refusing to start: {exc}", file=sys.stderr)
        return 3
    except (KeyboardInterrupt, EOFError):
        print()
        if hand.energized and not hand.stopped:
            try:
                hand.go(POSES["open"], seconds=1.5, label="open")
            except SafetyAbort as exc:
                hand.emergency_stop(str(exc))
        return 0
    except Exception as exc:
        if hand.energized:
            hand.emergency_stop(f"unexpected error: {exc}")
        else:
            print(f"Could not start: {exc}\nCheck that the 12 V supply is on and the hand's USB-C "
                  "data cable is plugged into this computer.", file=sys.stderr)
        return 2
    finally:
        hand.close()


if __name__ == "__main__":
    raise SystemExit(main())
