"""Offline check of the rule shield as a teacher (S2Shield.safe_moves, doomed) on recorded stage-2 (or, with a third
argument 0, stage-1) episodes.

Replays the buttons really pressed, and on every stage-2 step:
  - consistency: on vulnerable steps without an EX press, decide() calls the step doomed exactly when the movement
    set pressed is not among safe_moves() (the same continuations, two code paths);
  - labels: how often a step is informative (some movement sets safe, some not), how many are safe;
  - meaning: how often a hit lands within the next 9 steps after pressing a safe vs an unsafe movement set;
  - the two-phase safe_moves() gives the same sets as all 600 plans at once (_safe_moves_full);
  - time per call.
Use recordings without the stage-2 shield (data/salt_s2_spec_v1: heatmap shield only, ~1% replaced), so the
buttons are the policy's own.

    .venv/Scripts/python.exe scripts/s2_teacher_check.py [data dir] [n_files] [stage label, default 1]
    .venv/Scripts/python.exe scripts/s2_teacher_check.py data/salt_full_v1 40 0      (stage 1)
"""
import glob
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from cuphead_rl import protocol as P  # noqa: E402
from cuphead_rl import salt_env as S  # noqa: E402
from cuphead_rl.s2_shield import N_MOVES, S2Shield  # noqa: E402

AHEAD = 9


def move_index(a) -> int:
    return int(a[0]) * 8 + (4 if int(a[1]) == 2 else 0) + int(a[2]) * 2 + int(a[4])


def main():
    d = sys.argv[1] if len(sys.argv) > 1 else "data/salt_s2_spec_v1"
    nf = int(sys.argv[2]) if len(sys.argv) > 2 else 40
    stage = int(sys.argv[3]) if len(sys.argv) > 3 else 1
    files = sorted(glob.glob(os.path.join(d, "*.npz")), key=os.path.getmtime)[-nf:]
    sh = S2Shield(stages=(stage,))
    n = vul = informative = none_safe = mismatch = checked = doomed = 0
    n_safe, full_ms, decide_ms = [], [], []
    two_phase_bad = 0
    hits = {True: [0, 0], False: [0, 0]}         # safe pressed? -> [steps, steps followed by a hit]
    t0 = time.perf_counter()
    for f in files:
        z = np.load(f)
        raw = z["raw"].astype(np.float32)
        acts = S.masks_to_actions(z["masks"])
        hp = raw[:, P.I_P_HP]
        sh.reset()
        for t in range(len(acts)):
            sh.observe_state(raw[t])
            safe = sh.safe_moves()
            if safe is not None:
                c = time.perf_counter()
                ref = sh._safe_moves_full()
                full_ms.append(1000 * (time.perf_counter() - c))
                two_phase_bad += int((ref != safe).any())
            c = time.perf_counter()
            sh.decide(acts[t], shield=False)
            decide_ms.append(1000 * (time.perf_counter() - c))
            if safe is None:
                continue
            n += 1
            if raw[t, P.I_P_VULNERABLE] <= 0:
                continue
            vul += 1
            k = int(safe.sum())
            n_safe.append(k)
            informative += 0 < k < N_MOVES
            none_safe += k == 0
            doomed += sh.doomed
            ok = bool(safe[move_index(acts[t])])
            if acts[t][5] == 0:
                checked += 1
                mismatch += sh.doomed == ok          # doomed must mean "not safe"
            if t + AHEAD < len(hp):
                hits[ok][0] += 1
                hits[ok][1] += bool((np.diff(hp[t:t + AHEAD + 1]) < 0).any())
    wall = time.perf_counter() - t0
    ms = np.array(sh.teacher_ms)
    n_safe = np.array(n_safe)
    print(f"{len(files)} files from {d}: {n} steps in stage label {stage}, {vul} vulnerable ({wall:.0f} s)")
    print(f"two-phase safe_moves vs all 600 plans at once: {two_phase_bad} of {n} steps differ")
    print(f"consistency: decide's doomed vs safe_moves on {checked} steps without EX: {mismatch} disagree")
    print(f"labels: informative (some safe, some not) {informative / vul:.1%} of vulnerable steps, none safe "
          f"{none_safe / vul:.1%}; safe sets per step mean {n_safe.mean():.1f} of {N_MOVES}, "
          f"p10/p50/p90 {np.percentile(n_safe, 10):.0f}/{np.percentile(n_safe, 50):.0f}/{np.percentile(n_safe, 90):.0f}")
    print(f"the buttons pressed were doomed on {doomed / vul:.1%} of vulnerable steps")
    for ok in (True, False):
        s, h = hits[ok]
        print(f"  pressed a {'safe  ' if ok else 'unsafe'} movement set: {s:6d} steps, hit within {AHEAD} steps "
              f"after {h / max(s, 1):.1%}")
    print(f"safe_moves: {ms.mean():.2f} ms mean, p50 {np.percentile(ms, 50):.2f}, p90 {np.percentile(ms, 90):.2f}, "
          f"max {ms.max():.1f} (first call compiles); all 600 plans {np.mean(full_ms):.2f} ms; decide "
          f"{np.mean(decide_ms):.2f} ms")


if __name__ == "__main__":
    main()
