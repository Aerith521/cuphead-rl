"""Offline check of cuphead_rl.s4_rules.rollout (Ms. Chalice on Saltbaker's sinking stage-4 platforms) against
recorded stage-4 episodes: from every step, replay the buttons really sent for the next H steps and compare the
predicted feet / x after each step with the recording (only while she takes no hit and stays in stage 4).
Also: how often the pit is predicted when it happens (and when it does not).

    .venv/Scripts/python.exe scripts/s4_sim_check.py [data dir] [n_files]
"""
import glob
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from cuphead_rl import protocol as P  # noqa: E402
from cuphead_rl import salt_env as SE  # noqa: E402
from cuphead_rl import s4_rules as R  # noqa: E402
from cuphead_rl.player_sim import FRAMES, Tracker  # noqa: E402

H = 9


def main():
    d = sys.argv[1] if len(sys.argv) > 1 else "data/salt_s4_spec_v2"
    nf = int(sys.argv[2]) if len(sys.argv) > 2 else 40
    files = sorted(glob.glob(os.path.join(d, "*.npz")), key=os.path.getmtime)[-nf:]
    err_f = {k: [] for k in (1, 3, 6, 9)}
    err_x = {k: [] for k in (1, 3, 6, 9)}
    old_f = {k: [] for k in (1, 3, 6, 9)}
    pit_cases = [0, 0]      # pit within H steps: [count, predicted]
    nopit = [0, 0]          # no pit within H: [count, predicted]
    ms = []
    for f in files:
        z = np.load(f)
        raw = z["raw"].astype(np.float32)
        acts = SE.masks_to_actions(z["masks"])
        tr = Tracker()
        for t in range(len(acts)):
            tr.observe(raw[t])
            if int(raw[t, P.I_STAGE_ORD]) == R.STAGE4 and t + H < len(raw):
                seg = slice(t + 1, t + H + 1)
                clean = ((raw[seg, P.I_STAGE_ORD] == R.STAGE4).all() and (np.diff(raw[t:t + H + 1, P.I_P_HP]) >= 0).all()
                         and raw[t, P.I_P_VULNERABLE] > 0)
                plan = acts[t:t + H][None].astype(np.int64)
                c = time.perf_counter()
                pb, feet, par, _ = R.rollout_plans(tr, plan, raw[t], raw[t - 1] if t else None)
                ms.append(1000 * (time.perf_counter() - c))
                pf = feet[0, FRAMES - 1::FRAMES]
                px = pb[0, FRAMES - 1::FRAMES, 0]
                line = float(raw[t, P.I_PIT_Y])
                real_pit = bool((np.diff(raw[t:t + H + 1, P.I_P_HP]) < 0).any() and
                                (raw[t:t + H + 1, P.I_P_FEET_Y] <= line + 40).any())
                if line != 0:
                    pred_pit = bool((feet[0] < line).any())
                    if real_pit:
                        pit_cases[0] += 1
                        pit_cases[1] += pred_pit
                    elif clean:
                        nopit[0] += 1
                        nopit[1] += pred_pit
                if clean:
                    ob = tr.rollout(plan)       # the stage-2 simulator (flat floor), for comparison
                    for k in err_f:
                        err_f[k].append(abs(pf[k - 1] - raw[t + k, P.I_P_FEET_Y]))
                        err_x[k].append(abs(px[k - 1] - raw[t + k, P.I_P_X]))
                        ofeet = ob[0, k * FRAMES - 1, 1] - (pb[0, k * FRAMES - 1, 1] - pf[k - 1])
                        old_f[k].append(abs(ofeet - raw[t + k, P.I_P_FEET_Y]))
            tr.sent(acts[t])
    print(f"{len(files)} files from {d}: {len(err_f[1])} clean stage-4 steps, rollout {np.mean(ms):.2f} ms "
          f"(p90 {np.percentile(ms, 90):.2f}, first call compiles)")
    for k in err_f:
        ef, ex, eo = np.array(err_f[k]), np.array(err_x[k]), np.array(old_f[k])
        print(f"  {k} steps ahead: feet error p50 {np.median(ef):6.1f} p90 {np.percentile(ef, 90):6.1f} | x p50 "
              f"{np.median(ex):5.1f} p90 {np.percentile(ex, 90):6.1f} | flat-floor sim feet p50 {np.median(eo):6.1f} "
              f"p90 {np.percentile(eo, 90):6.1f}")
    print(f"pit within {H} steps: {pit_cases[0]} cases, predicted {pit_cases[1] / max(pit_cases[0], 1):.1%}; "
          f"clean steps without one: predicted {nopit[1] / max(nopit[0], 1):.2%} of {nopit[0]}")


if __name__ == "__main__":
    main()
