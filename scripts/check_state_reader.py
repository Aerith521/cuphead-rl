"""In-game check of the faster observation reader (plugin >= 0.3.5) against the v0.3.4 one.

    uv run python scripts/check_state_reader.py                 # 150 steps per start stage
    uv run python scripts/check_state_reader.py --steps 300 --time-steps 600

Needs the Saltbaker fight loaded and no trainer connected. Plays random actions (always shooting) from
each start stage; after every step the same frame is read twice, with the new and the old reader, and
the two observations must be identical. Then it times plain stepping with each reader; the plugin's
own per-step build time is in BepInEx/LogOutput.log ([stats] build-obs).
"""
from __future__ import annotations

import argparse
import time

import numpy as np

from cuphead_rl import protocol as P
from cuphead_rl.client import CupheadClient

BLOCKS = {
    "header": slice(0, P.HEADER),
    "hazards": slice(P.HEADER, P.HEADER + P.MAX_HAZ * P.HAZ_DIM),
    "ext": slice(P.EXT, P.SOLID0),
    "solids": slice(P.SOLID0, P.SOLID0 + P.MAX_SOLID * P.SOLID_DIM),
    "targets": slice(P.TARGET0, P.TARGET0 + P.MAX_TARGET * P.TARGET_DIM),
}
DIRS = [0, P.A_LEFT, P.A_RIGHT]


def random_mask(rng) -> int:
    m = P.A_SHOOT | DIRS[rng.integers(3)]
    if rng.random() < 0.15:
        m |= P.A_JUMP
    if rng.random() < 0.05:
        m |= P.A_DASH
    if rng.random() < 0.2:
        m |= P.A_DOWN
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=150, help="compared steps per start stage")
    ap.add_argument("--time-steps", type=int, default=400, help="steps timed with each reader")
    ap.add_argument("--hp", type=int, default=20)
    ap.add_argument("--port", type=int, default=P.DEFAULT_PORT)
    args = ap.parse_args()

    rng = np.random.default_rng(0)
    c = CupheadClient(port=args.port)
    cfg = dict(render=False, mute=True, hide_ui=True, reset_speed=4)
    c.configure(**cfg)
    compared = same = 0
    bad: dict[str, int] = {}
    examples = []
    for stage in range(4):
        o = c.reset(stage=stage, hp=args.hp)
        for t in range(args.steps):
            o = c.step(random_mask(rng), 4)                      # built by the new reader
            old = c.configure(**cfg, legacy_reader=True)         # same frame, old reader
            again = c.configure(**cfg)                           # same frame, new reader again
            compared += 1
            if np.array_equal(o, old) and np.array_equal(o, again):
                same += 1
            else:
                for name, sl in BLOCKS.items():
                    if not np.array_equal(o[sl], old[sl]) or not np.array_equal(o[sl], again[sl]):
                        bad[name] = bad.get(name, 0) + 1
                if len(examples) < 5:
                    idx = np.flatnonzero((o != old) | (o != again))
                    examples.append((stage + 1, t, [(int(i), float(o[i]), float(old[i]), float(again[i]))
                                                    for i in idx[:6]]))
            if o[P.I_DEAD] > 0 or o[P.I_ENDING] > 0:
                o = c.reset(stage=stage, hp=args.hp)
        print(f"start stage {stage + 1}: compared {args.steps} steps, {int(o[P.I_N_HAZ])} hazards in the last one",
              flush=True)
    print(f"\nidentical observations: {same}/{compared}" + ("" if same == compared else f"; differing blocks {bad}"))
    for stage, t, diffs in examples:
        print(f"  stage {stage} step {t}: (index, new, old, new again) {diffs}")

    # timing: the same random play with each reader (resets included), alternating blocks
    rates = {False: [], True: []}
    for rep in range(2):
        for legacy in (False, True):
            c.configure(**cfg, legacy_reader=legacy)
            c.reset(stage=rep % 2, hp=args.hp)
            t0 = time.perf_counter()
            for _ in range(args.time_steps // 2):
                o = c.step(random_mask(rng), 4)
                if o[P.I_DEAD] > 0 or o[P.I_ENDING] > 0:
                    c.reset(stage=rep % 2, hp=args.hp)
            rates[legacy].append((args.time_steps // 2) / (time.perf_counter() - t0))
    c.configure(render=True, mute=False)
    print(f"steps/s with the new reader {np.mean(rates[False]):.0f}, old reader {np.mean(rates[True]):.0f} "
          f"(random play, includes resets)")


if __name__ == "__main__":
    main()
