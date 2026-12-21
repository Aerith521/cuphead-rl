"""Lockstep check: after each STEP the game must have advanced exactly the frames requested.

    uv run python scripts/check_lockstep.py            # both transports
    uv run python scripts/check_lockstep.py shm
"""
import sys

import numpy as np
from cuphead_rl import CupheadClient
from cuphead_rl import protocol as P

failures = 0
for transport in sys.argv[1:] or ["tcp", "shm"]:
  rng = np.random.default_rng(0)
  with CupheadClient(transport=transport) as c:
    c.configure(render=False, mute=True)
    for trial in range(2):
        o = c.reset()
        exp = int(o[P.I_FRAME])
        bad = []
        for i in range(400):
            n = int(rng.integers(1, 5))
            mask = int(rng.choice([0, P.A_LEFT, P.A_RIGHT, P.A_SHOOT, P.A_JUMP]))
            o = c.step(mask, n)
            exp += n
            got = int(o[P.I_FRAME])
            if got != exp:
                bad.append((i, n, exp, got))
                exp = got
            if o[P.I_ENDING] > 0:
                break
        failures += len(bad)
        print(f"{transport} trial {trial}: steps={i+1} mismatches={len(bad)} first={bad[:6]}")
print("PASS" if failures == 0 else f"FAIL: {failures} steps advanced the wrong number of frames")
sys.exit(1 if failures else 0)
