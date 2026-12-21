"""Compares TCP vs shared memory, and render/UI settings, on round-trip latency and env throughput.
The plugin log ([stats] lines) splits each frame into game scripts vs engine/physics/render.

    uv run python scripts/diag_transport.py
"""
from __future__ import annotations

import argparse
import statistics
import time

import numpy as np

from cuphead_rl import CupheadClient
from cuphead_rl import protocol as P

RUNS = [
    # name, transport, render, hide_ui, steps
    ("tcp  render=0", "tcp", False, False, 1500),
    ("shm  render=0", "shm", False, False, 1500),
    ("shm  render=0 hideUI", "shm", False, True, 1500),
    ("shm  render=1", "shm", True, False, 1000),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=P.DEFAULT_PORT)
    args = ap.parse_args()
    rng = np.random.default_rng(0)
    rows = []
    for name, transport, render, hide_ui, n_steps in RUNS:
        with CupheadClient(port=args.port, transport=transport) as c:
            c.configure(render=render, mute=True, hide_ui=hide_ui)
            c.reset()
            lat = []
            for _ in range(1000):
                t0 = time.perf_counter()
                c.observe()
                lat.append((time.perf_counter() - t0) * 1000)
            rtt = statistics.median(lat)

            resets = 0
            t0 = time.perf_counter()
            for _ in range(n_steps):
                o = c.step(int(rng.integers(0, 256)), 4)
                if o[P.I_ENDING] > 0 or o[P.I_DEAD] > 0:
                    c.reset()
                    resets += 1
            wall = time.perf_counter() - t0
            sps = n_steps / wall
            rows.append((name, c.transport, rtt, sps, sps * 4 / 60, resets))
            print(f"{name:24s} transport={c.transport} rtt median={rtt:.3f} ms  {sps:6.1f} steps/s "
                  f"= {sps * 4 / 60:5.2f}x realtime  ({resets} resets)", flush=True)

    print(f"\n{'run':24s} {'rtt ms':>8s} {'steps/s':>8s} {'x real':>7s} {'resets':>6s}")
    for name, tr, rtt, sps, xr, resets in rows:
        print(f"{name:24s} {rtt:8.3f} {sps:8.1f} {xr:7.2f} {resets:6d}")


if __name__ == "__main__":
    main()
