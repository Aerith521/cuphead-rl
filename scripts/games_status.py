"""Which game instances are up and in the Saltbaker fight (for parallel runs with --ports).

    uv run python scripts/games_status.py --ports 50555-50558

Each check connects, reads one frozen frame and lets go; a game nobody is connected to is not disturbed
beyond that. A port held by a running script shows as "busy".
"""
from __future__ import annotations

import argparse
import socket

from cuphead_rl import protocol as P
from cuphead_rl.affinity import game_pid, parse_ports
from cuphead_rl.client import BridgeError, CupheadClient


def status(port: int) -> str:
    pid = game_pid(port)
    if pid is None:
        return "not running"
    try:
        c = CupheadClient(port=port, timeout=5.0, transport="tcp")
    except OSError as e:
        return f"pid {pid}, no answer ({e})"
    try:
        o = c.observe()
    except (BridgeError, OSError, socket.timeout):
        return f"pid {pid}, busy (another script is connected?)"
    finally:
        c.close()
    if o[P.I_BOSS_HP_MAX] <= 0:
        return f"pid {pid}, not in a boss fight (menu / map): training / collection sends it into the fight itself"
    scene = int(o[P.I_SCENE]) if len(o) >= P.OBS_LEN_V03 else -1
    if scene == P.SCENE_SALTBAKER:
        chalice = len(o) >= P.OBS_LEN_V03 and o[P.I_P_CHALICE] > 0
        mode = {0: "Easy", 1: "Regular", 2: "Expert"}.get(int(o[P.I_MODE]), "?")
        return f"pid {pid}, READY: Saltbaker ({mode}{', Ms. Chalice' if chalice else ', NOT Ms. Chalice'})"
    return f"pid {pid}, in another boss fight (scene {scene})"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ports", default="50555-50558")
    args = ap.parse_args()
    for port in parse_ports(args.ports):
        print(f"port {port}: {status(port)}", flush=True)


if __name__ == "__main__":
    main()
