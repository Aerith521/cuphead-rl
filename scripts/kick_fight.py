"""Puts every listed game back into the Saltbaker fight if it left it (e.g. scene 0 after a test's last win),
so a training run's connect() does not wait forever. Only works for games that have shown the fight before
(a freshly started game reloads Goopy instead).

    uv run python scripts/kick_fight.py 50555-50558
"""
import sys

from cuphead_rl import protocol as P
from cuphead_rl.affinity import parse_ports
from cuphead_rl.client import CupheadClient

for port in parse_ports(sys.argv[1] if len(sys.argv) > 1 else "50555-50558"):
    try:
        c = CupheadClient(port=port)
        ob = c.observe()
        if ob[P.I_BOSS_HP_MAX] <= 0 or int(ob[P.I_SCENE]) != P.SCENE_SALTBAKER:
            ob = c.reset(stage=3, hp=9)
        print(port, "scene", int(ob[P.I_SCENE]), "boss hp max", ob[P.I_BOSS_HP_MAX], flush=True)
        c.close()
    except Exception as e:  # noqa: BLE001
        print(port, "error", type(e).__name__, e, flush=True)
