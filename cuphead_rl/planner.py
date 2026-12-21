"""Planner: picks Ms. Chalice's movement every step, looking 1 s ahead; the policy keeps the rest.

Upgrade of map_shield.MapShield (0.4 s, 36 held button sets, only steps in when the risk is above 0.3):
  - the motion model and the heatmap answer up to 15 steps (1 s) ahead (motion_v2 / dmap_v2);
  - plans have two parts: one way of moving for the first `switch` steps (e.g. run left), then another
    (e.g. jump): 24 first parts (left/none/right x duck x jump x dash) x 7 second parts (left/none/right x
    jump, or keep the first part);
  - every step the safest plan's first step is pressed, unless the policy's own movement (held for the
    whole second) is about as safe (within keep_margin): then the policy moves as it wanted;
  - the policy still decides aim (up), shooting, EX and lock: the network does the damage, the planner the
    dodging. Replanned every step (receding horizon), so only the first step of a plan is ever pressed.

Risk of a plan = chance the player's box is touched at any of the heatmap's horizons along the path the
motion model predicts, or (Saltbaker stage 4) that the path drops into the pit: LevelPit hurts whoever
falls below a line, and it is no hazard collider, so the heatmap never sees it. Recorded Dreamer fights:
38% of stage-4 hits were pit falls (box bottom ~-420 at the hit, falling ~100 px a step); floors in stages
1-3 are at -310 / -362, and only 1.4% of safe stage-4 steps had the box bottom below -380. While the player cannot be hurt (after a hit, while rolling) the policy moves freely.
Same interface as danger.Shield / MapShield (__call__, observe, own_risk), so ShieldWrapper, MapWrapper and
scripts/eval_shield.py take it.
"""
from __future__ import annotations

import numpy as np
import torch

from . import protocol as P
from .danger_map import X_RANGE, DangerMap, LiveTokens
from .map_shield import EX_COST, PIT_Y, MapShield  # noqa: F401  (PIT_Y: the pit rule lives in MapShield)
from .motion import MotionModel, state_features

MOVE_HEADS = (0, 1, 2, 4)  # horizontal, vertical (down = duck / roll with dash), jump, dash


def movement_sets() -> tuple[np.ndarray, np.ndarray]:
    """First parts (24, 4) and second parts (6, 4) as values of MOVE_HEADS; vertical 2 = down, else
    filled in from the policy's aim."""
    first = np.array([[x, 2 if d else 0, j, s] for x in range(3) for d in range(2) for j in range(2) for s in range(2)])
    second = np.array([[x, 0, j, 0] for x in range(3) for j in range(2)])
    return first, second


class Planner(MapShield):
    def __init__(self, dmap: DangerMap, motion: MotionModel, switch: int = 4, keep_margin: float = 0.05,
                 device: str = "cpu", pit: bool = True):
        self.device = torch.device(device)
        self.dmap, self.motion = dmap.to(self.device).eval(), motion.eval()
        self.steps = int(motion.steps)
        hs = [h for h in dmap.cfg.horizons if h <= self.steps]
        if max(hs) < self.steps:
            print(f"planner: the heatmap answers up to {max(hs)} steps, the motion model {self.steps}")
        self.hs = np.asarray(hs)
        self.hidx = np.asarray([dmap.cfg.horizons.index(h) for h in hs])
        self.horizon = int(self.hs.max())
        self.switch, self.keep_margin = int(switch), float(keep_margin)
        self.pit = bool(pit)
        self._pit = None
        self.tau, self.margin = 0.0, keep_margin
        self.first, self.second = movement_sets()
        self.tok = LiveTokens()
        self.cuda_graph = None
        self.reset()

    def reset(self) -> None:
        super().reset()
        self.own_risk = 0.0
        self.last_plan: np.ndarray | None = None

    def _plans(self, action: np.ndarray) -> np.ndarray:
        """(n, steps, 7): every first part then every second part (or the first part kept), with the
        policy's aim, shooting, EX (first step only) and lock."""
        A, B = self.first, self.second
        n_a, n_b = len(A), len(B) + 1
        base = np.repeat(np.asarray(action, np.int64)[None, None], self.steps, 1)  # (1, steps, 7)
        base[..., 5] = 0
        base[:, 0, 5] = action[5]
        plans = np.repeat(base, n_a * n_b, 0)
        aim = 1 if action[1] == 1 else 0
        for i, a in enumerate(A):
            for j in range(n_b):
                p = plans[i * n_b + j]
                p[:, list(MOVE_HEADS)] = a
                if j < len(B):
                    p[self.switch:, list(MOVE_HEADS)] = B[j]
                v = p[:, 1]
                v[v != 2] = aim  # not ducking: aim as the policy does
        return plans

    def _own(self, action: np.ndarray) -> np.ndarray:
        p = np.repeat(np.asarray(action, np.int64)[None, None], self.steps, 1)
        p[:, 1:, 5] = 0
        return p

    @torch.inference_mode()
    def decide(self, action, shield: bool = True) -> tuple[np.ndarray, float, bool]:
        action = np.asarray(action, np.int64)
        raw = self._state[1]
        a = action.copy()
        if not (a[5] == 1 and raw[P.I_P_SUPER] >= EX_COST):
            a[5] = 0  # EX without a full card does nothing
        plans = np.concatenate([self._own(a), self._plans(a)])
        risk = self._plan_risk(plans)
        own = float(risk[0])
        self.own_risk = own
        out, r, replaced = action, own, False
        if shield and raw[P.I_P_VULNERABLE] > 0:
            j = 1 + int(np.argmin(risk[1:]))
            if risk[j] < own - self.keep_margin:
                out = action.copy()
                out[list(MOVE_HEADS)] = plans[j, 0, list(MOVE_HEADS)]
                r, replaced = float(risk[j]), True
                self.last_plan = plans[j]
        self.last_risks = risk
        self.acts = (self.acts + [out])[-2:]
        return out, r, replaced


def load(map_path, motion_path, **kw) -> Planner:
    from .danger_map import load as load_map
    from .motion import load_model
    return Planner(load_map(map_path), load_model(motion_path), **kw)
