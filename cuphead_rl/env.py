"""Gymnasium environment: Cuphead vs. Goopy Le Grande, driven through the RL Bridge plugin."""
from __future__ import annotations

from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from . import protocol as P
from .client import CupheadClient

# Game units: the arena is roughly x in [-640, 640], y in [-360, 360].
SX, SY = 640.0, 360.0
VEL_SCALE = 40.0  # units per decision step that map to 1.0

# Reward weights (episode total for killing the boss from full HP = W_DAMAGE + W_WIN)
W_DAMAGE = 10.0   # scaled by fraction of boss HP removed
W_HIT = 2.0       # per player HP lost
W_WIN = 10.0

# Action: [horizontal, vertical, jump, shoot, dash, super]
#   horizontal 0 none / 1 left / 2 right; vertical 0 none / 1 up / 2 down
ACTION_NVEC = np.array([3, 3, 2, 2, 2, 2])

HAZ_FEATS = 9  # dx, dy, w, h, is_enemy, is_projectile, is_parry, parryable, present
PLAYER_FEATS = 11
BOSS_FEATS = 15
OBS_DIM = PLAYER_FEATS + BOSS_FEATS + 1 + P.MAX_HAZ * HAZ_FEATS + len(ACTION_NVEC)


def action_to_mask(a: np.ndarray) -> int:
    h, v, jump, shoot, dash, sup = (int(x) for x in a)
    m = 0
    if h == 1:
        m |= P.A_LEFT
    elif h == 2:
        m |= P.A_RIGHT
    if v == 1:
        m |= P.A_UP
    elif v == 2:
        m |= P.A_DOWN
    if jump:
        m |= P.A_JUMP
    if shoot:
        m |= P.A_SHOOT
    if dash:
        m |= P.A_DASH
    if sup:
        m |= P.A_SUPER
    return m


def mask_to_action(m: int) -> np.ndarray:
    """Inverse of action_to_mask (the lock button has no action slot and is dropped)."""
    h = 1 if m & P.A_LEFT else 2 if m & P.A_RIGHT else 0
    v = 1 if m & P.A_UP else 2 if m & P.A_DOWN else 0
    return np.array([h, v, bool(m & P.A_JUMP), bool(m & P.A_SHOOT), bool(m & P.A_DASH),
                     bool(m & P.A_SUPER)], dtype=np.int64)


class CupheadGoopyEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(
        self,
        port: int = P.DEFAULT_PORT,
        frame_skip: int = 4,
        max_seconds: float = 180.0,
        render_game: bool = True,
        mute: bool = True,
        speed: float = 1.0,
        hide_ui: bool = False,
        transport: str = "auto",
        client: CupheadClient | None = None,
    ):
        super().__init__()
        self.frame_skip = frame_skip
        self.max_steps = int(max_seconds * 60 / frame_skip)
        self.client = client or CupheadClient(port=port, transport=transport)
        self.client.configure(render=render_game, mute=mute, speed=speed, hide_ui=hide_ui)
        self.action_space = spaces.MultiDiscrete(ACTION_NVEC)
        self.observation_space = spaces.Box(-np.inf, np.inf, shape=(OBS_DIM,), dtype=np.float32)
        self._raw: np.ndarray | None = None
        self._prev_raw: np.ndarray | None = None
        self._last_action = np.zeros(len(ACTION_NVEC), dtype=np.int64)
        self._steps = 0

    # ----------------------------------------------------------------- gym API
    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        raw = self.client.reset()
        self._raw = raw
        self._prev_raw = raw
        self._last_action[:] = 0
        self._steps = 0
        return self._features(), self._info(raw)

    def step(self, action):
        action = np.asarray(action, dtype=np.int64)
        raw = self.client.step(action_to_mask(action), self.frame_skip)
        return self._transition(raw, action)

    def step_human(self):
        """One step played by the person at the controls (for recording demonstrations).
        Same return values as step(); info["action"] holds the action they took."""
        raw, mask = self.client.human_step(self.frame_skip)
        out = self._transition(raw, mask_to_action(mask))
        out[4]["action"] = self._last_action.copy()
        out[4]["mask"] = mask
        return out

    def _transition(self, raw: np.ndarray, action: np.ndarray):
        prev = self._raw
        self._prev_raw, self._raw = prev, raw
        self._last_action = action
        self._steps += 1

        hp_max = max(float(raw[P.I_BOSS_HP_MAX]), 1.0)
        dmg = max(0.0, float(prev[P.I_BOSS_HP] - raw[P.I_BOSS_HP])) / hp_max
        hit = max(0.0, float(prev[P.I_P_HP] - raw[P.I_P_HP]))
        won = self._won(raw)
        reward = W_DAMAGE * dmg - W_HIT * hit + (W_WIN if won else 0.0)

        terminated = bool(won or raw[P.I_DEAD] > 0 or raw[P.I_ENDING] > 0)
        truncated = (not terminated) and self._steps >= self.max_steps
        info = self._info(raw)
        info["damage_frac"] = dmg
        info["hits_taken"] = hit
        return self._features(), float(reward), terminated, truncated, info

    def close(self):
        self.client.close()

    # ----------------------------------------------------------------- helpers
    @staticmethod
    def _won(raw: np.ndarray) -> bool:
        return bool(raw[P.I_ENDING] > 0 and (raw[P.I_WON] > 0 or raw[P.I_BOSS_HP] <= 0))

    def _info(self, raw: np.ndarray) -> dict[str, Any]:
        hp_max = max(float(raw[P.I_BOSS_HP_MAX]), 1.0)
        return {
            "boss_hp_frac": float(raw[P.I_BOSS_HP]) / hp_max,
            "player_hp": float(raw[P.I_P_HP]),
            "phase": int(raw[P.I_BOSS_PHASE]),
            "won": self._won(raw),
            "frame": int(raw[P.I_FRAME]),
        }

    def _features(self) -> np.ndarray:
        o, q = self._raw, self._prev_raw
        px, py = o[P.I_P_X], o[P.I_P_Y]
        bx, by = o[P.I_BOSS_X], o[P.I_BOSS_Y]
        hp_max = max(float(o[P.I_BOSS_HP_MAX]), 1.0)

        player = [
            px / SX, py / SY,
            (px - q[P.I_P_X]) / VEL_SCALE, (py - q[P.I_P_Y]) / VEL_SCALE,
            o[P.I_P_HP] / 3.0, o[P.I_P_SUPER] / 50.0,
            o[P.I_P_GROUNDED], o[P.I_P_DASHING], o[P.I_P_PARRYING], o[P.I_P_DUCKING], o[P.I_P_VULNERABLE],
        ]

        phase = int(o[P.I_BOSS_PHASE])
        phase_oh = [1.0 if phase == k else 0.0 for k in range(3)]
        state = int(o[P.I_BOSS_STATE])
        state_oh = [1.0 if state == k else 0.0 for k in range(4)]
        boss = [
            (bx - px) / SX, (by - py) / SY, bx / SX, by / SY,
            (bx - q[P.I_BOSS_X]) / VEL_SCALE, (by - q[P.I_BOSS_Y]) / VEL_SCALE,
            max(float(o[P.I_BOSS_HP]), 0.0) / hp_max,
            *phase_oh, *state_oh, o[P.I_BOSS_DIR],
        ]

        haz = np.zeros((P.MAX_HAZ, HAZ_FEATS), dtype=np.float32)
        n = min(int(o[P.I_N_HAZ]), P.MAX_HAZ)
        if n:
            h = o[P.HEADER:P.HEADER + n * P.HAZ_DIM].reshape(n, P.HAZ_DIM)
            haz[:n, 0] = (h[:, 0] - px) / SX
            haz[:n, 1] = (h[:, 1] - py) / SY
            haz[:n, 2] = h[:, 2] / SX
            haz[:n, 3] = h[:, 3] / SY
            haz[:n, 4] = h[:, 4] == P.HAZ_ENEMY
            haz[:n, 5] = h[:, 4] == P.HAZ_PROJECTILE
            haz[:n, 6] = h[:, 4] == P.HAZ_PARRY
            haz[:n, 7] = h[:, 5]
            haz[:n, 8] = 1.0

        last = (self._last_action / np.maximum(ACTION_NVEC - 1, 1)).astype(np.float32)
        feats = np.concatenate([
            np.asarray(player, dtype=np.float32),
            np.asarray(boss, dtype=np.float32),
            np.asarray([o[P.I_GLOBAL_SPEED]], dtype=np.float32),
            haz.ravel(),
            last,
        ])
        return feats
