"""A toy stand-in with the same observation and action spaces as CupheadGoopyEnv, for testing the
training code without the game. It is not a model of the fight, just a small control task with the
same kind of decisions: line up with a moving target and shoot while grounded to score; jump in the
last few steps before a hazard arrives or lose HP.

Random play scores about -5 per episode; good play about +20 (target destroyed).
"""
from __future__ import annotations

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .env import ACTION_NVEC, OBS_DIM, PLAYER_FEATS, W_DAMAGE, W_HIT, W_WIN

AIR_STEPS = 4      # a jump keeps the player airborne this many steps
HIT_PER_SHOT = 0.01


class ToyGoopyEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, max_steps: int = 300):
        super().__init__()
        self.max_steps = max_steps
        self.action_space = spaces.MultiDiscrete(ACTION_NVEC)
        self.observation_space = spaces.Box(-np.inf, np.inf, shape=(OBS_DIM,), dtype=np.float32)

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        r = self.np_random
        self.px, self.bx = r.uniform(-1, 1), r.uniform(-0.8, 0.8)
        self.bdir = 1.0 if r.random() < 0.5 else -1.0
        self.hp, self.boss, self.t, self.air, self.haz = 3, 1.0, 0, 0, -1
        return self._obs(), self._info(False, 0.0)

    def step(self, action):
        h, v, jump, shoot, dash, sup = (int(x) for x in action)
        self.t += 1
        self.px = float(np.clip(self.px + (-0.06 if h == 1 else 0.06 if h == 2 else 0.0), -1, 1))
        self.bx += 0.01 * self.bdir
        if abs(self.bx) > 0.8:
            self.bdir = -self.bdir
        if jump and self.air == 0:
            self.air = AIR_STEPS

        reward, hit = 0.0, 0.0
        if shoot and self.air == 0 and abs(self.px - self.bx) < 0.15:
            self.boss -= HIT_PER_SHOT
            reward += W_DAMAGE * HIT_PER_SHOT
        if self.haz < 0:
            if self.np_random.random() < 0.05:
                self.haz = int(self.np_random.integers(6, 12))
        elif self.haz > 0:
            self.haz -= 1
        else:  # arrives now
            if self.air == 0:
                self.hp -= 1
                hit = 1.0
                reward -= W_HIT
            self.haz = -1
        if self.air > 0:
            self.air -= 1

        won = self.boss <= 1e-9
        if won:
            reward += W_WIN
        terminated = won or self.hp <= 0
        truncated = (not terminated) and self.t >= self.max_steps
        info = self._info(won, hit)
        return self._obs(), float(reward), terminated, truncated, info

    def _info(self, won: bool, hit: float) -> dict:
        return {"boss_hp_frac": max(self.boss, 0.0), "player_hp": float(self.hp), "phase": 0,
                "won": won, "hits_taken": hit}

    def _obs(self) -> np.ndarray:
        o = np.zeros(OBS_DIM, np.float32)
        o[0] = self.px
        o[4] = self.hp / 3.0
        o[6] = 1.0 if self.air == 0 else 0.0
        o[PLAYER_FEATS + 0] = self.bx - self.px
        o[PLAYER_FEATS + 2] = self.bx
        o[PLAYER_FEATS + 4] = self.bdir
        o[PLAYER_FEATS + 6] = self.boss
        haz0 = PLAYER_FEATS + 15 + 1
        if self.haz >= 0:
            o[haz0 + 0] = self.haz / 10.0
            o[haz0 + 5] = 1.0
            o[haz0 + 8] = 1.0
        return o
