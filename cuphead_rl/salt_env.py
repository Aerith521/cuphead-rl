"""Gymnasium environment: Ms. Chalice vs. Chef Saltbaker (DLC final boss), through RL Bridge plugin >= 0.3.1.

There are no human demonstrations for this fight, so training relies on the plugin's practice knobs:
each episode can start at any of the boss's 4 named stages and with more HP than the game gives.
An episode always runs on from its start stage to a win, a death or the time limit, so a policy that
clears a stage keeps practising the next one. Evaluation uses stage 0 and hp 0 (the real fight).

Stages (game code names): 0 Main - thrown food; 1 PhaseTwo - turrets on the table, their deaths hurt
the boss; 2 PhaseThree - the boss bounces, cutters and fires; 3 PhaseFour - falling platforms between
closing pillars, shoot the dark heart. Each stage is worth W_STAGE_DAMAGE for its damage and
W_CLEAR for finishing it, so a run started at stage 3 can earn as much per stage as one from stage 0.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from . import protocol as P
from .client import CupheadClient

SX, SY = 640.0, 360.0
VEL_SCALE = 40.0
CLIP = 3.0

# Boss HP at the start of each named stage, as a fraction of the total (Regular: 1500, 899, 359, 224 HP;
# the plugin's stage skip lands just under each trigger).
STAGE_START = np.array([1.0, 0.6, 0.24, 0.15, 0.0])
N_STAGES = 4
TURRET_STAGE = 1  # stage 2 (PhaseTwo): the boss only loses HP when a turret dies (47 HP a turret on Regular)


def effective_boss_hp(raw: np.ndarray) -> float:
    """Boss HP for the reward. In stage 2 the damage already dealt to the turrets' current lives counts as
    taken off the boss (scaled by what a turret's death pays the boss per HP of turret), so shooting a
    turret earns its share at once instead of a lump when it dies; when it dies the lump replaces the
    pending damage, so nothing is paid twice. Never below the stage's end, so the stage's total stays the
    same. Observations without turret data (plugin < 0.3.7) give the plain boss HP."""
    hp = float(raw[P.I_BOSS_HP])
    if len(raw) < P.OBS_LEN_V037 or int(raw[P.I_STAGE_ORD]) != TURRET_STAGE:
        return hp
    unpaid = float(raw[P.I_TURRET_UNPAID])
    if unpaid <= 0:
        return hp
    kills, turret_hp = float(raw[P.I_TURRET_KILLS]), float(raw[P.I_TURRET_HP])
    scale = (float(raw[P.I_TURRET_PAID]) / kills) / turret_hp if kills > 0 and turret_hp > 0 else 1.0
    lo = STAGE_START[TURRET_STAGE + 1] * float(raw[P.I_BOSS_HP_MAX])
    return max(hp - unpaid * float(np.clip(scale, 0.25, 4.0)), min(hp, lo))

W_STAGE_DAMAGE = 10.0  # for removing all of one stage's HP
W_CLEAR = 5.0          # per stage finished
W_WIN = 10.0
W_HIT = 2.0            # per HP lost (default; salt_ppo_v2 uses 3)
W_ALIVE = 0.0          # per step alive in ALIVE_STAGES (default; salt_ppo_v2 uses 0.005)
ALIVE_STAGES = (0, 1)  # thrown food and turrets: the stages where staying alive was the problem in round 1
W_PARRY = 0.0          # per successful parry (default; salt_ppo_v3 uses 1). A parry fills super meter, and a
                       # parried Crackshot EX shot flies at the boss; pink things touched without a parry hurt.
RESET_SPEED = 4        # fast resets (plugin >= 0.3.4): k/60 s of game time per frame while resetting
HP_FEAT_CAP = 12.0     # HP above this reads as this in the observation (practice HP can go to 20)

# Action: [horizontal, vertical, jump, shoot, dash, super, lock]
#   horizontal 0 none / 1 left / 2 right; vertical 0 none / 1 up / 2 down.
#   Chalice: jump again in the air = double jump, down + dash = roll (invincible), dash into pink = parry,
#   lock = stand still and aim in any of 8 directions.
ACTION_NVEC = np.array([3, 3, 2, 2, 2, 2, 2])
A_SHOOT_HEAD, A_LOCK_HEAD = 3, 6

PLAYER_FEATS = 16
BOSS_FEATS = 6 + N_STAGES + 5 + 2   # position/velocity, stage one-hot, attack one-hot, hp, stage progress
# dx, dy, w, h, is_enemy, is_projectile, is_parry, parryable, present, then (since round 4) the hazard's
# velocity vx, vy per step from hazard_repr.HazardTracker: from one frame alone the policy cannot tell
# which way a lime is flying. Rounds 1-3 (299 features) had the first 9 only: OBS_DIM_V1, to_v1().
HAZ_FEATS = 11
HAZ_FEATS_V1 = 9
HAZ_VEL_SCALE = 64.0  # px per step (4 frames)
SOLID_FEATS = 7    # left, right, top, bottom edges relative to the player, is_wall, is_ceiling, present
TARGET_FEATS = 5   # dx, dy, w, h, present
_REST = P.MAX_SOLID * SOLID_FEATS + P.MAX_TARGET * TARGET_FEATS + len(ACTION_NVEC)
HAZ_START = PLAYER_FEATS + BOSS_FEATS + 1                       # 34
OBS_DIM = HAZ_START + P.MAX_HAZ * HAZ_FEATS + _REST              # 331
OBS_DIM_V1 = HAZ_START + P.MAX_HAZ * HAZ_FEATS_V1 + _REST        # 299


def hazard_stop(width: int) -> int:
    """End of the hazard block in env features of this width (331 now, 299 for rounds 1-3)."""
    return {OBS_DIM: HAZ_START + P.MAX_HAZ * HAZ_FEATS, OBS_DIM_V1: HAZ_START + P.MAX_HAZ * HAZ_FEATS_V1}[int(width)]


def v1_columns() -> np.ndarray:
    """Where each of the 299 round 1-3 features sits in today's 331."""
    haz = (HAZ_START + np.arange(P.MAX_HAZ)[:, None] * HAZ_FEATS + np.arange(HAZ_FEATS_V1)[None]).reshape(-1)
    return np.concatenate([np.arange(HAZ_START), haz, np.arange(hazard_stop(OBS_DIM), OBS_DIM)])


def to_v1(obs: np.ndarray) -> np.ndarray:
    """Today's features without the hazard velocities: what policies from rounds 1-3 were trained on."""
    obs = np.asarray(obs)
    return obs if obs.shape[-1] == OBS_DIM_V1 else obs[..., v1_columns()]


def action_to_mask(a: np.ndarray) -> int:
    h, v, jump, shoot, dash, sup, lock = (int(x) for x in a)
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
    if lock:
        m |= P.A_LOCK
    return m


def mask_to_action(m: int) -> np.ndarray:
    h = 1 if m & P.A_LEFT else 2 if m & P.A_RIGHT else 0
    v = 1 if m & P.A_UP else 2 if m & P.A_DOWN else 0
    return np.array([h, v, bool(m & P.A_JUMP), bool(m & P.A_SHOOT), bool(m & P.A_DASH),
                     bool(m & P.A_SUPER), bool(m & P.A_LOCK)], dtype=np.int64)


def masks_to_actions(masks: np.ndarray) -> np.ndarray:
    """mask_to_action for a whole array of button masks: (T,) -> (T, 7)."""
    m = np.asarray(masks, dtype=np.int64)
    h = np.where(m & P.A_LEFT, 1, np.where(m & P.A_RIGHT, 2, 0))
    v = np.where(m & P.A_UP, 1, np.where(m & P.A_DOWN, 2, 0))
    bits = [(m & b) > 0 for b in (P.A_JUMP, P.A_SHOOT, P.A_DASH, P.A_SUPER, P.A_LOCK)]
    return np.stack([h, v, *bits], -1).astype(np.int64)


def button_rules_for(checkpoint: Path | str) -> dict[str, bool]:
    """The button rules (--always-shoot / --no-lock) the checkpoint's run trained with, from the args.json
    next to it, so evaluation plays by the same rules. Older runs have none."""
    f = Path(checkpoint).parent / "args.json"
    a = json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}
    return {"always_shoot": bool(a.get("always_shoot", False)), "no_lock": bool(a.get("no_lock", False))}


class CupheadSaltbakerEnv(gym.Env):
    """Button rules (salt_ppo_v3 on): always_shoot holds the shoot button whatever the policy picks (Crackshot
    homes in, so there is no reason to stop), no_lock never presses lock (it roots Ms. Chalice in place;
    round 1-2 policies held it 58% of the time in stage 1). The policy still outputs those heads, so
    checkpoints stay compatible; the env, the observation's last-action part and the recorded masks use
    the button state actually sent."""
    metadata = {"render_modes": []}
    mask_to_action = staticmethod(mask_to_action)

    def __init__(
        self,
        port: int = P.DEFAULT_PORT,
        frame_skip: int = 4,
        max_seconds: float = 300.0,
        render_game: bool = True,
        mute: bool = True,
        hide_ui: bool = False,
        transport: str = "auto",
        client: CupheadClient | None = None,
        stage_probs: Sequence[float] = (1.0, 0.0, 0.0, 0.0),
        start_hp: int | Sequence[int] = 0,
        settle: float = 0.0,
        reset_speed: int = RESET_SPEED,
        hit_penalty: float = W_HIT,
        alive_bonus: float = W_ALIVE,
        alive_stages: Sequence[int] = ALIVE_STAGES,
        always_shoot: bool = False,
        no_lock: bool = False,
        parry_bonus: float = W_PARRY,
        live_starts: float = 0.0,
        stage_hit_penalty: Sequence[float] | None = None,
        hp_choices: dict | None = None,
        end_after_stage: int | None = None,
        clear_hp_bonus: Sequence[float] | None = None,
        death_penalty: float = 0.0,
        clear_hp_bonus_stage: int | None = None,
        proximity: tuple[float, float] | None = None,
        gamma: float = 0.99,
        dash_cost: float = 0.0,
        chaser_s4: bool = False,
    ):
        """live_starts: fraction of the resets at a later stage that hand over the moment that stage begins
        (plugin >= 0.3.11), so its opening is played too, e.g. the floor collapsing when stage 4 begins.
        The rest start after the transition has settled (10 s), as before.
        stage_hit_penalty: one hit penalty per boss stage (the stage the hit happens in), replacing
        hit_penalty; None = hit_penalty everywhere. hp_choices: {start stage index: [HP, ...]}: resets at that
        stage draw the player's HP from the list (repeat a value to weight it) instead of start_hp.
        end_after_stage: stage index; the episode ends (terminated, after the clear bonus) the moment a later
        stage is reached, so a one-stage specialist only ever plays its own stage. None = play on.
        clear_hp_bonus: extra reward on a stage clear by the player's HP then (list index = HP, the last
        value for more), e.g. 20 x the full-fight win rate after entering the next stage with that HP.
        clear_hp_bonus_stage: stage index whose clear (reaching index + 1) pays clear_hp_bonus; None = every clear.
        death_penalty: reward subtracted when the player dies.
        proximity: (c, G px): potential-based shaping, phi = -c * max(0, 1 - gap / G) for the gap between
        the player's box and the nearest damaging hazard, r += gamma * phi' - phi (phi = 0 after the end):
        closing in on a hazard costs at once, moving away pays it back; the best policy stays the same.
        dash_cost: reward subtracted each time a dash starts (not a roll): in stage 2, v6 dashed 37 times a
        minute and took 58% of its hits while dashing (air dash 17.7 hits/min vs 1.2 on the ground).
        chaser_s4: fight the last stage with Chaser, the save slot's secondary weapon (plugin >= 0.3.13)."""
        super().__init__()
        self.live_starts = float(live_starts)
        self.frame_skip = frame_skip
        self.max_steps = int(max_seconds * 60 / frame_skip)
        self.client = client or CupheadClient(port=port, transport=transport)
        o = self.client.configure(render=render_game, mute=mute, hide_ui=hide_ui, reset_speed=reset_speed,
                                  chaser_s4=chaser_s4)
        if len(o) < P.OBS_LEN_V03:
            raise RuntimeError(f"plugin sent {len(o)} floats, expected {P.OBS_LEN}: install plugin 0.3.1+")
        self.action_space = spaces.MultiDiscrete(ACTION_NVEC)
        self.observation_space = spaces.Box(-np.inf, np.inf, shape=(OBS_DIM,), dtype=np.float32)
        from .hazard_repr import HazardTracker
        self._tracker = HazardTracker()  # hazard velocities
        self.set_curriculum(stage_probs, start_hp)
        self.settle = settle
        self.hit_penalty = float(hit_penalty)
        self.stage_hit_penalty = [float(x) for x in stage_hit_penalty] if stage_hit_penalty else None
        self.hp_choices = {int(k): [int(h) for h in v] for k, v in (hp_choices or {}).items()}
        self.end_after_stage = None if end_after_stage is None else int(end_after_stage)
        self.clear_hp_bonus = [float(x) for x in clear_hp_bonus] if clear_hp_bonus else None
        self.clear_hp_bonus_stage = None if clear_hp_bonus_stage is None else int(clear_hp_bonus_stage)
        self.death_penalty = float(death_penalty)
        self.proximity = (float(proximity[0]), float(proximity[1])) if proximity else None
        self.gamma = float(gamma)
        self.dash_cost = float(dash_cost)
        self._phi = 0.0
        self.alive_bonus = float(alive_bonus)
        self.alive_stages = tuple(int(k) for k in alive_stages)
        self.set_button_rules(always_shoot, no_lock)
        self.parry_bonus = float(parry_bonus)
        self._ep_parries = 0
        self.episode_result: dict | None = None  # set when an episode ends (read by the trainer's curriculum)
        self._asked_stage = 0
        self._start_hp = 0
        self._raw: np.ndarray | None = None
        self._prev_raw: np.ndarray | None = None
        self._last_action = np.zeros(len(ACTION_NVEC), dtype=np.int64)
        self._steps = 0
        self._start_stage = 0
        self._max_stage = 0

    # ----------------------------------------------------------------- curriculum
    def set_curriculum(self, stage_probs: Sequence[float] | None = None,
                       start_hp: int | Sequence[int] | None = None) -> None:
        """Changes what the next resets ask for (the trainer calls this as training goes on).
        start_hp: one HP for every start stage, or one per start stage (0 = the game's own)."""
        if stage_probs is not None:
            p = np.asarray(stage_probs, dtype=np.float64)
            if p.shape != (N_STAGES,) or p.min() < 0 or p.sum() <= 0:
                raise ValueError(f"stage_probs needs {N_STAGES} non-negative weights, got {stage_probs}")
            self.stage_probs = p / p.sum()
        if start_hp is not None:
            hp = [int(start_hp)] * N_STAGES if np.isscalar(start_hp) else [int(h) for h in start_hp]
            if len(hp) != N_STAGES:
                raise ValueError(f"start_hp needs 1 or {N_STAGES} values, got {start_hp}")
            self.start_hp = hp

    def set_button_rules(self, always_shoot: bool | None = None, no_lock: bool | None = None) -> None:
        if always_shoot is not None:
            self.always_shoot = bool(always_shoot)
        if no_lock is not None:
            self.no_lock = bool(no_lock)

    def effective_action(self, a) -> np.ndarray:
        a = np.array(a, dtype=np.int64)
        if self.always_shoot:
            a[A_SHOOT_HEAD] = 1
        if self.no_lock:
            a[A_LOCK_HEAD] = 0
        return a

    def action_to_mask(self, a) -> int:  # used by dataset.EpisodeRecorder: records what was really pressed
        return action_to_mask(self.effective_action(a))

    # ----------------------------------------------------------------- gym API
    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        options = options or {}
        stage = int(options.get("stage", self.np_random.choice(N_STAGES, p=self.stage_probs)))
        hp = int(options.get("hp", self.np_random.choice(self.hp_choices[stage]) if stage in self.hp_choices
                             else self.start_hp[stage]))
        live = bool(options.get("live", stage > 0 and self.np_random.random() < self.live_starts))
        raw = self.client.reset(stage=stage, hp=hp, settle=self.settle, live=live)
        self._live_start = live
        self._asked_stage = stage
        self._start_hp = hp
        self._raw = raw
        self._prev_raw = raw
        self._tracker.reset()
        self._tracker.update(raw)
        self._last_action[:] = 0
        self._steps = 0
        self._ep_parries = 0
        self._start_stage = max(int(raw[P.I_STAGE_ORD]), 0)
        self._max_stage = self._start_stage
        self._phi = self._potential(raw)
        info = self._info(raw)
        info["asked_stage"] = stage
        info["live_start"] = live
        return self._features(), info

    def step(self, action):
        action = self.effective_action(action)
        raw = self.client.step(action_to_mask(action), self.frame_skip)
        return self._transition(raw, action)

    def step_human(self):
        raw, mask = self.client.human_step(self.frame_skip)
        out = self._transition(raw, mask_to_action(mask))
        out[4]["action"] = self._last_action.copy()
        out[4]["mask"] = mask
        return out

    def _transition(self, raw: np.ndarray, action: np.ndarray):
        prev = self._raw
        self._prev_raw, self._raw = prev, raw
        self._tracker.update(raw)
        self._last_action = action
        self._steps += 1

        total = max(float(raw[P.I_BOSS_HP_MAX]), 1.0)
        hp0, hp1 = float(prev[P.I_BOSS_HP]), float(raw[P.I_BOSS_HP])
        # stage 2: damage on the turrets counts as boss damage when it is dealt (plugin >= 0.3.7)
        reward = W_STAGE_DAMAGE * self._stage_progress(effective_boss_hp(prev), effective_boss_hp(raw), total)
        hit = max(0.0, float(prev[P.I_P_HP] - raw[P.I_P_HP]))
        if self.stage_hit_penalty is not None and hit > 0:
            k = min(max(int(prev[P.I_STAGE_ORD]), 0), len(self.stage_hit_penalty) - 1)
            reward -= self.stage_hit_penalty[k] * hit
        else:
            reward -= self.hit_penalty * hit
        stage = int(raw[P.I_STAGE_ORD])
        if self.alive_bonus and stage in self.alive_stages and raw[P.I_DEAD] <= 0:
            reward += self.alive_bonus
        parries = max(0, int(raw[P.I_N_PARRIES] - prev[P.I_N_PARRIES]))  # 0 with plugins before 0.3.3
        self._ep_parries += parries
        reward += self.parry_bonus * parries
        cleared = 0
        if stage > self._max_stage:
            cleared = stage - self._max_stage
            self._max_stage = stage
            reward += W_CLEAR * cleared
        if cleared and self.clear_hp_bonus and (self.clear_hp_bonus_stage is None or stage == self.clear_hp_bonus_stage + 1):
            h = int(max(raw[P.I_P_HP], 0))
            reward += self.clear_hp_bonus[min(h, len(self.clear_hp_bonus) - 1)]
        won = self._won(raw)
        if won:
            reward += W_CLEAR + W_WIN  # the last stage has no next stage to reach
        if self.death_penalty and raw[P.I_DEAD] > 0 and prev[P.I_DEAD] <= 0:
            reward -= self.death_penalty
        if self.dash_cost and raw[P.I_P_DASHING] > 0 and prev[P.I_P_DASHING] <= 0 and raw[P.I_P_ROLLING] <= 0:
            reward -= self.dash_cost

        terminated = bool(won or raw[P.I_DEAD] > 0 or raw[P.I_ENDING] > 0
                          or (self.end_after_stage is not None and stage > self.end_after_stage))
        truncated = (not terminated) and self._steps >= self.max_steps
        if self.proximity is not None:
            phi1 = 0.0 if (terminated or truncated) else self._potential(raw)
            reward += self.gamma * phi1 - self._phi
            self._phi = phi1
        info = self._info(raw)
        info["damage_frac"] = max(0.0, hp0 - hp1) / total
        info["hits_taken"] = hit
        info["stages_cleared"] = cleared + (1 if won else 0)
        info["parries"] = parries
        if terminated or truncated:
            k = self._start_stage
            span = STAGE_START[k] - STAGE_START[k + 1]
            self.episode_result = {
                "stage": k, "asked_stage": self._asked_stage, "hp": self._start_hp,
                "cleared": bool(won or self._max_stage > k), "won": bool(won), "parries": self._ep_parries,
                "progress": float(np.clip((STAGE_START[k] - max(hp1, 0.0) / total) / span, 0.0, None)),
            }
        return self._features(), float(reward), terminated, truncated, info

    def _potential(self, raw) -> float:
        """proximity shaping: -c * max(0, 1 - gap / G), gap = player box to the nearest damaging hazard box."""
        if self.proximity is None or len(raw) < P.OBS_LEN_V036:
            return 0.0
        n = min(int(raw[P.I_N_HAZ]), P.MAX_HAZ)
        if n == 0:
            return 0.0
        h = raw[P.HEADER:P.HEADER + n * P.HAZ_DIM].reshape(n, P.HAZ_DIM)
        h = h[np.round(h[:, 4]) != P.HAZ_OWN_PARRY]
        pb = raw[P.PBOX0:P.PBOX0 + 4]
        if len(h) == 0 or pb[2] <= 0:
            return 0.0
        dx = np.maximum(0.0, np.abs(pb[0] - h[:, 0]) - (pb[2] + h[:, 2]) / 2)
        dy = np.maximum(0.0, np.abs(pb[1] - h[:, 1]) - (pb[3] + h[:, 3]) / 2)
        c, G = self.proximity
        return -c * max(0.0, 1.0 - float(np.hypot(dx, dy).min()) / G)

    def close(self):
        self.client.close()

    # ----------------------------------------------------------------- helpers
    @staticmethod
    def _stage_progress(hp0: float, hp1: float, total: float) -> float:
        """Damage from hp0 to hp1, where each stage's HP span counts as 1."""
        if hp1 >= hp0:
            return 0.0
        a, b = hp0 / total, max(hp1, 0.0) / total
        prog = 0.0
        for k in range(N_STAGES):
            hi, lo = STAGE_START[k], STAGE_START[k + 1]
            seg = max(0.0, min(a, hi) - max(b, lo))
            prog += seg / (hi - lo)
        return prog

    @staticmethod
    def _won(raw: np.ndarray) -> bool:
        return bool(raw[P.I_ENDING] > 0 and (raw[P.I_WON] > 0 or raw[P.I_BOSS_HP] <= 0))

    def _info(self, raw: np.ndarray) -> dict[str, Any]:
        total = max(float(raw[P.I_BOSS_HP_MAX]), 1.0)
        return {
            "boss_hp_frac": float(raw[P.I_BOSS_HP]) / total,
            "player_hp": float(raw[P.I_P_HP]),
            "phase": int(raw[P.I_STAGE_ORD]),
            "start_stage": self._start_stage,
            "start_hp": self._start_hp,
            "won": self._won(raw),
            "frame": int(raw[P.I_FRAME]),
        }

    def _features(self) -> np.ndarray:
        o, q = self._raw, self._prev_raw
        px, py = float(o[P.I_P_X]), float(o[P.I_P_Y])
        bx, by = float(o[P.I_BOSS_X]), float(o[P.I_BOSS_Y])
        total = max(float(o[P.I_BOSS_HP_MAX]), 1.0)

        player = [
            px / SX, py / SY,
            (px - q[P.I_P_X]) / VEL_SCALE, (py - q[P.I_P_Y]) / VEL_SCALE,
            min(float(o[P.I_P_HP]), HP_FEAT_CAP) / 4.0, o[P.I_P_SUPER] / 50.0,
            o[P.I_P_GROUNDED], o[P.I_P_DASHING], o[P.I_P_PARRYING], o[P.I_P_DUCKING], o[P.I_P_VULNERABLE],
            o[P.I_P_DJUMPED], o[P.I_P_ROLLING], o[P.I_P_INPUT], o[P.I_P_CHALICE],
            o[P.I_P_HP] / max(float(o[P.I_P_HP_MAX]), 1.0),
        ]

        stage = int(o[P.I_STAGE_ORD])
        stage_oh = [1.0 if stage == k else 0.0 for k in range(N_STAGES)]
        attack = int(o[P.I_BOSS_STATE]) if stage == 0 else -1
        attack_oh = [1.0 if attack == k else 0.0 for k in range(5)]
        hp = max(float(o[P.I_BOSS_HP]), 0.0) / total
        k = min(max(stage, 0), N_STAGES - 1)
        stage_left = np.clip((hp - STAGE_START[k + 1]) / (STAGE_START[k] - STAGE_START[k + 1]), 0.0, 1.0)
        boss = [
            (bx - px) / SX, (by - py) / SY, bx / SX, by / SY,
            (bx - q[P.I_BOSS_X]) / VEL_SCALE, (by - q[P.I_BOSS_Y]) / VEL_SCALE,
            *stage_oh, *attack_oh, hp, stage_left,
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
            haz[:n, 9:11] = np.clip(self._tracker.raw_vel[:n] / HAZ_VEL_SCALE, -CLIP, CLIP)

        sol = np.zeros((P.MAX_SOLID, SOLID_FEATS), dtype=np.float32)
        n = min(int(o[P.I_N_SOLID]), P.MAX_SOLID)
        if n:
            s = o[P.SOLID0:P.SOLID0 + n * P.SOLID_DIM].reshape(n, P.SOLID_DIM)
            sol[:n, 0] = np.clip((s[:, 0] - s[:, 2] / 2 - px) / SX, -CLIP, CLIP)  # left edge
            sol[:n, 1] = np.clip((s[:, 0] + s[:, 2] / 2 - px) / SX, -CLIP, CLIP)  # right edge
            sol[:n, 2] = np.clip((s[:, 1] + s[:, 3] / 2 - py) / SY, -CLIP, CLIP)  # top edge
            sol[:n, 3] = np.clip((s[:, 1] - s[:, 3] / 2 - py) / SY, -CLIP, CLIP)  # bottom edge
            sol[:n, 4] = s[:, 4] == P.SOLID_WALL
            sol[:n, 5] = s[:, 4] == P.SOLID_CEILING
            sol[:n, 6] = 1.0

        tgt = np.zeros((P.MAX_TARGET, TARGET_FEATS), dtype=np.float32)
        n = min(int(o[P.I_N_TARGET]), P.MAX_TARGET)
        if n:
            t = o[P.TARGET0:P.TARGET0 + n * P.TARGET_DIM].reshape(n, P.TARGET_DIM)
            tgt[:n, 0] = (t[:, 0] - px) / SX
            tgt[:n, 1] = (t[:, 1] - py) / SY
            tgt[:n, 2] = t[:, 2] / SX
            tgt[:n, 3] = t[:, 3] / SY
            tgt[:n, 4] = 1.0

        last = (self._last_action / np.maximum(ACTION_NVEC - 1, 1)).astype(np.float32)
        return np.concatenate([
            np.asarray(player, dtype=np.float32),
            np.asarray(boss, dtype=np.float32),
            np.asarray([o[P.I_GLOBAL_SPEED]], dtype=np.float32),
            haz.ravel(), sol.ravel(), tgt.ravel(), last,
        ])
