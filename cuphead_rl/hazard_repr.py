"""Other ways to show the world model where the hazards are (Saltbaker).

The env's hazard block (16 slots, nearest to the player first) suits a policy but is hard to predict:
whenever two hazards swap places in the distance order, or the player moves past one, the slots jump
although nothing in the fight moved. The encodings here are computed from the plugin's raw observation,
which every recorded episode keeps, so any recording converts. They replace only the hazard block; the
player, boss, solids, targets and last action stay as the env computes them, and PPO keeps the env's
own features.

- "track": the same 16 slots, but a hazard keeps its slot while it exists (matched from step to step by
  predicted position, class and size), in world coordinates, with its velocity per step.
- "grid": the share of each 64x64 cell of the arena covered by enemy bodies, enemy projectiles and
  parryable things: 3 maps of 30 x 19 cells.
- "ego": the grid, plus a finer map centred on the player (32 px cells, 960 x 704 px around the feet:
  harmful things, parryable things), plus timing: how long the current stage-1 attack has been going and
  how long the current stage has. Hits depend on where hazards are relative to the player, and the world
  grid keeps what the player-centred map cannot see (6 steps before a hit, 12% of the hazards that hit are
  outside it; 12 steps before, 38%). Within an attack the first throw comes 11-95 steps after it starts
  (p10-p90), which the attack one-hot alone cannot tell.
"""
from __future__ import annotations

import numpy as np

from . import protocol as P
from . import salt_env as S

MODES = ("env", "env2", "track", "grid", "ego")  # env = rounds 1-3 env block, env2 = with velocities (round 4 on)

# where the hazard block sits in the env's features (salt_env._features); it ends at 178 in rounds 1-3
# (299 features) and at 210 since hazard velocities were added (331): salt_env.hazard_stop(width)
HAZ_START = S.HAZ_START                                   # 34
HAZ_STOP = S.hazard_stop(S.OBS_DIM_V1)                    # 178 (rounds 1-3)
NON_HAZARD = S.OBS_DIM - (S.hazard_stop(S.OBS_DIM) - HAZ_START)  # 155 features outside the hazard block

# ---------------------------------------------------------------- track
TRACK_FEATS = 10     # x, y, w, h, vx, vy, is_enemy, is_projectile, parryable, present
V_SCALE = 64.0       # velocity unit: 64 px per step (4 frames)
MAX_JUMP = 160.0     # a hazard further than this from where it was expected is a different one
CLASS_ENEMY, CLASS_PROJ, CLASS_OWN = 1, 2, 4  # raw type 3 (pink "Parry" tag) counts as a projectile


def _raw_hazards(raw: np.ndarray) -> np.ndarray:
    """(n, 6) rows x, y, w, h, type, parryable of the hazards the plugin sent."""
    n = min(int(raw[P.I_N_HAZ]), P.MAX_HAZ)
    return raw[P.HEADER:P.HEADER + n * P.HAZ_DIM].reshape(n, P.HAZ_DIM)


def _raw_ids(raw: np.ndarray, n: int) -> np.ndarray | None:
    """Plugin 0.3.6+: an id per hazard (the same collider keeps it); None for older observations."""
    if len(raw) < P.OBS_LEN_V036 or n == 0:
        return None
    ids = raw[P.HAZ_ID0:P.HAZ_ID0 + n]
    return ids if np.all(ids > 0) else None


def _classes(types: np.ndarray) -> np.ndarray:
    t = np.rint(types).astype(int)
    return np.where(t == 1, CLASS_ENEMY, np.where(t == 4, CLASS_OWN, CLASS_PROJ))


class HazardTracker:
    """Keeps each hazard in one slot for as long as it exists. Feed it every raw observation of an
    episode in order (reset() at the start); offline conversion and live play use this same code.
    With plugin 0.3.6+ hazards are matched by their ids; older recordings by predicted position."""

    def __init__(self):
        self.reset()

    def reset(self) -> None:
        self.state = np.zeros((P.MAX_HAZ, 8), np.float64)  # x, y, w, h, class, parry, vx, vy
        self.used = np.zeros(P.MAX_HAZ, bool)
        self.ids = np.zeros(P.MAX_HAZ)  # plugin id of each slot's hazard (0 = unknown)
        self.age = np.zeros(P.MAX_HAZ, np.int64)  # steps each slot's hazard has been tracked
        self.acc = np.zeros((P.MAX_HAZ, 2))       # change of its velocity over the last step
        self.raw_vel = np.zeros((0, 2))  # velocity of each hazard of the last update, in the plugin's order

    def update(self, raw: np.ndarray) -> np.ndarray:
        cur = _raw_hazards(raw).astype(np.float64)
        cls = _classes(cur[:, 4]) if len(cur) else np.zeros(0, int)
        ids = _raw_ids(raw, len(cur))
        prev = np.flatnonzero(self.used)
        new_state = np.zeros_like(self.state)
        new_used = np.zeros_like(self.used)
        new_ids = np.zeros_like(self.ids)
        new_age = np.zeros_like(self.age)
        new_acc = np.zeros_like(self.acc)
        taken = np.zeros(len(cur), bool)
        raw_vel = np.zeros((len(cur), 2))
        if ids is not None:  # the same collider = the same hazard (unless it was recycled far away)
            slot_of = {self.ids[s]: s for s in prev}
            for j, hid in enumerate(ids):
                slot = slot_of.get(float(hid))
                if slot is None or new_used[slot]:
                    continue
                c = cur[j]
                vx, vy = c[0] - self.state[slot, 0], c[1] - self.state[slot, 1]
                if np.hypot(vx, vy) > 2 * MAX_JUMP:
                    continue
                new_state[slot] = (c[0], c[1], c[2], c[3], cls[j], c[5], vx, vy)
                new_used[slot] = True
                new_ids[slot] = hid
                self._continued(slot, new_state, new_age, new_acc)
                taken[j] = True
                raw_vel[j] = (vx, vy)
        elif len(prev) and len(cur):
            ps = self.state[prev]
            px, py = ps[:, 0] + ps[:, 6], ps[:, 1] + ps[:, 7]  # where each tracked hazard should be now
            d = np.hypot(px[:, None] - cur[None, :, 0], py[:, None] - cur[None, :, 1])
            size = np.abs(ps[:, 2:3] - cur[None, :, 2]) + np.abs(ps[:, 3:4] - cur[None, :, 3])
            cost = d + 0.25 * size
            ok = (d <= MAX_JUMP) & (ps[:, 4:5].astype(int) == cls[None, :])
            ii, jj = np.nonzero(ok)
            order = np.lexsort((jj, ii, cost[ii, jj]))  # cheapest pairs first, ties by index
            for k in order:
                i, j = ii[k], jj[k]
                slot = prev[i]
                if new_used[slot] or taken[j]:
                    continue
                c = cur[j]
                new_state[slot] = (c[0], c[1], c[2], c[3], cls[j], c[5],
                                   c[0] - self.state[slot, 0], c[1] - self.state[slot, 1])
                new_used[slot] = True
                self._continued(slot, new_state, new_age, new_acc)
                taken[j] = True
                raw_vel[j] = new_state[slot, 6:8]
        # hazards seen for the first time: free slots in order of position (not of distance to the player)
        fresh = np.flatnonzero(~taken)
        if len(fresh):
            fresh = fresh[np.lexsort((cur[fresh, 1], cur[fresh, 0]))]
            free = [s for s in range(P.MAX_HAZ) if not new_used[s]]
            for j, slot in zip(fresh, free):
                c = cur[j]
                new_state[slot] = (c[0], c[1], c[2], c[3], cls[j], c[5], 0.0, 0.0)
                new_used[slot] = True
                if ids is not None:
                    new_ids[slot] = ids[j]
        self.state, self.used, self.ids, self.raw_vel = new_state, new_used, new_ids, raw_vel
        self.age, self.acc = new_age, new_acc
        return self.features()

    def _continued(self, slot, new_state, new_age, new_acc) -> None:
        new_age[slot] = self.age[slot] + 1
        if self.age[slot] >= 1:  # it had a velocity already
            new_acc[slot] = new_state[slot, 6:8] - self.state[slot, 6:8]

    def features(self) -> np.ndarray:
        s, u = self.state, self.used
        f = np.zeros((P.MAX_HAZ, TRACK_FEATS), np.float32)
        f[:, 0] = s[:, 0] / S.SX
        f[:, 1] = s[:, 1] / S.SY
        f[:, 2] = s[:, 2] / S.SX
        f[:, 3] = s[:, 3] / S.SY
        f[:, 4] = np.clip(s[:, 6] / V_SCALE, -S.CLIP, S.CLIP)
        f[:, 5] = np.clip(s[:, 7] / V_SCALE, -S.CLIP, S.CLIP)
        f[:, 6] = s[:, 4] == CLASS_ENEMY
        f[:, 7] = s[:, 4] == CLASS_PROJ
        f[:, 8] = s[:, 5] > 0
        f[:, 9] = 1.0
        f[~u] = 0.0
        return f.reshape(-1)


# ---------------------------------------------------------------- grid
CELL = 64.0
GRID_X0, NX = -960.0, 30   # x from -960 to 960
GRID_Y0, NY = -608.0, 19   # y from -608 to 608
GRID_CH = 3                # enemy bodies, enemy projectiles, parryable
_EX = GRID_X0 + CELL * np.arange(NX + 1)
_EY = GRID_Y0 + CELL * np.arange(NY + 1)


def grid_features(raws: np.ndarray) -> np.ndarray:
    """(T, 220) raw observations -> (T, 3 * 30 * 19) coverage maps in [0, 1]."""
    raws = np.atleast_2d(raws)
    T = len(raws)
    h = raws[:, P.HEADER:P.HEADER + P.MAX_HAZ * P.HAZ_DIM].reshape(T, P.MAX_HAZ, P.HAZ_DIM).astype(np.float64)
    n = np.minimum(raws[:, P.I_N_HAZ].astype(int), P.MAX_HAZ)
    present = np.arange(P.MAX_HAZ)[None] < n[:, None]
    x0, x1 = h[..., 0] - h[..., 2] / 2, h[..., 0] + h[..., 2] / 2
    y0, y1 = h[..., 1] - h[..., 3] / 2, h[..., 1] + h[..., 3] / 2
    ox = np.clip(np.minimum(x1[..., None], _EX[1:]) - np.maximum(x0[..., None], _EX[:-1]), 0, None) / CELL
    oy = np.clip(np.minimum(y1[..., None], _EY[1:]) - np.maximum(y0[..., None], _EY[:-1]), 0, None) / CELL
    cls = _classes(h[..., 4])
    masks = [present & (cls == CLASS_ENEMY), present & (cls == CLASS_PROJ), present & (h[..., 5] > 0)]
    out = np.empty((T, GRID_CH, NX, NY), np.float32)
    for c, m in enumerate(masks):
        out[:, c] = np.minimum(np.einsum("tk,tkx,tky->txy", m.astype(np.float64), ox, oy), 1.0)
    return out.reshape(T, -1)


# ---------------------------------------------------------------- ego (player-centred map + timing)
EGO_CELL = 32.0
EGO_X0, EGO_NX = -480.0, 30   # x relative to the player's feet: -480..480
EGO_Y0, EGO_NY = -256.0, 22   # y relative to the feet: -256..448 (what hits is mostly at or above the feet)
EGO_CH = 2                    # harmful (enemy bodies and projectiles, pink ones too), parryable (incl. own EX)
TIMING = 2                    # attack age (stage 1), stage age
ATTACK_AGE_SCALE = 120.0      # a stage-1 attack lasts ~120 steps
STAGE_AGE_SCALE = 450.0       # 30 s
_EGX = EGO_X0 + EGO_CELL * np.arange(EGO_NX + 1)
_EGY = EGO_Y0 + EGO_CELL * np.arange(EGO_NY + 1)


def ego_features(raws: np.ndarray) -> np.ndarray:
    """(T, 220+) raw observations -> (T, 2 * 30 * 22) coverage maps around the player, in [0, 1]."""
    raws = np.atleast_2d(raws)
    T = len(raws)
    h = raws[:, P.HEADER:P.HEADER + P.MAX_HAZ * P.HAZ_DIM].reshape(T, P.MAX_HAZ, P.HAZ_DIM).astype(np.float64)
    n = np.minimum(raws[:, P.I_N_HAZ].astype(int), P.MAX_HAZ)
    present = np.arange(P.MAX_HAZ)[None] < n[:, None]
    px = raws[:, P.I_P_X].astype(np.float64)[:, None, None]
    py = raws[:, P.I_P_Y].astype(np.float64)[:, None, None]
    x0, x1 = h[..., 0] - h[..., 2] / 2, h[..., 0] + h[..., 2] / 2
    y0, y1 = h[..., 1] - h[..., 3] / 2, h[..., 1] + h[..., 3] / 2
    ox = np.clip(np.minimum(x1[..., None], px + _EGX[1:]) - np.maximum(x0[..., None], px + _EGX[:-1]), 0, None) / EGO_CELL
    oy = np.clip(np.minimum(y1[..., None], py + _EGY[1:]) - np.maximum(y0[..., None], py + _EGY[:-1]), 0, None) / EGO_CELL
    cls = _classes(h[..., 4])
    masks = [present & (cls != CLASS_OWN), present & (h[..., 5] > 0)]
    out = np.empty((T, EGO_CH, EGO_NX, EGO_NY), np.float32)
    for c, m in enumerate(masks):
        out[:, c] = np.minimum(np.einsum("tk,tkx,tky->txy", m.astype(np.float64), ox, oy), 1.0)
    return out.reshape(T, -1)


def timing_features(raws: np.ndarray) -> np.ndarray:
    """(T, 220+) raw observations of one episode, in order -> (T, 2): steps since the stage-1 attack
    (currentAttack) changed (0 outside stage 1), steps since the stage changed (or the episode began)."""
    raws = np.atleast_2d(raws)
    T = len(raws)
    stage = np.rint(raws[:, P.I_STAGE_ORD]).astype(np.int64)
    att = np.rint(raws[:, P.I_BOSS_STATE]).astype(np.int64)
    t = np.arange(T)
    s_change = np.r_[True, stage[1:] != stage[:-1]]
    a_change = s_change | np.r_[True, att[1:] != att[:-1]]
    s_age = t - np.maximum.accumulate(np.where(s_change, t, 0))
    a_age = t - np.maximum.accumulate(np.where(a_change, t, 0))
    out = np.zeros((T, TIMING), np.float32)
    out[:, 0] = np.where(stage == 0, np.minimum(a_age / ATTACK_AGE_SCALE, 2.0), 0.0)
    out[:, 1] = np.minimum(s_age / STAGE_AGE_SCALE, 2.0)
    return out


class TimingTracker:
    """timing_features one step at a time (live play); reset() at each episode start."""

    def __init__(self):
        self.reset()

    def reset(self) -> None:
        self.prev: tuple[int, int] | None = None
        self.s_age = self.a_age = 0

    def update(self, raw: np.ndarray) -> np.ndarray:
        stage, att = int(np.rint(raw[P.I_STAGE_ORD])), int(np.rint(raw[P.I_BOSS_STATE]))
        if self.prev is None or stage != self.prev[0]:
            self.s_age = self.a_age = 0
        elif att != self.prev[1]:
            self.s_age, self.a_age = self.s_age + 1, 0
        else:
            self.s_age, self.a_age = self.s_age + 1, self.a_age + 1
        self.prev = (stage, att)
        return np.array([min(self.a_age / ATTACK_AGE_SCALE, 2.0) if stage == 0 else 0.0,
                         min(self.s_age / STAGE_AGE_SCALE, 2.0)], np.float32)


def ego_block(raws: np.ndarray, timing: np.ndarray) -> np.ndarray:
    return np.concatenate([grid_features(raws), ego_features(raws), timing], -1)


EGO_GRID = GRID_CH * NX * NY        # 1710: the world grid comes first in the ego hazard block
EGO_MAP = EGO_CH * EGO_NX * EGO_NY   # 1320: then the player-centred map, then TIMING


# ---------------------------------------------------------------- whole observations
def hazard_dim(mode: str) -> int:
    """"env" = the round 1-3 env block (16 x 9); today's env block is 16 x 11 (salt_env.HAZ_FEATS)."""
    return {"env": P.MAX_HAZ * S.HAZ_FEATS_V1, "env2": P.MAX_HAZ * S.HAZ_FEATS, "track": P.MAX_HAZ * TRACK_FEATS,
            "grid": GRID_CH * NX * NY, "ego": GRID_CH * NX * NY + EGO_CH * EGO_NX * EGO_NY + TIMING}[mode]


def obs_dim(mode: str) -> int:
    return NON_HAZARD + hazard_dim(mode)


def is_salt_env_width(width: int) -> bool:
    return int(width) in (S.OBS_DIM, S.OBS_DIM_V1)


def env2_hazards(obs: np.ndarray, raws: np.ndarray) -> np.ndarray:
    """Round 1-3 env features (T, 299) -> today's (T, 331): the env's own tracker run over the raw
    observations gives the same velocities the env would have computed."""
    T = len(obs)
    tr = HazardTracker()
    vel = np.zeros((T, P.MAX_HAZ, 2), np.float32)
    for t, r in enumerate(raws):
        tr.update(r)
        vel[t, :len(tr.raw_vel)] = np.clip(tr.raw_vel / S.HAZ_VEL_SCALE, -S.CLIP, S.CLIP)
    old = obs[:, HAZ_START:HAZ_STOP].reshape(T, P.MAX_HAZ, S.HAZ_FEATS_V1)
    return _join(obs, np.concatenate([old, vel], -1).reshape(T, -1))


def _join(obs: np.ndarray, haz: np.ndarray) -> np.ndarray:
    """Env features (299 or 331 wide) with their hazard block replaced by `haz`."""
    stop = S.hazard_stop(obs.shape[-1])
    return np.concatenate([obs[..., :HAZ_START], haz.astype(np.float32), obs[..., stop:]], -1)


def convert_episode(obs: np.ndarray, raws: np.ndarray, mode: str) -> np.ndarray:
    """Env features (T, 299) + raw observations (T, 220) of one episode -> features with `mode` hazards."""
    if mode == "env":
        return S.to_v1(obs)
    if mode == "env2" and obs.shape[1] == S.OBS_DIM:
        return obs
    if raws is None or not is_salt_env_width(obs.shape[1]) or len(raws) != len(obs):
        raise ValueError(f"need Saltbaker env features and one raw observation per step, got {obs.shape}, {raws.shape}")
    if mode == "env2":
        return env2_hazards(obs, raws)
    if mode == "grid":
        return _join(obs, grid_features(raws))
    if mode == "ego":
        return _join(obs, ego_block(raws, timing_features(raws)))
    if mode == "track":
        tr = HazardTracker()
        return _join(obs, np.stack([tr.update(r) for r in raws]))
    raise ValueError(f"unknown hazard mode {mode!r} (one of {MODES})")


class LiveConverter:
    """The same conversion one step at a time, for a policy playing the real game."""

    def __init__(self, mode: str):
        if mode not in MODES:
            raise ValueError(f"unknown hazard mode {mode!r}")
        self.mode = mode
        self.tracker = HazardTracker() if mode == "track" else None
        self.timing = TimingTracker() if mode == "ego" else None

    def reset(self) -> None:
        if self.tracker is not None:
            self.tracker.reset()
        if self.timing is not None:
            self.timing.reset()

    def __call__(self, obs: np.ndarray, raw: np.ndarray | None) -> np.ndarray:
        if self.mode == "env":
            return S.to_v1(obs)
        if self.mode == "env2":
            if obs.shape[-1] != S.OBS_DIM:
                raise ValueError("a model on hazard velocities needs today's env (331 features)")
            return obs
        if raw is None:
            raise ValueError(f"hazard mode {self.mode!r} needs the env's raw observation (env.unwrapped._raw)")
        if self.mode == "grid":
            haz = grid_features(raw[None])[0]
        elif self.mode == "ego":
            haz = ego_block(raw[None], self.timing.update(raw)[None])[0]
        else:
            haz = self.tracker.update(raw)
        return _join(np.asarray(obs, np.float32), haz)
