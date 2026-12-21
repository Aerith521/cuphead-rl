"""Safety from the danger heatmap: a shield, and danger features for the policy's input.

Shield: for each way of holding the buttons for the next 0.4 s, the motion model says where Ms. Chalice
will be at each step and the heatmap Transformer says how likely that place is touched then; the risk of
the plan is the chance of being touched at any of those steps. If the policy's own action (held) is risky
and a held alternative is clearly safer, the alternative is pressed. Same interface as danger.Shield, so
ShieldWrapper and scripts/eval_shield.py take either.

Features (N_FEAT = 92), so the policy sees what the shield sees:
  - the risk of each of the 36 held plans (danger.candidate_plans order: left/none/right x up/none/down
    x jump x dash), i.e. which ways of moving are safe right now;
  - a 7 x 4 grid of points around the player (dx -240..240, dy -100..200), the chance a box of the
    player's size there is touched 2 steps (0.13 s) and 6 steps (0.4 s) from now.

Not judged: while the player cannot be hurt (after a hit, while rolling) nothing is replaced, and a
parryable hazard counts as danger like any other.
"""
from __future__ import annotations

import gymnasium as gym
import numpy as np
import torch

from . import protocol as P
from .danger import candidate_plans
from .danger_map import BOXES, FB as FB_, FH as FH_, FP as FP_, N_HAZ, X_RANGE, DangerMap, LiveTokens
from .motion import STEPS, MotionModel, state_features

GRID_DX = (-240.0, -160.0, -80.0, 0.0, 80.0, 160.0, 240.0)
GRID_DY = (-100.0, 0.0, 100.0, 200.0)
GRID_H = (2, 6)
N_PLANS = 36
N_GRID = len(GRID_DX) * len(GRID_DY) * len(GRID_H)
N_FEAT = N_PLANS + N_GRID
SHIELD_HEADS = (0, 1, 2, 4)   # the buttons the shield chooses: left/right, up/down, jump, dash
EX_COST = 9.5                 # super meter needed for an EX to fire (one card = 10)
# The pit (LevelPit): knocks the player up and hurts them when their transform y (feet) reaches its line.
# It is no hazard box, so the heatmap never sees it; 38% of Saltbaker's stage-4 hits were pit falls. A plan's
# risk also counts its predicted path coming close to the line. Measured with plugin 0.3.9: Saltbaker's line
# is -501.5 (constant), feet = box centre - 57 when standing/falling, a fall covers 50-100 px a step, and the
# motion model never predicts below the line (its data is knocked back up there), so the rule fires
# PIT_MARGIN above it: on 5083 recorded stage-4 steps, lowest predicted feet < line + 80 caught 58% of the
# steps followed by a pit fall within 6 steps, flagging 7.8% of the others (AUC 0.89; < line + 0: 3%).
# Saltbaker's floors in stages 1-3 sit only ~127 px above the line, so there the rule is off.
PIT_STAGE, PIT_LINE, FEET_FROM_CENTRE, PIT_MARGIN, PIT_SOFT = 3, -501.5, -57.0, 80.0, 30.0
SALTBAKER_SCENE = 78
PIT_Y = PIT_LINE - FEET_FROM_CENTRE + PIT_MARGIN  # box-centre height where the rule is half on (-364.5)

# Pit and platform inputs for the policy (train_ppo --pit-features, round 6 from 2026-12-13 23:50). Stage 4
# has no floor: its 3-5 platforms all sink ~22 px a step into the pit line and new ones appear above, so the
# policy has to keep climbing. Its other inputs give each platform's place relative to the player, one frame
# at a time: neither the line nor how fast the platforms sink. These do:
#   0 pit known (plugin 0.3.9+ line, or Saltbaker before that)
#   1 feet above the pit line / 360, clipped to [-1, 3]
#   2, 3 platforms' median motion since the last step (x, y), px / PLAT_VEL_SCALE: walls and ceilings left out,
#     each platform matched to the one of the same kind and width nearest it in the last step
#   4 seconds until the sinking carries the feet to the line (3 = not sinking / far), as the MLP cannot divide
N_PIT_FEAT = 5
PLAT_VEL_SCALE = 25.0
SINK_MAX_S = 3.0


def pit_line_feet(raw: np.ndarray) -> tuple[float | None, float | None]:
    """(pit line y, the player's feet y), or (None, None) when no pit is known."""
    if len(raw) >= P.OBS_LEN and raw[P.I_PIT_ON] > 0:
        return float(raw[P.I_PIT_Y]), float(raw[P.I_P_FEET_Y])
    if int(raw[P.I_SCENE]) == SALTBAKER_SCENE:
        return PIT_LINE, float(raw[P.I_P_Y]) + FEET_FROM_CENTRE
    return None, None


# Climbing reward (train_ppo --climb-reward c, round 7): in Saltbaker's stage 4 the platforms sink into the pit,
# and round 6 fell in ~10 times a minute after missed jumps (72% after >= 1 s in the air). Potential-based
# shaping, phi = c * min(feet above the pit line / 360, CLIMB_CAP), reward += gamma * phi' - phi: it pays for
# getting higher and charges for sinking, and over any stretch it sums to phi(end) - phi(start), so falling in
# and being knocked back up nets nothing (the hit penalty still applies) and it cannot be farmed.
CLIMB_CAP = 2.0


def climb_potential(raw: np.ndarray, c: float) -> float:
    if c == 0 or int(raw[P.I_SCENE]) != SALTBAKER_SCENE or int(raw[P.I_STAGE_ORD]) != PIT_STAGE:
        return 0.0
    line, feet = pit_line_feet(raw)
    return 0.0 if line is None else c * float(np.clip((feet - line) / 360.0, 0.0, CLIMB_CAP))


def room_potential(safe: np.ndarray | None, c: float) -> float:
    """-c x the share of movement sets with no way out (S2Shield.safe_moves; 0 outside stage 2): states with more
    ways out are worth more."""
    if c == 0 or safe is None:
        return 0.0
    return -c * (1.0 - float(np.mean(safe)))


def pit_features(raw: np.ndarray, prev: np.ndarray | None) -> np.ndarray:
    f = np.zeros(N_PIT_FEAT, np.float32)
    f[4] = SINK_MAX_S
    line, feet = pit_line_feet(raw)
    if line is not None:
        f[0], f[1] = 1.0, np.clip((feet - line) / 360.0, -1.0, 3.0)
    if prev is not None:
        def plats(o):
            n = min(int(o[P.I_N_SOLID]), P.MAX_SOLID)
            s = o[P.SOLID0:P.SOLID0 + n * P.SOLID_DIM].reshape(n, P.SOLID_DIM)
            return s[(s[:, 4] != P.SOLID_WALL) & (s[:, 4] != P.SOLID_CEILING)]
        a, b = plats(prev), plats(raw)
        moves = []
        for r in b:
            c = a[(a[:, 4] == r[4]) & (np.abs(a[:, 2] - r[2]) < 1.0)]
            if len(c):
                d = r[:2] - c[np.argmin(np.hypot(*(c[:, :2] - r[:2]).T))][:2]
                if np.hypot(*d) < 80.0:
                    moves.append(d)
        if moves:
            vx, vy = np.median(np.asarray(moves), 0)
            f[2], f[3] = np.clip(vx / PLAT_VEL_SCALE, -3.0, 3.0), np.clip(vy / PLAT_VEL_SCALE, -3.0, 3.0)
            if line is not None and vy < -1.0:
                f[4] = min(SINK_MAX_S, max(0.0, feet - line) / -vy / 15.0)
    return f


class MapShield:
    def __init__(self, dmap: DangerMap, motion: MotionModel, horizon: int = 6, tau: float = 0.3,
                 margin: float = 0.15, device: str = "cpu", graph: bool = True):
        self.device = torch.device(device)          # where the heatmap runs; the motion model stays on the CPU
        self.dmap, self.motion = dmap.to(self.device).eval(), motion.eval()
        hs = [h for h in dmap.cfg.horizons if h <= min(horizon, STEPS)]
        self.hs = np.asarray(hs)
        self.hidx = np.asarray([dmap.cfg.horizons.index(h) for h in hs])
        self.horizon = int(self.hs.max())
        self.tau, self.margin = tau, margin
        self.cands = candidate_plans(STEPS)
        gx, gy = np.meshgrid(np.asarray(GRID_DX), np.asarray(GRID_DY), indexing="ij")
        self.gx, self.gy = gx.ravel(), gy.ravel()
        self.ghidx = np.asarray([dmap.cfg.horizons.index(h) for h in GRID_H])
        self.tok = LiveTokens()
        self.cuda_graph = None
        if self.device.type == "cuda" and graph:
            self._build_graph()
        self.reset()

    def reset(self) -> None:
        self.tok.reset()
        self.raws: list[np.ndarray] = []
        self.acts: list[np.ndarray] = []
        self.last_risks: np.ndarray | None = None
        self._state = None

    # ------------------------------------------------------------------ per step
    @torch.inference_mode()
    def observe_state(self, raw: np.ndarray) -> None:
        """Call once with every new raw observation (the first after a reset too), before decide()."""
        raw = np.asarray(raw, np.float32)
        self._toks = self.tok.update(raw)
        self._enc = None
        self.raws = (self.raws + [raw])[-3:]
        r = self.raws
        prev, prev2 = r[-2] if len(r) > 1 else r[-1], r[-3] if len(r) > 2 else r[0]
        if len(prev) != len(raw) or len(prev2) != len(raw):
            prev, prev2 = raw, raw
        z = np.zeros(7, np.int64)
        a1 = self.acts[-1] if self.acts else z
        a2 = self.acts[-2] if len(self.acts) > 1 else z
        self._state = (state_features(raw, prev, prev2, a1, a2), raw)
        self.last_risks = None

    def _encoded(self):
        """The encoder's output for the observed state (computed when first needed)."""
        if self._enc is None:
            mem, pad, kin = self.dmap.encode(*(t.to(self.device) for t in self._toks))
            keep = ~pad[0]                 # empty hazard slots get no attention: drop them (same result, faster)
            self._enc = (mem[:, keep], pad[:, keep], kin[:, keep])
        return self._enc

    def _plan_queries(self, plans: np.ndarray):
        """Queries (qx, qy, horizon index, box h), flattened, for n plans (n, steps, 7): where the motion
        model puts the player at each of the horizons. Also keeps each plan's pit risk (self._pit, (n,))."""
        ms, raw = self._state
        full = self.motion.predict_px(ms, plans)                               # (n, steps, 3)
        self._pit = self.pit_risk(full, raw)
        mv = full[:, self.hs - 1]                                              # (n, H, 3)
        qx = np.clip(raw[P.I_P_X] + mv[..., 0], *X_RANGE).ravel()
        qy = (raw[P.I_P_Y] + mv[..., 1]).ravel()
        return qx, qy, np.tile(self.hidx, len(plans)), mv[..., 2].ravel()

    @torch.inference_mode()
    def _decode(self, qx, qy, hi, bh) -> np.ndarray:
        enc, dev = self._encoded(), self.device
        t = lambda a: torch.as_tensor(np.asarray(a), dtype=torch.float32, device=dev)[None]  # noqa: E731
        bh = t(bh)
        hi = torch.as_tensor(np.asarray(hi), dtype=torch.long, device=dev)[None]
        return torch.sigmoid(self.dmap.decode(enc, t(qx), t(qy), hi, torch.full_like(bh, BOXES[0][0]), bh,
                                              fast=True))[0].cpu().numpy()

    def _risk_from(self, p: np.ndarray) -> np.ndarray:
        return 1 - np.prod(1 - p.reshape(-1, len(self.hs)), 1)

    def pit_risk(self, full: np.ndarray, raw: np.ndarray) -> np.ndarray:
        """(n,): 1 if a plan's lowest predicted point is PIT_SOFT below the pit line, 0 if PIT_SOFT above."""
        zero = np.zeros(len(full))
        if not getattr(self, "pit", True):
            return zero
        salt, stage = int(raw[P.I_SCENE]) == SALTBAKER_SCENE, int(raw[P.I_STAGE_ORD])
        if salt and stage != PIT_STAGE:
            return zero
        if len(raw) >= P.OBS_LEN and raw[P.I_PIT_ON] > 0:          # plugin 0.3.9+
            line, feet = float(raw[P.I_PIT_Y]), float(raw[P.I_P_FEET_Y])
        elif salt:                                                 # older recordings: stage 4 only
            line, feet = PIT_LINE, float(raw[P.I_P_Y]) + FEET_FROM_CENTRE
        else:
            return zero
        low = feet + full[..., 1].min(1)
        return np.clip((line + PIT_MARGIN + PIT_SOFT - low) / (2 * PIT_SOFT), 0.0, 1.0)

    def _plan_risk(self, plans: np.ndarray) -> np.ndarray:
        """Risk (n,) of n plans (n, steps, 7) in the observed state: touched by a hazard or into the pit."""
        r = self._risk_from(self._decode(*self._plan_queries(plans)))
        return 1 - (1 - r) * (1 - self._pit)

    @torch.inference_mode()
    def candidate_risks(self) -> np.ndarray:
        """Risk of the 36 held plans in the observed state (computed once per state)."""
        if self.last_risks is None:
            if self.cuda_graph is not None:
                self.features()
            else:
                self.last_risks = self._plan_risk(self.cands)
        return self.last_risks

    def _grid_queries(self):
        _, raw = self._state
        G, nh = len(self.gx), len(GRID_H)
        has_box = len(raw) >= P.OBS_LEN_V036 and raw[P.PBOX0 + 3] > 0
        h = float(raw[P.PBOX0 + 3]) if has_box else BOXES[0][1]
        qx = np.tile(np.clip(raw[P.I_P_X] + self.gx, *X_RANGE), nh)
        qy = np.tile(raw[P.I_P_Y] + self.gy, nh)
        return qx, qy, np.repeat(self.ghidx, G), np.full(G * nh, h)

    @torch.inference_mode()
    def grid(self) -> np.ndarray:
        """(N_GRID,): chance a player-sized box at each grid point is touched GRID_H steps from now."""
        return self._decode(*self._grid_queries())

    @torch.inference_mode()
    def features(self) -> np.ndarray:
        """Plan risks and grid in one batch of queries."""
        pq, gq = self._plan_queries(self.cands), self._grid_queries()
        q = [np.concatenate([a, b]) for a, b in zip(pq, gq)]
        p = self._graph_run(q) if self.cuda_graph is not None else self._decode(*q)
        n = len(pq[0])
        if self.last_risks is None:
            self.last_risks = 1 - (1 - self._risk_from(p[:n])) * (1 - self._pit)
        return np.concatenate([self.last_risks, p[n:]]).astype(np.float32)

    # ------------------------------------------------------------------ GPU: one CUDA graph per step
    # On a GPU a step's few hundred small operations cost more to launch than to run. The encoder and
    # the decoder for the fixed set of queries (36 plans x horizons, then the grid) are recorded once as
    # a CUDA graph; each step copies the tokens and queries in (one transfer) and replays it. All 18
    # token slots stay (masked as usual) so the shapes never change.
    def _graph_layout(self):
        Q = N_PLANS * len(self.hs) + N_GRID
        n_tok = N_HAZ * FH_ + N_HAZ + FP_ + FB_ + (N_HAZ + 2) * 4
        return Q, n_tok

    def _graph_body(self, buf):
        Q, _ = self._graph_layout()
        o = [0]

        def take(n, *shape):
            v = buf[o[0]:o[0] + n].view(*shape)
            o[0] += n
            return v
        haz = take(N_HAZ * FH_, 1, N_HAZ, FH_)
        hmask = take(N_HAZ, 1, N_HAZ) > 0.5
        pl, bo = take(FP_, 1, FP_), take(FB_, 1, FB_)
        kin = take((N_HAZ + 2) * 4, 1, N_HAZ + 2, 4)
        qx, qy, hi, bh = take(Q, 1, Q), take(Q, 1, Q), take(Q, 1, Q).long(), take(Q, 1, Q)
        enc = self.dmap.encode(haz, hmask, pl, bo, kin)
        return torch.sigmoid(self.dmap.decode(enc, qx, qy, hi, torch.full_like(bh, BOXES[0][0]), bh, fast=True))[0]

    @torch.inference_mode()
    def _build_graph(self) -> None:
        Q, n_tok = self._graph_layout()
        self._stage = torch.zeros(n_tok + 4 * Q, dtype=torch.float32).pin_memory()
        self._stage_np = self._stage.numpy()
        self._gbuf = torch.zeros(n_tok + 4 * Q, dtype=torch.float32, device=self.device)
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            for _ in range(3):
                self._graph_body(self._gbuf)
        torch.cuda.current_stream().wait_stream(side)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            self._gout = self._graph_body(self._gbuf)
        self.cuda_graph = g

    def _graph_run(self, q) -> np.ndarray:
        Q, n_tok = self._graph_layout()
        haz, hmask, pl, bo, kin = self._toks
        st = self._stage_np
        o = 0
        for a in (haz, hmask, pl, bo, kin, *q):
            a = a.numpy() if torch.is_tensor(a) else np.asarray(a)
            st[o:o + a.size] = a.ravel()
            o += a.size
        assert o == n_tok + 4 * Q, (o, n_tok, Q)
        self._gbuf.copy_(self._stage, non_blocking=True)
        self.cuda_graph.replay()
        return self._gout.cpu().numpy()

    @torch.inference_mode()
    def decide(self, action, shield: bool = True) -> tuple[np.ndarray, float, bool]:
        """(action to press, its risk, whether the shield replaced the policy's action) in the observed
        state. shield=False only scores the policy's action."""
        action = np.asarray(action, np.int64)
        raw = self._state[1]
        # EX only fires with a full card in the meter (10); otherwise pressing it changes nothing, and the
        # policy's buttons are one of the 36 scored plans: reuse that risk
        ex_fires = action[5] == 1 and raw[P.I_P_SUPER] >= EX_COST
        if self.last_risks is not None and not ex_fires:
            own = self.last_risks[((action[0] * 3 + action[1]) * 2 + action[2]) * 2 + action[4]]
        else:
            own = self._plan_risk(np.repeat(action[None, None], STEPS, 1))[0]
        out, risk, replaced = action, float(own), False
        self.own_risk = float(own)
        if shield and own > self.tau and raw[P.I_P_VULNERABLE] > 0:
            alt = self.candidate_risks()
            j = int(np.argmin(alt))
            if alt[j] < own - self.margin:
                out = self.cands[j, 0].copy()
                out[3], out[6] = action[3], action[6]
                risk, replaced = float(alt[j]), True
        self.acts = (self.acts + [out])[-2:]
        return out, risk, replaced

    def record(self, action) -> None:
        """When decide() is not called (features only): the buttons pressed this step."""
        self.acts = (self.acts + [np.asarray(action, np.int64)])[-2:]

    # ------------------------------------------------------------------ danger.Shield's interface
    def __call__(self, obs, action, raw=None) -> tuple[np.ndarray, float, bool]:
        self.observe_state(raw)
        return self.decide(action)

    def observe(self, obs, action, raw=None) -> float:
        """Risk of the policy's own action, without changing it."""
        self.observe_state(raw)
        return self.decide(action, shield=False)[1]


class MapWrapper:
    """The env as round 6 sees it: the observation gets the N_FEAT danger features appended, and the
    shield (if on) replaces risky actions, costing `penalty` reward each time. info gets "shielded",
    "risk" and, when replaced, "shield_action" (the buttons pressed instead, for the trainer's imitation
    loss). Wrap it around the EpisodeRecorder: recordings keep the env's own features."""

    def __init__(self, env, shield: MapShield, penalty: float = 0.1, features: bool = True, shield_on: bool = True,
                 blocked_cost: float = 0.0, pit: bool = False, climb: float = 0.0, gamma: float = 0.99,
                 landing: bool = False, teacher: bool = False, doom_penalty: float = 0.0, room: float = 0.0):
        self.env, self.shield = env, shield
        self.penalty, self.use_features, self.shield_on = float(penalty), features, shield_on
        self.blocked_cost = float(blocked_cost)  # see danger.ShieldWrapper
        self.use_pit, self._prev = pit, None   # pit: append pit_features after the danger features
        self.climb, self.gamma = float(climb), float(gamma)  # climb: climb_potential's c (0 = off)
        # the stage-2 shield as a teacher (s2_shield.S2Shield; all off by default):
        #   teacher: info["teacher_safe"] = which of the 24 movement sets leave a way out, on vulnerable stage-2
        #     steps where some do and some do not (for the trainer's safe-set imitation loss, PPOConfig.teacher_coef)
        #   doom_penalty: reward lost on a step whose own buttons leave no way out (whether or not the shield
        #     then steps in), at the moment of the mistake instead of when the hit lands
        #   room: potential-based reward gamma * phi' - phi with phi = -room * (1 - safe movement sets / 24)
        self.teacher, self.doom_penalty, self.room = bool(teacher), float(doom_penalty), float(room)
        self._safe = None
        inner = env.observation_space
        from .platforms import N_LAND_FEAT, landing_features
        self.use_landing, self._landing = landing, landing_features  # landing: platforms.landing_features last
        extra = (N_FEAT if features else 0) + (N_PIT_FEAT if pit else 0) + (N_LAND_FEAT if landing else 0)
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (inner.shape[0] + extra,), np.float32)

    def __getattr__(self, name):  # client, action_space, set_curriculum, _raw, ...
        if name == "env":
            raise AttributeError(name)
        return getattr(self.env, name)

    def _obs(self, obs):
        raw = self.env._raw
        self.shield.observe_state(raw)
        if self.teacher or self.room:
            self._safe = self.shield.safe_moves() if hasattr(self.shield, "safe_moves") else None
        parts = [np.asarray(obs, np.float32)]
        if self.use_features:
            parts.append(self.shield.features())
        if self.use_pit:
            parts.append(pit_features(raw, self._prev))
        if self.use_landing:
            parts.append(self._landing(raw, self._prev))
        self._prev = np.array(raw, copy=True)
        return np.concatenate(parts) if len(parts) > 1 else obs

    def reset(self, **kw):
        obs, info = self.env.reset(**kw)
        self.shield.reset()
        self._prev = None
        return self._obs(obs), info

    def step(self, action):
        a = self.env.effective_action(action)
        safe0 = self._safe
        vulnerable0 = bool(self.env._raw[P.I_P_VULNERABLE] > 0)
        a2, risk, replaced = self.shield.decide(a, shield=self.shield_on)
        doomed = bool(getattr(self.shield, "doomed", False))
        phi0 = climb_potential(self.env._raw, self.climb) if self.climb else 0.0
        obs, r, term, trunc, info = self.env.step(a2)
        info = dict(info)
        if self.climb:
            info["climb"] = self.gamma * climb_potential(self.env._raw, self.climb) - phi0
            r += info["climb"]
        info["shielded"], info["risk"] = int(replaced), risk
        if replaced:
            info["shield_action"] = a2
        if self.teacher and safe0 is not None and vulnerable0 and safe0.any() and not safe0.all():
            info["teacher_safe"] = safe0
        if doomed:
            info["doomed"] = 1
            r -= self.doom_penalty
        from .danger import shield_cost
        cost = shield_cost(self.shield, risk, replaced, self.penalty, self.blocked_cost, info)
        out = self._obs(obs)
        if self.room:
            phi1 = 0.0 if (term or trunc) else room_potential(self._safe, self.room)
            info["room"] = self.gamma * phi1 - room_potential(safe0, self.room)
            r += info["room"]
        return out, r - cost, term, trunc, info

    def set_curriculum(self, s2_intervene: float | None = None, **kw) -> None:
        """The trainer's per-reset settings: s2_intervene (S2Shield.intervene_p) here, the rest to the env."""
        if s2_intervene is not None:
            self.shield.intervene_p = float(s2_intervene)
        if kw:
            self.env.set_curriculum(**kw)

    def close(self):
        self.env.close()


def load(map_path, motion_path, **kw) -> MapShield:
    from .danger_map import load as load_map
    from .motion import load_model
    return MapShield(load_map(map_path), load_model(motion_path), **kw)
