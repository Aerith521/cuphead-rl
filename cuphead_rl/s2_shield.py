"""Stage-2 shield from the game's own rules: dodges what s2_predict says is coming, moving as player_sim says she moves.

Every step of Saltbaker's stage 2 (stage label 1):
  - s2_predict.S2Predictor places every hazard 1..horizon steps ahead (bullets, mint leaves, the jumper, turrets);
  - player_sim.Tracker follows Ms. Chalice frame by frame (LevelPlayerMotor's rules: walk, jump hold, double jump,
    dash and its cooldowns, EX freeze and knockback, the sloped floor, the walls) and rolls out plans: the policy's
    buttons this step followed by its buttons held or by any of 24 movement sets held (25 continuations), and 312
    alternatives without EX: 24 first parts (left/none/right x down x jump x dash) held for `switch` steps, then
    13 second parts (left/none/right x jump x dash, or the first part kept), with the policy's aim, shooting and lock;
  - a plan's danger is the first step at which her hurt box comes within `margin` px of a hazard's hurt area
    (checked every frame; hazard boxes widened by s2_predict.HURT_PAD and interpolated between steps).
The policy's buttons are kept while they leave a way out: some continuation is never hit within the horizon. Only
when every continuation is hit (and she can be hurt now) are the movement buttons (left/right, up/down, jump, dash)
of the alternative hit latest, or never, with the most room, pressed instead, and the EX press dropped (an EX
freezes her for 0.25 s, then pushes her back for 0.3 s). The policy keeps aim, shooting and lock. (Training fires
Crackshot, not Chaser: save slot 2 has Crackshot first and the bridge never presses weapon switch. A Crackshot shot
that has not hit within 290 px cracks and the piece flies at the nearest enemy collider, so where she stands does
change damage.) Replaying the recorded buttons, holding the policy's buttons as its plan flagged 18% of steps,
while 39% of the hits came after the policy changed buttons on a path that was clear.

As a teacher in training (MapWrapper, train_ppo --s2-teacher / --s2-doom-penalty / --s2-room / --s2-fade-steps):
safe_moves() says which of the 24 movement sets pressed this step still leave a way out; `doomed` marks steps where
the policy's own buttons leave none; `intervene_p` < 1 lets some doomed steps through unchanged.

Stage 1 (stage label 0) works the same way with s1_predict.S1Predictor (strawberries, sugar cubes, limes, dough
cookies, the ceiling swooper) when `stages` includes 0 (train_ppo --s1-shield, eval_shield --s2-stages 0,1).

In the other stages the `base` shield (the round-6 map shield) decides, as before; its heatmap features stay the
policy's inputs in every stage. Interfaces: danger.Shield / MapShield's __call__, observe, reset (for
scripts/eval_shield.py, arm "s2") and MapShield's observe_state, decide, features, record (for map_shield.MapWrapper
in training: train_ppo.py --s2-shield).

In the game (2026-12-15, v6, stage 2 from a live start at 9 HP, 40 episodes each): 1.19 hits/min with this shield
vs 3.67 with the map shield; the first version, which moved her with the learned motion model (motion_v2), made it
worse (4.83). Offline, player_sim predicts her box 0.6 s ahead with the real buttons to 0 px (median and 90th
percentile; scripts/player_sim_eval.py), motion_v2 to 38 / 107 px.
"""
from __future__ import annotations

import time

import numpy as np

from . import protocol as P
from .planner import MOVE_HEADS
from . import s1_predict, s2_predict
from .player_sim import FRAMES, Tracker
from .s2_predict import box_gap

# the hazard predictor (and its hurt pads) for each stage label the shield can decide; stage label 2 (the bouncing
# body, wheels, bullets) is s3_predict, stage label 3 (the last stage: sinking platforms, the pit, pillars, the heart)
# s4_rules: both imported when asked for (s4_rules compiles numba code)
PREDICTORS = {0: (s1_predict.S1Predictor, s1_predict.HURT_PAD), 1: (s2_predict.S2Predictor, s2_predict.HURT_PAD)}
STAGE3, STAGE4 = 2, 3


def _predictor(stage: int):
    if stage == STAGE3 and stage not in PREDICTORS:
        from . import s3_predict
        PREDICTORS[STAGE3] = (s3_predict.S3Predictor, s3_predict.HURT_PAD)
    if stage == STAGE4 and stage not in PREDICTORS:
        from . import s4_rules
        PREDICTORS[STAGE4] = (s4_rules.S4Predictor, s4_rules.HURT_PAD)
    return PREDICTORS[stage]

NO_HIT = 10_000
MH = list(MOVE_HEADS)


def plan_parts() -> tuple[np.ndarray, np.ndarray]:
    """First parts (24, 4) and second parts (12, 4) as values of MOVE_HEADS (vertical 2 = down, 0 = the policy's
    aim)."""
    first = np.array([[x, 2 if d else 0, j, s] for x in range(3) for d in range(2) for j in range(2) for s in range(2)])
    second = np.array([[x, 0, j, s] for x in range(3) for j in range(2) for s in range(2)])
    return first, second


def plan_template(horizon: int, switch: int):
    """Movement buttons of every plan (n, horizon, 4), where the policy's own movement goes (n, horizon) and where
    the vertical button is the policy's aim (n, horizon); the first 25 plans are the continuations."""
    first, second = plan_parts()
    K = horizon
    mv, own, aim = [], [], []
    for i in range(1 + len(first)):                     # continuations: the policy's step, then held / a first part
        m = np.zeros((K, 4), np.int64)
        o = np.zeros(K, bool)
        o[0] = True
        if i == 0:
            o[:] = True
        else:
            m[1:] = first[i - 1]
        mv.append(m)
        own.append(o)
        aim.append(~o & (m[:, 1] != 2))
    for a in first:                                     # alternatives: a first part, then a second part or kept
        for j in range(len(second) + 1):
            m = np.repeat(a[None], K, 0)
            if j < len(second):
                m[switch:] = second[j]
            mv.append(m)
            own.append(np.zeros(K, bool))
            aim.append(m[:, 1] != 2)
    return np.stack(mv), np.stack(own), np.stack(aim), 1 + len(first)


def _jump_again() -> list[np.ndarray]:
    """Stage 4's extra continuations, rows of MOVE_HEADS from step 2 on (horizon - 1 rows are cut from these):
    let go of jump, then press it again from step 3 or 4 (the double jump the held / switched plans cannot
    express: a plan presses jump at most once), moving left, not or right; no dash, no down."""
    out = []
    for x in range(3):
        for wait in (1, 2):
            m = np.zeros((32, 4), np.int64)
            m[:, 0] = x
            m[wait:, 2] = 1
            out.append(m)
    return out


def _dash_later() -> list[np.ndarray]:
    """Stage 3's extra continuations besides _jump_again: let go of dash, then press it again from step 3, 4 or 5
    (an air dash timed to the bouncing body: the held / switched plans press dash on the next step or never),
    moving left, not or right; no jump, no down."""
    out = []
    for x in range(3):
        for wait in (1, 2, 3):
            m = np.zeros((32, 4), np.int64)
            m[:, 0] = x
            m[wait:, 3] = 1
            out.append(m)
    return out


def _alts(first, x_rows) -> list[np.ndarray]:
    """Extra alternatives: a first part, then let go of jump and dash for a step, then each row (from step 3)."""
    out = []
    for a in first:
        for r in x_rows:
            m = np.zeros((32, 4), np.int64)
            m[0] = a
            m[1] = [a[0], 0, 0, 0]
            m[2:] = r
            out.append(m)
    return out


def extra_plans(stage: int):
    """(extra continuation rows from step 2 on, extra alternatives) of a stage label, or None (stages 1, 2)."""
    first, _ = plan_parts()
    jump = [np.array([x, 0, 1, 0]) for x in range(3)]
    dash = [np.array([x, 0, 0, 1]) for x in range(3)]
    if stage == STAGE4:
        return _jump_again(), _alts(first, jump)
    if stage == STAGE3:
        return _jump_again() + _dash_later(), _alts(first, jump + dash)
    return None


N_AGAIN = 6   # stage 4's extra continuations (len(_jump_again()))


def plan_template_x(horizon: int, switch: int, extras, alts):
    """plan_template with extra continuations (the policy's step, then each row of `extras`) after its 25 and extra
    alternatives (each of `alts`, (>= horizon, 4) movement rows) after its 312."""
    mv, own, aim, n_own = plan_template(horizon, switch)
    K = horizon
    xm, xo, xa = [], [], []
    for r in extras:                                    # continuations
        m = np.zeros((K, 4), np.int64)
        m[1:] = r[:K - 1]
        o = np.zeros(K, bool)
        o[0] = True
        xm.append(m)
        xo.append(o)
        xa.append(~o & (m[:, 1] != 2))
    am = [np.asarray(m[:K], np.int64) for m in alts]
    ao = [np.zeros(K, bool) for _ in alts]
    aa = [m[:, 1] != 2 for m in am]
    mv = np.concatenate([mv[:n_own], np.stack(xm), mv[n_own:], np.stack(am)])
    own = np.concatenate([own[:n_own], np.stack(xo), own[n_own:], np.stack(ao)])
    aim = np.concatenate([aim[:n_own], np.stack(xa), aim[n_own:], np.stack(aa)])
    return mv, own, aim, n_own + len(extras)


def plan_template4(horizon: int, switch: int):
    """plan_template for stage 4: its 25 continuations + N_AGAIN jump-again continuations (the policy's step, then
    _jump_again), its 312 alternatives + 72 (a first part, then let go of jump and press it again from step 3,
    moving left / not / right)."""
    return plan_template_x(horizon, switch, *extra_plans(STAGE4))


N_MOVES = 24   # plan_parts' first parts: left/none/right x down x jump x dash (index x*8 + down*4 + jump*2 + dash)
# continuations safe_moves() tries second: first parts none+down, right+jump+dash, ... (a greedy cover of where the
# ways out were on 20 recorded stage-2 episodes of salt_s2_spec_v1: these 5 found 98.9% of them); as columns of
# teacher_template's (set, continuation) grid, where column 1 + i is first part i
_PROBE = np.array([1 + 4, 1 + 11, 1 + 18, 1 + 12, 1 + 21])
_REST = np.array([c for c in range(1, 1 + N_MOVES) if c not in set(_PROBE.tolist())])


def teacher_template(horizon: int) -> np.ndarray:
    """(24 * 25, horizon, 7) plans for safe_moves(): each of the 24 movement sets pressed this step, then held or
    any first part held from the next step on; shooting on, no aim, no EX, no lock (none of which moves her)."""
    first, _ = plan_parts()
    out = np.zeros((N_MOVES, 1 + N_MOVES, horizon, 7), np.int64)
    out[..., 3] = 1
    for m, a in enumerate(first):
        out[m, :, 0][:, MH] = a                 # this step: movement set m (every continuation)
        out[m, 0, 1:][:, MH] = a                # continuation 0: m held
        for i, b in enumerate(first):           # continuation 1 + i: first part i from the next step on
            out[m, 1 + i, 1:][:, MH] = b
    return out.reshape(N_MOVES * (1 + N_MOVES), horizon, 7)


def teacher_template_x(horizon: int, extras) -> np.ndarray:
    """teacher_template with extra continuations: (24 * (25 + len(extras)), horizon, 7), each movement set's 25
    continuations followed by the extra ones (columns 25..)."""
    base = teacher_template(horizon).reshape(N_MOVES, 1 + N_MOVES, horizon, 7)
    first, _ = plan_parts()
    ext = np.zeros((N_MOVES, len(extras), horizon, 7), np.int64)
    ext[..., 3] = 1
    for m, a in enumerate(first):
        ext[m, :, 0][:, MH] = a
        for i, r in enumerate(extras):
            ext[m, i, 1:][:, MH] = r[:horizon - 1]
    return np.concatenate([base, ext], 1).reshape(N_MOVES * (1 + N_MOVES + len(extras)), horizon, 7)


def teacher_template4(horizon: int) -> np.ndarray:
    """teacher_template for stage 4: the _jump_again continuations as columns 25.. ."""
    return teacher_template_x(horizon, _jump_again())


class S2Shield:
    def __init__(self, horizon: int = 9, margin: float = 8.0, switch: int = 2, base=None, stage: int = 1,
                 stages=None):
        self.horizon, self.margin, self.switch, self.stage = int(horizon), float(margin), int(switch), int(stage)
        self.stages = tuple(int(s) for s in stages) if stages else (self.stage,)   # stage labels it decides
        self.base = base
        self.mv, self.own_mask, self.aim_mask, self.n_own = plan_template(self.horizon, self.switch)
        self.teacher_plans = teacher_template(self.horizon)
        self._tmpl = {}   # stage label -> (mv, own_mask, aim_mask, n_own, teacher plans, columns per teacher row)
        for st in self.stages:   # stages 3 and 4: extra plans (jump again; stage 3: dash later too)
            ex = extra_plans(st)
            if ex is not None:
                self._tmpl[st] = (*plan_template_x(self.horizon, self.switch, *ex),
                                  teacher_template_x(self.horizon, ex[0]), 1 + N_MOVES + len(ex[0]))
        self.preds = {s: _predictor(s)[0]() for s in self.stages}
        self.pads = {s: _predictor(s)[1] for s in self.stages}
        self.prev_raw = None
        self.tracker = Tracker()
        self.ms: list[float] = []
        self.teacher_ms: list[float] = []
        self.raw = None
        # training only (map_shield.MapWrapper): chance that the shield really steps in when the policy's buttons
        # leave no way out (1 = always, as in the game; below 1 the policy meets some of its own mistakes)
        self.intervene_p = 1.0
        self._rng = np.random.default_rng()
        self.reset()

    def reset(self) -> None:
        for pr in self.preds.values():
            pr.reset()
        self.tracker.reset()
        self.raw = self.prev_raw = None
        self.own_risk = self.held_risk = 0.0
        self.doomed = False     # this step: vulnerable and the policy's buttons leave no way out
        self.last = None
        self.last_risks = None
        if self.base is not None:
            self.base.reset()

    def safe_moves(self) -> np.ndarray | None:
        """Which of the 24 movement sets (plan_parts' first parts) pressed this step still leave a way out: some
        continuation of it (held, or any first part held from the next step on) is never within `margin` px of a
        hurt area over the horizon, except while she rolls (a duck dash: no damage). A parry and the
        invulnerability after a hit are ignored (stage 4: s4_rules knows the parry). None outside its stages; all
        True with no hazards. Call after observe_state(), before decide() (it uses the buttons sent last step, like
        decide)."""
        if self.raw is None or int(self.raw[P.I_STAGE_ORD]) not in self.stages:
            return None
        t0 = time.perf_counter()
        hazards = self._hazards()
        st = int(self.raw[P.I_STAGE_ORD])
        if hazards is None and st != STAGE4:   # stage 4: the pit is always there
            safe = np.ones(N_MOVES, bool)
        else:   # same answer as all 600 plans, cheaper: each set held first (most are never hit), then for the
            # sets that are, 5 continuations that find 99% of the ways out, then the other 19 for the sets left
            # (stage 4: and its jump-again continuations)
            if st in self._tmpl:
                tp, nc = self._tmpl[st][4], self._tmpl[st][5]
                rest_cols = np.concatenate([_REST, np.arange(1 + N_MOVES, nc)])
            else:
                tp, nc, rest_cols = self.teacher_plans, 1 + N_MOVES, _REST
            tp = tp.reshape(N_MOVES, nc, self.horizon, 7)
            first, _ = self._danger(tp[:, 0], hazards)
            safe = first >= NO_HIT
            for cols in (_PROBE, rest_cols):
                rest = np.flatnonzero(~safe)
                if not rest.size:
                    break
                first, _ = self._danger(tp[rest][:, cols].reshape(-1, self.horizon, 7), hazards)
                safe[rest] = (first.reshape(rest.size, len(cols)) >= NO_HIT).any(1)
        self.teacher_ms.append(1000 * (time.perf_counter() - t0))
        return safe

    def _safe_moves_full(self) -> np.ndarray | None:
        """safe_moves() with all 600 plans at once (the reference for scripts/s2_teacher_check.py)."""
        if self.raw is None or int(self.raw[P.I_STAGE_ORD]) not in self.stages:
            return None
        hazards = self._hazards()
        st = int(self.raw[P.I_STAGE_ORD])
        if hazards is None and st != STAGE4:
            return np.ones(N_MOVES, bool)
        tp, nc = self._tmpl[st][4:6] if st in self._tmpl else (self.teacher_plans, 1 + N_MOVES)
        first, _ = self._danger(tp, hazards)
        return (first.reshape(N_MOVES, nc) >= NO_HIT).any(1)

    # ------------------------------------------------------------------ plans
    def _plans(self, action: np.ndarray) -> np.ndarray:
        """(25 + 312, horizon, 7), see plan_template (stages 3 and 4: plan_template_x with extra_plans); EX only on
        the first step of the continuations."""
        action = np.asarray(action, np.int64)
        st = int(self.raw[P.I_STAGE_ORD]) if self.raw is not None else -1
        mv_t, own_t, aim_t, n_own = self._tmpl[st][:4] if st in self._tmpl else (
            self.mv, self.own_mask, self.aim_mask, self.n_own)
        plans = np.repeat(np.repeat(action[None, None], self.horizon, 1), len(mv_t), 0)
        plans[:, 1:, 5] = 0
        plans[n_own:, 0, 5] = 0
        mv = np.where(own_t[..., None], action[MH], mv_t)
        mv[..., 1] = np.where(aim_t, 1 if action[1] == 1 else 0, mv[..., 1])
        plans[..., MH] = mv
        return plans

    def _hazards(self):
        """The hazards' hurt boxes every frame of the horizon (KF, N, 4), which are live (KF, N) and their padding
        (N,); None if there are none."""
        K = self.horizon
        st = int(self.raw[P.I_STAGE_ORD])
        predictor, hurt_pad = self.preds[st], self.pads[st]
        pred, cls = predictor.predict(K)                                         # (K, N, 4)
        if pred.shape[1] == 0:
            return None
        hz = np.concatenate([predictor.current()[None], pred], 0)                # (K+1, N, 4)
        s = (np.arange(1, FRAMES + 1) / FRAMES)[None, :, None, None]
        if hasattr(predictor, "frame_spans"):   # frames 1..a still at the last sample, from b on at the next one
            ab = predictor.frame_spans(K).astype(np.float32)                     # (K, N, 2)
            a, b = ab[:, None, :, 0:1], ab[:, None, :, 1:2]
            f = np.arange(1, FRAMES + 1, dtype=np.float32)[None, :, None, None]
            s = np.clip((f - a) / np.maximum(b - a, 1.0), 0.0, 1.0)              # (K, F, N, 1)
        hf = hz[:-1, None] + s * (hz[1:, None] - hz[:-1, None])                  # (K, F, N, 4)
        hf[..., 2:] = np.broadcast_to(hz[1:, None, :, 2:], hf[..., 2:].shape)
        hf = hf.reshape(K * FRAMES, -1, 4)
        pad = np.array([hurt_pad.get(c, 0.0) for c in cls], np.float32)
        if st == STAGE4:     # and which one is the heart she can parry
            return hf, hf[..., 2] > 0, pad, np.array([c == "heart_pink" for c in cls], bool)
        return hf, hf[..., 2] > 0, pad

    def _danger(self, plans: np.ndarray, hazards=False):
        """For each plan: the first step (1..horizon) she is within `margin` of a hurt area (NO_HIT if never) and the
        smallest gap over the horizon. hazards: _hazards() if already computed."""
        K = self.horizon
        n = len(plans)
        if hazards is False:
            hazards = self._hazards()
        if int(self.raw[P.I_STAGE_ORD]) == STAGE4:
            from . import s4_rules
            pb, feet, parry_on, inv = s4_rules.rollout_plans(self.tracker, plans, self.raw, self.prev_raw)
            line = float(self.raw[P.I_PIT_Y]) if self.raw[P.I_PIT_ON] > 0 else None
            return s4_rules.danger(pb, feet, parry_on, hazards, line, self.margin, K, NO_HIT, inv)
        if hazards is None:
            return np.full(n, NO_HIT), np.full(n, 1e4)
        hf, live, pad = hazards
        pb, inv = self.tracker.rollout_inv(plans)                                # (n, KF, 4), (n, KF)
        g = box_gap(hf[None, :, :, 0], hf[None, :, :, 1], hf[None, :, :, 2], hf[None, :, :, 3],
                    pb[:, :, None, 0], pb[:, :, None, 1], pb[:, :, None, 2], pb[:, :, None, 3])  # (n, KF, N)
        g = np.where(live[None], np.maximum(g - pad, 0.0), 1e4).min(2)          # (n, KF)
        g = np.where(inv, 1e4, g)                    # rolling (a duck dash): nothing hurts her
        gs = g.reshape(n, K, FRAMES).min(2)                                      # (n, K)
        hit = gs <= self.margin
        first = np.where(hit.any(1), hit.argmax(1) + 1, NO_HIT)
        return first, gs.min(1)

    def _decide_s2(self, action, shield: bool) -> tuple[np.ndarray, float, bool]:
        t0 = time.perf_counter()
        action = np.asarray(action, np.int64)
        plans = self._plans(action)
        st = int(self.raw[P.I_STAGE_ORD])
        no = self._tmpl[st][3] if st in self._tmpl else self.n_own
        hazards = self._hazards()
        first, room = self._danger(plans[:no], hazards)  # the continuations first: most steps stop here
        own_first = int(first.max())                    # the policy's step still leaves a way out if NO_HIT
        self.own_risk = 1.0 if own_first < NO_HIT else 0.0
        self.held_risk = 1.0 if first[0] < NO_HIT else 0.0
        out, risk, replaced = action, self.own_risk, False
        self.doomed = bool(self.raw[P.I_P_VULNERABLE] > 0 and own_first < NO_HIT)
        if shield and self.doomed and (self.intervene_p >= 1.0 or self._rng.random() < self.intervene_p):
            fa, ra = self._danger(plans[no:], hazards)  # no way out: the alternatives
            score = np.minimum(fa, self.horizon + 1) * 1000.0 + np.minimum(ra, 100.0)
            j = int(np.argmax(score))
            if fa[j] > own_first:
                out = action.copy()
                out[MH] = plans[no + j, 0, MH]
                out[5] = 0
                replaced = True
                risk = 1.0 if fa[j] < NO_HIT else 0.0
            first, room = np.concatenate([first, fa]), np.concatenate([room, ra])
        self.last = (first, room)
        self.ms.append(1000 * (time.perf_counter() - t0))
        return out, risk, replaced

    # ------------------------------------------------------------------ MapShield's interface (MapWrapper)
    def observe_state(self, raw: np.ndarray) -> None:
        """Every new raw observation (the first after a reset too), before decide() / features()."""
        self.prev_raw = self.raw
        self.raw = np.asarray(raw, np.float32)
        self.tracker.observe(self.raw)
        for pr in self.preds.values():
            pr.update(self.raw)
        if self.base is not None:
            self.base.observe_state(self.raw)

    def features(self) -> np.ndarray:
        return self.base.features()

    def decide(self, action, shield: bool = True) -> tuple[np.ndarray, float, bool]:
        if int(self.raw[P.I_STAGE_ORD]) not in self.stages:
            self.doomed = False
            if self.base is not None:
                out = self.base.decide(action, shield=shield)
            else:
                out = (np.asarray(action, np.int64), 0.0, False)
            self.own_risk = float(getattr(self.base, "own_risk", out[1]))
        else:
            out = self._decide_s2(action, shield)
            if self.base is not None:
                self.base.record(out[0])
        self.tracker.sent(out[0])
        return out

    def record(self, action) -> None:
        if self.base is not None:
            self.base.record(action)
        self.tracker.sent(action)

    # ------------------------------------------------------------------ danger.Shield's interface (eval_shield)
    def __call__(self, obs, action, raw=None) -> tuple[np.ndarray, float, bool]:
        self.observe_state(raw)
        return self.decide(action)

    def observe(self, obs, action, raw=None) -> float:
        """Danger of the policy's own action (1 = no way out within the horizon), without changing it."""
        self.observe_state(raw)
        return self.decide(action, shield=False)[1]


def load(base=None, **kw) -> S2Shield:
    return S2Shield(base=base, **kw)
