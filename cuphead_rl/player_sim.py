"""Ms. Chalice's movement, frame by frame, as the game's code does it (LevelPlayerMotor, read from Assembly-CSharp
with tools/gamecode/IL.cs), for Saltbaker's flat arena (no platforms).

Per fixed frame (1/60 s; one env step = 4 frames, the buttons held for all 4, presses count on the first):
  HandleLooking: facing = last non-zero left/right.
  HandleInput:   while dashing, jump presses are buffered (0.134 s);
                 HandleDash (if it acts, jumping and walking are skipped this frame):
                   ready + dash press (on the ground: >= 0.1 s after the last ground dash) -> start: direction = facing,
                     a jump hold ends, no movement this frame, no gravity;
                   next frames: 1100 px/s along the direction, vertical speed 0, for 0.3 s; then ended;
                   ended: on the ground -> ready; in the air (Chalice) -> ready once the 0.3 s parry cooldown is over;
                 HandleJumping: ready + jump press -> leave the ground, speed = first jump power (-0.63), hold;
                   hold: speed = jump power (-0.63, after a double jump -0.55) every frame until >= 0.01 s and the button
                   is released, or 0.16 s (the release frame still sets it);
                   Chalice, jump used and no double jump yet: jump press -> double jump (-0.55, hold again); it also
                   readies an ended dash;
                 HandleLocked: lock held on the ground roots her; HandleWalking: 490 px/s left/right, 0 when ducking
                   (down on the ground) or locked.
  HandleFalling: speed += 1620 / (7.3 * 60) / 60 each frame (not while dashing in the air), clamped to [-10, 1].
  Move:          vertical px/s = -1620 * speed (EaseUtils linear between +-maxY); walls at x = +-785 (box centre);
                 lands on the floor (feet y = -370) when falling.
Collider (LevelPlayerColliderManager): dashing 50x35, centre 25 above the feet; in the air before the double jump
50x75 at 78, after it 50x50 at 57; ducking 50x35 at 25; standing 50x105 at 62.

All checked against recorded stage-2 fights (walk 32.7 px a step, dash 73.3, gravity 26.6 px a step^2, terminal fall
108, a jump / dash / double jump sequence to 0.2 px). Not modelled: hits (knockback; the player cannot be hurt then
anyway), parry bounces, the super / EX, platforms.

Vectorised over n plans: PlayerSim holds (n,) arrays; Tracker follows the real game step by step (simulate the
buttons sent, then overwrite what the observation shows) and rolls plans out from there.
"""
from __future__ import annotations

import os

import numpy as np

from . import protocol as P

DT = np.float32(1.0 / 60.0)
FRAMES = 4
MOVE = 490.0
MAXY = 1620.0
G = np.float32(1620.0 / (7.3 * 60.0)) * DT
JUMP1, JUMP2 = -0.63, -0.55
HOLD_MIN, HOLD_MAX = 0.01, 0.16
DASH, DASH_TIME = 1100.0, 0.3
GROUND_DASH_CD, PARRY_CD = 0.1, 0.3
BUFFER = 0.134
COYOTE = 0.0834
FLOOR = -370.0             # flat middle; the sides slope up (floor_y)
SLOPE, SLOPE_L, SLOPE_R = 0.052, -361.0, 519.0
LAND_SKIN = 20.0           # lands when the feet are this close above the floor while falling (7.5 .. 21.5 in recordings)
WALL, WALL_EARLY = 755.0, 785.0   # box centre x limit; 785 in the first ~4 s of stage 2 (the phase change)
X_MIN, X_MAX = -WALL_EARLY, WALL_EARLY
EX_COST = 10.0             # super meter of one card
EX_FREEZE, EX_KB_END = 15, 33   # frames after the EX press frame: frozen 1..15, knocked back 16..33, free from 34
EX_KNOCKBACK = 230.0
WIDTH = 50.0
# (centre above the feet, height) per collider state
BOX_DASH, BOX_AIR1, BOX_AIR2, BOX_DUCK, BOX_STAND = (25.0, 35.0), (78.0, 75.0), (57.0, 50.0), (25.0, 35.0), (62.0, 105.0)
NONE, BUF_JUMP, BUF_DASH, BUF_SUPER = 0, 1, 2, 3


def floor_y(x):
    """Feet y of the stage-2 floor under x: flat at -370 between -361 and 519, rising 0.052 px per px towards
    both walls (measured from grounded recorded frames)."""
    x = np.asarray(x, np.float64)
    return FLOOR + SLOPE * (np.maximum(0.0, SLOPE_L - x) + np.maximum(0.0, x - SLOPE_R))

_FIELDS = dict(x=np.float64, feet=np.float64, yv=np.float32, grounded=bool, jstate=np.int8, jtimer=np.float32,
               tia=np.float32, djumped=bool, dstate=np.int8, dtimer=np.float32, ddir=np.float32, gdash=bool,
               tsgd=np.float32, pcool=bool, pcool_t=np.float32, duckd=bool, buf=np.int8, tbuf=np.float32,
               face=np.float32, locked=bool, move=np.float32, dashv=np.float32, parry=bool,
               ex_t=np.int16, ex_kb=bool, ex_air=bool, meter=np.float32, nograv=np.int8, fshift=np.float32,
               snapwait=np.int8, ducking=bool, bstate=np.int8, wl=np.float32, wr=np.float32)
# collider states (LevelPlayerColliderManager): standing, ducking, dashing, in the air before / after the double jump
B_STAND, B_DUCK, B_DASH, B_AIR1, B_AIR2 = 0, 1, 2, 3, 4
_B_OFF = np.array([BOX_STAND[0], BOX_DUCK[0], BOX_DASH[0], BOX_AIR1[0], BOX_AIR2[0]])
_B_H = np.array([BOX_STAND[1], BOX_DUCK[1], BOX_DASH[1], BOX_AIR1[1], BOX_AIR2[1]])


class PlayerSim:
    """n copies of the player's motor state."""

    def __init__(self, n: int = 1):
        for k, t in _FIELDS.items():
            setattr(self, k, np.zeros(n, t))
        self.face[:] = 1.0
        self.grounded[:] = True
        self.feet[:] = FLOOR
        self.tsgd[:] = 1000.0
        self.tbuf[:] = 1000.0
        self.ex_t[:] = -1
        self.wl[:], self.wr[:] = -WALL, WALL
        self._rec = None

    def floor(self) -> np.ndarray:
        return floor_y(self.x) + self.fshift

    def copy(self, n: int | None = None) -> "PlayerSim":
        """A copy; with n, n copies of the first entry."""
        out = PlayerSim.__new__(PlayerSim)
        out._rec = None
        for k in _FIELDS:
            v = getattr(self, k)
            setattr(out, k, np.repeat(v[:1], n) if n is not None else v.copy())
        return out

    # ------------------------------------------------------------------ one fixed frame
    def frame(self, h, hm, down, vnz, jump, lock, jdown=None, jup=None, ddown=None, sdown=None) -> None:
        """One fixed frame. h (n,) -1 left / 0 / 1 right, hm = h * MOVE; down, vnz: down held, up or down held;
        jump, lock held; jdown, jup, ddown, sdown: jump / dash / EX pressed, jump released this frame (None: not
        this frame; presses only happen on the first frame of a step). All (n,) arrays."""
        st = self.dstate.copy()
        d1, d2, d4 = st == 1, st == 2, st == 4
        two = d1 | d2
        # the collider manager runs before the motor: the hurt box follows the state after the previous frame
        self.bstate = np.where(two, B_DASH, np.where(~self.grounded, np.where(self.djumped, B_AIR2, B_AIR1),
                                                     np.where(self.ducking, B_DUCK, B_STAND))).astype(np.int8)
        # EX in progress (LevelPlayerWeaponManager.StartEx / LevelPlayerMotor.exMove_cr): frozen, then knocked back
        busy = None
        ex = self.ex_t >= 0
        if ex.any():
            self.ex_t[ex] += 1
            frozen = ex & (self.ex_t <= EX_FREEZE)
            kb = ex & (self.ex_t > EX_FREEZE) & (self.ex_t <= EX_KB_END)
            fin = ex & (self.ex_t > EX_KB_END)
            self.ex_t[fin] = -1
            self.yv[fin] = 0.0
            self.nograv[fin] = 2
            self.jstate[fin] = np.where(self.grounded[fin], 0, 2)
            busy = frozen | kb
            if kb.any():                                # input off: presses are buffered; moved backwards
                if jdown is not None:
                    for m, code in ((kb & jdown, BUF_JUMP), (kb & ~jdown & ddown, BUF_DASH),
                                    (kb & ~jdown & ~ddown & sdown, BUF_SUPER)):
                        self.buf[m] = code
                        self.tbuf[m] = 0.0
                self.tbuf[kb] += DT
                vx = np.where(self.ex_kb, -self.face * EX_KNOCKBACK, 0.0)
                self.x = np.where(kb, np.clip(self.x + vx * float(DT), self.wl, self.wr), self.x)
            if busy.all():
                return
            saved = {k: getattr(self, k)[busy].copy() for k in _FIELDS if k != "bstate"}
            st = self.dstate.copy()
            d1, d2, d4 = st == 1, st == 2, st == 4
            two = d1 | d2

        # HandleLooking
        self.face = np.where(h != 0, h, self.face)
        # HandleInput
        self.tbuf += DT
        self.tsgd += DT
        if jdown is not None:
            b = two & jdown
            self.buf[b] = BUF_JUMP
            self.tbuf[b] = 0.0
        has_b = ((self.buf != NONE) & (self.tbuf < BUFFER)).any()

        def buffered(code):
            return ((self.buf == code) & (self.tbuf < BUFFER)) if has_b else None

        def either(p, q):
            return p if q is None else (q if p is None else (p | q))

        # HandleDash
        start = None
        trig = either(ddown, buffered(BUF_DASH))
        if trig is not None:
            start = (st == 0) & trig & ~(self.grounded & (self.tsgd <= GROUND_DASH_CD))
            if start.any():
                ducking = down & ~self.locked & self.grounded
                self.buf[start] = NONE
                self.dstate[start] = 1
                self.ddir[start] = self.face[start]
                self.gdash[start] = self.grounded[start]
                self.duckd[start] = ducking[start]
                self.jstate[start & (self.jstate == 1)] = 2
                self.move[start] = 0.0
            else:
                start = None
        if d1.any():
            self.dstate[d1] = 2
            par = d1 & ~self.duckd & ~self.pcool
            self.parry |= par
            self.pcool |= par
        if two.any():
            self.dashv[two] = DASH * self.ddir[two]
            self.dtimer[two] += DT
            self.yv[two] = 0.0
            done = two & (self.dtimer >= DASH_TIME)
            if done.any():
                self.dstate[done] = 4
                self.dtimer[done] = 0.0
                self.dashv[done] = 0.0
        if d4.any():
            g4 = d4 & self.grounded
            self.dstate[g4] = 0
            self.tsgd[g4 & self.gdash] = 0.0
            self.pcool[g4] = False
            self.pcool_t[g4] = 0.0
            self.gdash[d4 & ~self.grounded] = False
            self.duckd[d4] = False
            self.dstate[d4 & ~self.pcool] = 0
            cc = d4 & self.pcool
            self.pcool_t[cc] += DT
            rel = cc & (self.pcool_t >= PARRY_CD)
            self.pcool[rel] = False
            self.pcool_t[rel] = 0.0
        nh = ~two if start is None else ~(start | two)

        # HandleJumping
        trig = either(jdown, buffered(BUF_JUMP))
        if trig is not None:
            js = nh & (self.jstate == 0) & trig
            if js.any():
                self.buf[js] = NONE
                self.jstate[js] = 1
                self.grounded[js] = False
                self.tia[js] = 0.0
                self.yv[js] = JUMP1
                self.jtimer[js] = DT
        j1 = nh & (self.jstate == 1)
        if j1.any():
            stop = ~jump | (self.jtimer >= HOLD_MAX)
            if jup is not None:
                stop |= jup
            end = j1 & (self.jtimer >= HOLD_MIN) & stop
            self.jstate[end] = 2
            self.jtimer[end] = 0.0
            self.yv[j1] = np.where(self.djumped[j1], JUMP2, JUMP1)
            self.jtimer[j1] += DT
        trig = either(jdown, buffered(BUF_JUMP))
        if trig is not None:
            dj = nh & ~self.djumped & (self.jstate == 2) & trig
            if dj.any():
                self.buf[dj] = NONE
                self.dstate[dj & (self.dstate == 4) & ~self.parry] = 0
                self.jstate[dj] = 1
                self.yv[dj & self.grounded] = 0.0
                self.grounded[dj] = False
                self.djumped[dj] = True
                self.yv[dj] = JUMP2
                self.jtimer[dj] = DT
        # HandleLocked, HandleWalking
        g = self.grounded
        self.locked = np.where(nh, lock & g, self.locked)
        self.ducking = down & ~self.locked & g
        still = (down & g) | self.locked
        self.move = np.where(nh, np.where(still, np.float32(0.0), hm), self.move).astype(np.float32)

        # HandleFalling
        dashing = (self.dstate == 1) | (self.dstate == 2)
        fall = g | ~dashing
        if self.nograv.any():
            fall &= self.nograv != 1
            self.nograv = np.maximum(self.nograv - 1, 0).astype(np.int8)
        self.yv = np.where(fall, np.minimum(self.yv + G, np.float32(1.0)), self.yv).astype(np.float32)
        air = ~g
        any_air = air.any()
        if any_air:
            self.tia[air] += DT
            self.jstate[air & (self.jstate == 0) & (self.tia > COYOTE)] = 2

        # Move (the walls: x is clipped to them)
        self.x = np.clip(self.x + (self.move + self.dashv).astype(np.float64) * float(DT), self.wl, self.wr)
        self.feet = self.feet - MAXY * float(DT) * self.yv.astype(np.float64)
        fl = self.floor()
        if self.snapwait.any():
            snap = g & (self.snapwait == 0)            # the frame after landing keeps the landing height
            self.snapwait[g] = 0
        else:
            snap = g
        self.feet = np.where(snap, fl, self.feet)
        if any_air:
            land = air & (self.feet <= fl + LAND_SKIN) & (self.yv > 0)
            if land.any():
                self.snapwait[land] = 1
                self.grounded[land] = True
                self.djumped[land] = False
                self.jstate[land] = 0
                self.parry[land] = False
                self.yv[land] = 0.0
                self.tsgd[land] = 1000.0
                self.ex_air[land] = False

        # EX press (weapon manager, after the motor this frame): a card, on the ground or once per air time
        exb = buffered(BUF_SUPER)
        trig = either(sdown, exb)
        exs = None
        if trig is not None:
            exs = trig & (self.meter >= EX_COST - 1e-3) & (self.grounded | ~self.ex_air) & (self.ex_t < 0)
        if busy is not None:
            if exs is not None:
                exs &= ~busy
            for k, val in saved.items():
                getattr(self, k)[busy] = val
        if exs is not None and exs.any():
            dashing = (self.dstate == 1) | (self.dstate == 2)
            self.ex_t[exs] = 0
            self.ex_kb[exs] = (~((h == 0) & vnz) | dashing)[exs]
            self.meter[exs] -= EX_COST
            self.ex_air[exs & ~self.grounded] = True
            if exb is not None:
                self.buf[exs & exb] = NONE
            stop = exs & dashing
            self.dstate[stop] = 4
            self.dashv[stop] = 0.0
            self.dtimer[stop] = 0.0
            self.move[exs] = 0.0

    # ------------------------------------------------------------------ collider
    def box(self, down=None) -> np.ndarray:
        """(n, 4): centre x, centre y, w, h of the hurt box now (collider state from the frame before)."""
        n = len(self.x)
        return np.stack([self.x, self.feet + _B_OFF[self.bstate], np.full(n, WIDTH), _B_H[self.bstate]], -1)

    def step(self, a, a_prev, frames: int = FRAMES, boxes: bool = False):
        """Hold the buttons a ((7,) or (n, 7), the env's action heads) for `frames` frames after a_prev. With boxes,
        returns the hurt box after every frame (n, frames, 4)."""
        n = len(self.x)
        a = np.broadcast_to(np.asarray(a), (n, 7))
        a_prev = np.broadcast_to(np.asarray(a_prev), (n, 7))
        h = np.where(a[:, 0] == 1, -1.0, np.where(a[:, 0] == 2, 1.0, 0.0)).astype(np.float32)
        hm = (h * MOVE).astype(np.float32)
        down, vnz = a[:, 1] == 2, a[:, 1] > 0
        jump, dash, lock, sup = a[:, 2] > 0, a[:, 4] > 0, a[:, 6] > 0, a[:, 5] > 0
        pj, pd, ps = a_prev[:, 2] > 0, a_prev[:, 4] > 0, a_prev[:, 5] > 0
        rec = getattr(self, "_rec", None)
        out = []
        for f in range(frames):
            if f == 0:
                self.frame(h, hm, down, vnz, jump, lock, jump & ~pj, ~jump & pj, dash & ~pd, sup & ~ps)
            else:
                self.frame(h, hm, down, vnz, jump, lock)
            if rec is not None:                  # rollout: positions and collider states, boxes built at the end
                i = rec[3]
                rec[0][:, i], rec[1][:, i], rec[2][:, i] = self.x, self.feet, self.bstate
                if len(rec) > 4:                 # the roll: no damage while dashing from a duck (get_CanTakeDamage)
                    rec[4][:, i] = ((self.dstate == 1) | (self.dstate == 2)) & self.duckd
                rec[3] = i + 1
            elif boxes:
                out.append(self.box())
        return np.stack(out, 1) if boxes and rec is None else None


_NB = False


def _numba():
    """player_sim_nb if numba imports and PLAYER_SIM_NUMBA is not 0, else None (imported once)."""
    global _NB
    if _NB is False:
        _NB = None
        if os.environ.get("PLAYER_SIM_NUMBA", "1") != "0":
            try:
                from . import player_sim_nb as _NB
            except ImportError:
                _NB = None
    return _NB


class Tracker:
    """Follows the real player: after every env step, simulate the buttons that were sent, then take what the
    observation shows (position, grounded, dashing, double jump) as the truth; the vertical speed is re-estimated
    from the last step's fall when the simulation missed it."""

    def __init__(self):
        self.reset()

    def reset(self) -> None:
        self.sim = PlayerSim(1)
        self.a_prev = np.zeros(7, np.int64)      # the buttons of the last step sent
        self.a_prev2 = np.zeros(7, np.int64)
        self.started = False
        self.resyncs = 0
        self.n_obs = 0
        self.wide_l = self.wide_r = -999

    def observe(self, raw: np.ndarray) -> None:
        """The observation after the last step (whose buttons were given to sent())."""
        s = self.sim
        x, feet = float(raw[P.I_P_X]), float(raw[P.I_P_FEET_Y])
        grounded, dashing = raw[P.I_P_GROUNDED] > 0, raw[P.I_P_DASHING] > 0
        if self.started:
            f0 = float(s.feet[0])
            s.step(self.a_prev, self.a_prev2)
            err = feet - float(s.feet[0])
            if not grounded and not dashing and abs(err) > 1.5 and s.jstate[0] != 1:
                dy = feet - f0                       # free fall over the 4 frames: dy = -27 (4 y0 + 10 G)
                y0 = (-dy / (MAXY * float(DT)) - 10 * float(G)) / 4
                s.yv[0] = np.clip(y0 + 4 * float(G), -10, 1)
                self.resyncs += 1
        s.x[0], s.feet[0] = x, feet
        s.meter[0] = raw[P.I_P_SUPER]
        self.n_obs = getattr(self, "n_obs", 0) + 1
        if x > WALL + 1:
            self.wide_r = self.n_obs
        if x < -WALL - 1:
            self.wide_l = self.n_obs
        s.wr[0] = WALL_EARLY if self.n_obs - getattr(self, "wide_r", -999) < 30 else WALL
        s.wl[0] = -WALL_EARLY if self.n_obs - getattr(self, "wide_l", -999) < 30 else -WALL
        s.ducking[0] = raw[P.I_P_DUCKING] > 0
        bh = float(raw[P.PBOX0 + 3])
        if bh > 0:
            s.bstate[0] = {105: B_STAND, 75: B_AIR1, 50: B_AIR2}.get(int(round(bh)), B_DASH if dashing else B_DUCK)
        if grounded:
            d = feet - float(floor_y(x)[()])
            s.fshift[0] = d if d > 20 else 0.0      # the floor before stage 2 settles (-318 at a live start)
        if grounded and not s.grounded[0]:
            s.grounded[0], s.jstate[0], s.yv[0], s.parry[0], s.snapwait[0] = True, 0, 0.0, False, 0
        elif not grounded and s.grounded[0]:
            s.grounded[0] = False
            if s.jstate[0] == 0:
                s.jstate[0] = 2
        s.djumped[0] = raw[P.I_P_DJUMPED] > 0
        sim_dash = s.dstate[0] in (1, 2)
        if dashing and not sim_dash:
            s.dstate[0], s.dtimer[0], s.yv[0] = 2, np.float32(DASH_TIME / 2), 0.0
            s.ddir[0] = s.face[0]
            s.dashv[0] = DASH * s.face[0]
        elif not dashing and sim_dash:
            s.dstate[0] = 0 if grounded else 4
            s.dtimer[0], s.dashv[0] = 0.0, 0.0
        if raw[P.I_P_VULNERABLE] <= 0 and raw[P.I_P_HP] > 0 and not dashing:
            pass                                   # after a hit: knockback is not modelled, positions resync above
        self.started = True

    def sent(self, a) -> None:
        """The buttons pressed for the coming step."""
        self.a_prev2 = self.a_prev
        self.a_prev = np.asarray(a, np.int64).copy()

    def rollout(self, plans: np.ndarray) -> np.ndarray:
        """Plans (n, K, 7) from now -> the hurt box after every frame (n, K * FRAMES, 4). Compiled
        (player_sim_nb) when numba is installed, else rollout_np; the same numbers either way."""
        nb = _numba()
        if nb is None:
            return self.rollout_np(plans)
        return nb.rollout(nb.pack(self.sim), np.ascontiguousarray(plans, np.int64),
                          np.ascontiguousarray(self.a_prev, np.int64), FRAMES)

    def rollout_inv(self, plans: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """rollout, and after every frame whether she cannot be hurt (n, K * FRAMES): rolling (a duck dash)."""
        nb = _numba()
        if nb is None:
            return self.rollout_np(plans, with_inv=True)
        return nb.rollout_inv(nb.pack(self.sim), np.ascontiguousarray(plans, np.int64),
                              np.ascontiguousarray(self.a_prev, np.int64), FRAMES)

    def rollout_np(self, plans: np.ndarray, with_inv: bool = False):
        n, K = plans.shape[:2]
        sim = self.sim.copy(n)
        KF = K * FRAMES
        sim._rec = [np.empty((n, KF)), np.empty((n, KF)), np.empty((n, KF), np.int8), 0, np.zeros((n, KF), bool)]
        prev = np.repeat(self.a_prev[None], n, 0)
        for k in range(K):
            sim.step(plans[:, k], prev)
            prev = plans[:, k]
        x, feet, b = sim._rec[:3]
        out = np.stack([x, feet + _B_OFF[b], np.full((n, KF), WIDTH), _B_H[b]], -1)
        return (out, sim._rec[4]) if with_inv else out

    def box_now(self, raw: np.ndarray) -> np.ndarray:
        return np.array([raw[P.PBOX0], raw[P.PBOX0 + 1], raw[P.PBOX0 + 2], raw[P.PBOX0 + 3]], np.float64)
