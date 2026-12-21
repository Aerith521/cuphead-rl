"""player_sim's rollout compiled with numba: the same frame rules, one plan at a time in scalar code.

Bit for bit the same boxes as PlayerSim.step / Tracker.rollout in numpy (scripts/player_sim_nb_check.py): every
float32 field stays float32 and every constant is rounded as NumPy 2 rounds a Python float next to a float32 array
(to float32), every float64 one (x, feet, the floor) stays float64. Tracker.rollout uses this when numba imports
(set PLAYER_SIM_NUMBA=0 to use the numpy code); the compiled code is cached next to this file.
"""
from __future__ import annotations

import numpy as np
from numba import njit

from . import player_sim as S

F32 = np.float32
DT32 = S.DT
DTD = float(S.DT)                     # float(DT): the float64 value of the float32 step
C_FALL = S.MAXY * float(S.DT)         # MAXY * float(DT), as Python computes it first
G32 = S.G
HOLD_MIN32, HOLD_MAX32 = F32(S.HOLD_MIN), F32(S.HOLD_MAX)
JUMP1_32, JUMP2_32 = F32(S.JUMP1), F32(S.JUMP2)
DASH32, DASH_TIME32 = F32(S.DASH), F32(S.DASH_TIME)
GDCD32, PCD32 = F32(S.GROUND_DASH_CD), F32(S.PARRY_CD)
BUFFER32, COYOTE32 = F32(S.BUFFER), F32(S.COYOTE)
MOVE32, KB32 = F32(S.MOVE), F32(S.EX_KNOCKBACK)
EXMIN32, EXCOST32 = F32(S.EX_COST - 1e-3), F32(S.EX_COST)
TSGD_LAND32 = F32(1000.0)
FLOOR, SLOPE, SLOPE_L, SLOPE_R, LAND_SKIN = S.FLOOR, S.SLOPE, S.SLOPE_L, S.SLOPE_R, S.LAND_SKIN
EX_FREEZE, EX_KB_END = S.EX_FREEZE, S.EX_KB_END
NONE, BUF_JUMP, BUF_DASH, BUF_SUPER = S.NONE, S.BUF_JUMP, S.BUF_DASH, S.BUF_SUPER
B_STAND, B_DUCK, B_DASH, B_AIR1, B_AIR2 = S.B_STAND, S.B_DUCK, S.B_DASH, S.B_AIR1, S.B_AIR2
B_OFF, B_H, WIDTH = S._B_OFF.astype(np.float64), S._B_H.astype(np.float64), float(S.WIDTH)
FIELDS = list(S._FIELDS)


@njit(cache=True)
def rollout(s0, plans, a_prev, frames):
    """s0: the state of one sim, fields in player_sim._FIELDS order as float64; plans (n, K, 7) int64; a_prev (7,)
    int64 -> the hurt box after every frame (n, K * frames, 4)."""
    n, K = plans.shape[0], plans.shape[1]
    out = np.empty((n, K * frames, 4))
    inv = np.zeros((n, K * frames), np.bool_)
    _rollout(s0, plans, a_prev, frames, out, inv)
    return out


@njit(cache=True)
def rollout_inv(s0, plans, a_prev, frames):
    """rollout, and after every frame whether she cannot be hurt (n, K * frames): Ms. Chalice's duck dash (the roll,
    LevelPlayerController.get_CanTakeDamage: Dashing and ChaliceDuckDashed)."""
    n, K = plans.shape[0], plans.shape[1]
    out = np.empty((n, K * frames, 4))
    inv = np.zeros((n, K * frames), np.bool_)
    _rollout(s0, plans, a_prev, frames, out, inv)
    return out, inv


@njit(cache=True)
def _rollout(s0, plans, a_prev, frames, out, inv):
    n, K = plans.shape[0], plans.shape[1]
    z32 = F32(0.0)
    one32 = F32(1.0)
    for p in range(n):
        x = s0[0]
        feet = s0[1]
        yv = F32(s0[2])
        grounded = s0[3] != 0.0
        jstate = int(s0[4])
        jtimer = F32(s0[5])
        tia = F32(s0[6])
        djumped = s0[7] != 0.0
        dstate = int(s0[8])
        dtimer = F32(s0[9])
        ddir = F32(s0[10])
        gdash = s0[11] != 0.0
        tsgd = F32(s0[12])
        pcool = s0[13] != 0.0
        pcool_t = F32(s0[14])
        duckd = s0[15] != 0.0
        buf = int(s0[16])
        tbuf = F32(s0[17])
        face = F32(s0[18])
        locked = s0[19] != 0.0
        move = F32(s0[20])
        dashv = F32(s0[21])
        parry = s0[22] != 0.0
        ex_t = int(s0[23])
        ex_kb = s0[24] != 0.0
        ex_air = s0[25] != 0.0
        meter = F32(s0[26])
        nograv = int(s0[27])
        fshift = s0[28]                       # float32 field, added to the float64 floor
        snapwait = int(s0[29])
        ducking = s0[30] != 0.0
        bstate = int(s0[31])
        wl = s0[32]
        wr = s0[33]
        pa0, pa1, pa2, pa4, pa5 = a_prev[0], a_prev[1], a_prev[2], a_prev[4], a_prev[5]
        i = 0
        for k in range(K):
            a0, a1, a2, a4, a5, a6 = plans[p, k, 0], plans[p, k, 1], plans[p, k, 2], plans[p, k, 4], plans[p, k, 5], plans[p, k, 6]
            h = F32(-1.0) if a0 == 1 else (F32(1.0) if a0 == 2 else z32)
            hm = F32(h * MOVE32)
            down = a1 == 2
            vnz = a1 > 0
            jump = a2 > 0
            dash = a4 > 0
            lock = a6 > 0
            sup = a5 > 0
            pj, pd, ps = pa2 > 0, pa4 > 0, pa5 > 0
            for f in range(frames):
                first = f == 0
                jdown = first and jump and not pj
                jup = first and (not jump) and pj
                ddown = first and dash and not pd
                sdown = first and sup and not ps
                st = dstate
                two = st == 1 or st == 2
                # collider state from the previous frame
                if two:
                    bstate = B_DASH
                elif not grounded:
                    bstate = B_AIR2 if djumped else B_AIR1
                elif ducking:
                    bstate = B_DUCK
                else:
                    bstate = B_STAND
                busy = False
                if ex_t >= 0:
                    ex_t += 1
                    frozen = ex_t <= EX_FREEZE
                    kb = ex_t > EX_FREEZE and ex_t <= EX_KB_END
                    if ex_t > EX_KB_END:
                        ex_t = -1
                        yv = z32
                        nograv = 2
                        jstate = 0 if grounded else 2
                    busy = frozen or kb
                    if kb:
                        if jdown:
                            buf = BUF_JUMP
                            tbuf = z32
                        elif ddown:
                            buf = BUF_DASH
                            tbuf = z32
                        elif sdown:
                            buf = BUF_SUPER
                            tbuf = z32
                        tbuf = F32(tbuf + DT32)
                        vx = F32(-face * KB32) if ex_kb else z32
                        x = x + np.float64(F32(vx * DT32))
                        if x < wl:
                            x = wl
                        if x > wr:
                            x = wr
                if not busy:
                    d1, d4 = st == 1, st == 4
                    # HandleLooking
                    if h != z32:
                        face = h
                    # HandleInput
                    tbuf = F32(tbuf + DT32)
                    tsgd = F32(tsgd + DT32)
                    if two and jdown:
                        buf = BUF_JUMP
                        tbuf = z32
                    # HandleDash
                    start = False
                    if st == 0 and (ddown or (buf == BUF_DASH and tbuf < BUFFER32)) and not (grounded and tsgd <= GDCD32):
                        start = True
                        duck_now = down and (not locked) and grounded
                        buf = NONE
                        dstate = 1
                        ddir = face
                        gdash = grounded
                        duckd = duck_now
                        if jstate == 1:
                            jstate = 2
                        move = z32
                    if d1:
                        dstate = 2
                        if (not duckd) and (not pcool):
                            parry = True
                            pcool = True
                    if two:
                        dashv = F32(DASH32 * ddir)
                        dtimer = F32(dtimer + DT32)
                        yv = z32
                        if dtimer >= DASH_TIME32:
                            dstate = 4
                            dtimer = z32
                            dashv = z32
                    if d4:
                        if grounded:
                            dstate = 0
                            if gdash:
                                tsgd = z32
                            pcool = False
                            pcool_t = z32
                        else:
                            gdash = False
                        duckd = False
                        if not pcool:
                            dstate = 0
                        else:
                            pcool_t = F32(pcool_t + DT32)
                            if pcool_t >= PCD32:
                                pcool = False
                                pcool_t = z32
                    nh = not (start or two)
                    # HandleJumping
                    if nh and jstate == 0 and (jdown or (buf == BUF_JUMP and tbuf < BUFFER32)):
                        buf = NONE
                        jstate = 1
                        grounded = False
                        tia = z32
                        yv = JUMP1_32
                        jtimer = DT32
                    if nh and jstate == 1:
                        stop = (not jump) or jtimer >= HOLD_MAX32 or jup
                        if jtimer >= HOLD_MIN32 and stop:
                            jstate = 2
                            jtimer = z32
                        yv = JUMP2_32 if djumped else JUMP1_32
                        jtimer = F32(jtimer + DT32)
                    if nh and (not djumped) and jstate == 2 and (jdown or (buf == BUF_JUMP and tbuf < BUFFER32)):
                        buf = NONE
                        if dstate == 4 and not parry:
                            dstate = 0
                        jstate = 1
                        if grounded:
                            yv = z32
                        grounded = False
                        djumped = True
                        yv = JUMP2_32
                        jtimer = DT32
                    # HandleLocked, HandleWalking
                    g = grounded
                    if nh:
                        locked = lock and g
                    ducking = down and (not locked) and g
                    still = (down and g) or locked
                    if nh:
                        move = z32 if still else hm
                    # HandleFalling
                    dashing = dstate == 1 or dstate == 2
                    fall = g or not dashing
                    if nograv == 1:
                        fall = False
                    if nograv > 0:
                        nograv -= 1
                    if fall:
                        t = F32(yv + G32)
                        yv = one32 if t > one32 else t
                    air = not g
                    if air:
                        tia = F32(tia + DT32)
                        if jstate == 0 and tia > COYOTE32:
                            jstate = 2
                    # Move
                    x = x + np.float64(F32(move + dashv)) * DTD
                    if x < wl:
                        x = wl
                    if x > wr:
                        x = wr
                    feet = feet - C_FALL * np.float64(yv)
                    fl = FLOOR + SLOPE * (max(0.0, SLOPE_L - x) + max(0.0, x - SLOPE_R)) + fshift
                    snap = g and snapwait == 0
                    if g:
                        snapwait = 0
                    if snap:
                        feet = fl
                    if air and feet <= fl + LAND_SKIN and yv > z32:
                        snapwait = 1
                        grounded = True
                        djumped = False
                        jstate = 0
                        parry = False
                        yv = z32
                        tsgd = TSGD_LAND32
                        ex_air = False
                    # EX press (after the motor)
                    exb = buf == BUF_SUPER and tbuf < BUFFER32
                    if (sdown or exb) and meter >= EXMIN32 and (grounded or not ex_air) and ex_t < 0:
                        dashing = dstate == 1 or dstate == 2
                        ex_t = 0
                        ex_kb = (not (h == z32 and vnz)) or dashing
                        meter = F32(meter - EXCOST32)
                        if not grounded:
                            ex_air = True
                        if exb:
                            buf = NONE
                        if dashing:
                            dstate = 4
                            dashv = z32
                            dtimer = z32
                        move = z32
                out[p, i, 0] = x
                out[p, i, 1] = feet + B_OFF[bstate]
                out[p, i, 2] = WIDTH
                out[p, i, 3] = B_H[bstate]
                inv[p, i] = (dstate == 1 or dstate == 2) and duckd
                i += 1
            pa0, pa1, pa2, pa4, pa5 = a0, a1, a2, a4, a5


def pack(sim) -> np.ndarray:
    """Entry 0 of a PlayerSim as the float64 state rollout() takes."""
    return np.array([float(getattr(sim, k)[0]) for k in FIELDS], np.float64)
