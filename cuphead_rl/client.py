"""Client for the Cuphead RL Bridge plugin.

Connects over TCP, then (transport="auto"/"shm") switches the hot path to Windows named shared
memory: on this machine a loopback TCP round trip costs ~2 ms, the shared-memory handshake
costs microseconds. TCP stays open so the plugin notices when the client goes away.
"""
from __future__ import annotations

import ctypes
import mmap
import socket
import struct
import time

import numpy as np

from . import protocol as P

_REQ = struct.Struct("<iiif")
_RESP_HEAD = struct.Struct("<ii")
_I32 = struct.Struct("<i")


class BridgeError(RuntimeError):
    pass


def pad_v03(o: np.ndarray) -> np.ndarray:
    """An observation from an older plugin padded to today's length with zeros, which everything reading
    the missing parts treats as missing: 0.3.1-0.3.5 (220 floats) have no player box and hazard ids,
    0.3.6 (240) no turret damage."""
    if len(o) in P.OLD_LENS:
        return np.concatenate([o, np.zeros(P.OBS_LEN - len(o), o.dtype)])
    return o


class CupheadClient:
    """Talks to one running game. Every call returns the raw observation (float32[OBS_LEN])."""

    def __init__(self, host: str = "127.0.0.1", port: int = P.DEFAULT_PORT, timeout: float = 120.0,
                 transport: str = "auto"):
        if transport not in ("auto", "shm", "tcp"):
            raise ValueError(transport)
        self.timeout = timeout
        self.port = port
        self.sock = socket.create_connection((host, port), timeout=timeout)
        self.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self._buf = bytearray(4 * P.OBS_LEN)
        self._shm: mmap.mmap | None = None
        self._req_seq = self._resp_seq = None
        self._seq = 0
        if transport != "tcp":
            try:
                self._request(P.CMD_USE_SHM)
            except BridgeError:
                if transport == "shm":
                    raise
            else:
                mm = mmap.mmap(-1, P.SHM_SIZE, tagname=f"CupheadRL_{port}")
                if _I32.unpack_from(mm, 0)[0] != P.SHM_MAGIC:
                    mm.close()
                    raise BridgeError("shared memory mapping has no bridge header")
                # The sequence counters must be read and written with single 4-byte accesses:
                # struct.pack_into zero-fills its target before writing, and the plugin once saw
                # that 0 as a new request and ran a step twice.
                self._req_seq = ctypes.c_int32.from_buffer(mm, P.SHM_OFF_REQSEQ)
                self._resp_seq = ctypes.c_int32.from_buffer(mm, P.SHM_OFF_RESPSEQ)
                self._seq = self._req_seq.value
                self._shm = mm
        self.transport = "shm" if self._shm is not None else "tcp"

    # ------------------------------------------------------------- transport
    def _recv_exact(self, n: int) -> memoryview:
        view = memoryview(self._buf)[:n] if n <= len(self._buf) else memoryview(bytearray(n))
        got = 0
        while got < n:
            r = self.sock.recv_into(view[got:], n - got)
            if r == 0:
                raise BridgeError("game closed the connection")
            got += r
        return view

    def _request_tcp(self, cmd, a0, a1, f):
        self.sock.sendall(_REQ.pack(cmd, a0, a1, f))
        status, n = _RESP_HEAD.unpack(bytes(self._recv_exact(8)))
        return status, np.frombuffer(self._recv_exact(4 * n), dtype="<f4").copy()

    def _request_shm(self, cmd, a0, a1, f):
        mm = self._shm
        self._seq = (self._seq + 1) & 0x7FFFFFFF
        seq = self._seq
        _REQ.pack_into(mm, P.SHM_OFF_REQ, cmd, a0, a1, f)
        self._req_seq.value = seq  # publish after the request body, one aligned store
        resp_seq = self._resp_seq
        spins = 0
        t0 = None
        while resp_seq.value != seq:
            spins += 1
            if spins > 3000:  # the game is busy for a while (many frames, a reset): stop hogging the core
                time.sleep(0)
                if spins % 1024 == 0:
                    now = time.perf_counter()
                    t0 = t0 or now
                    if not self._peer_alive():
                        raise BridgeError("the game closed the connection (game exited?)")
                    if now - t0 > self.timeout:
                        raise BridgeError(f"no reply to command {cmd} within {self.timeout:.0f}s")
        status, n = _RESP_HEAD.unpack_from(mm, P.SHM_OFF_RESP)
        return status, np.frombuffer(mm, dtype="<f4", count=n, offset=P.SHM_OFF_RESP + 8).copy()

    def _peer_alive(self) -> bool:
        """The TCP connection stays open while on shared memory; it closes when the game exits."""
        self.sock.setblocking(False)
        try:
            return self.sock.recv(1, socket.MSG_PEEK) != b""
        except (BlockingIOError, InterruptedError):
            return True
        except OSError:
            return False
        finally:
            self.sock.settimeout(self.timeout)

    def _request(self, cmd: int, a0: int = 0, a1: int = 0, f: float = 0.0) -> np.ndarray:
        if self._shm is not None:
            status, obs = self._request_shm(cmd, a0, a1, f)
        else:
            status, obs = self._request_tcp(cmd, a0, a1, f)
        if status != P.STATUS_OK:
            raise BridgeError(f"command {cmd} failed (status {status}); see the game's BepInEx log "
                              f"(BepInEx_instances/{getattr(self, 'port', '<port>')}/LogOutput.log, or BepInEx/LogOutput.log*)")
        if cmd != P.CMD_HUMAN_STEP:
            obs = pad_v03(obs)
        return obs

    # ------------------------------------------------------------- commands
    def step(self, action_mask: int, frames: int = 4) -> np.ndarray:
        return self._request(P.CMD_STEP, int(action_mask), int(frames))

    def human_step(self, frames: int = 4) -> tuple[np.ndarray, int]:
        """Lets the person at the keyboard/gamepad play `frames` frames (plugin >= 0.2.4).
        Returns (observation, action mask they used: buttons pressed on any frame, last direction)."""
        o = self._request(P.CMD_HUMAN_STEP, 0, int(frames))
        if len(o) - 1 not in (P.OBS_LEN,) + P.OLD_LENS:
            raise BridgeError("the plugin does not support HUMAN_STEP (needs plugin 0.3.1+)")
        return pad_v03(o[:-1]), int(o[-1])

    def reset(self, stage: int = 0, hp: int = 0, settle: float = 0.0, live: bool = False) -> np.ndarray:
        """Reloads the current boss fight (Goopy if the game has not shown one yet).
        Plugin >= 0.3: stage k starts at the k-th named boss stage (0 = the normal start; the player is
        invincible while the game skips ahead), hp > 0 overrides the player's starting HP, settle = seconds
        each stage transition may play out before the next skip (0 = plugin default, 10 s).
        live (plugin >= 0.3.11; older plugins misread it): no settle after the last skip, the reset ends the
        moment stage k begins, so the player plays its opening (Saltbaker: the floor collapsing in stage 4)."""
        if not 0 <= int(stage) <= 0xFF:
            raise ValueError(f"stage must be 0..255, got {stage}")
        return self._request(P.CMD_RESET, int(stage) | (0x100 if live else 0), int(hp), float(settle))

    def enter_fight(self, slot: int = 2, mode: int = 1) -> np.ndarray:
        """Plugin >= 0.3.12: from the title screen / slot select / map straight into the Saltbaker fight, as if
        save slot `slot` (0-2) had been picked and the fight entered on difficulty `mode` (0 Simple, 1 Regular,
        2 Expert). Returns the first observation of the running fight. Fails (BridgeError) when the game
        reports the DLC as unavailable, i.e. Steam is not running. Already in the fight: returns at once."""
        return self._request(P.CMD_ENTER, int(slot), int(mode))

    def configure(self, render: bool = True, mute: bool = True, fps_cap: int = 0, speed: float = 1.0,
                  hide_ui: bool = False, boxes: bool = False, reset_speed: int = 1,
                  legacy_reader: bool = False, chaser_s4: bool = False) -> np.ndarray:
        """speed: game seconds per real second allowed (each frame stays 1/60 s of game time); 1 is the
        default and measured fastest. hide_ui: also disable UI canvases while render is off.
        boxes: draw what the policy observes over the game (plugin >= 0.3.3; F10 in the game toggles it).
        reset_speed k > 1: each frame of a RESET advances k/60 s of game time, so reload, intro and stage
        skips take k times fewer frames (plugin >= 0.3.4; older plugins ignore it). Steps stay 1/60 s per frame.
        legacy_reader: build observations the v0.3.4 way (plugin >= 0.3.5), only to check that the faster
        reader gives the same numbers (scripts/check_state_reader.py).
        chaser_s4: in Saltbaker's last stage the plugin switches to the save slot's secondary weapon (slot 2:
        Chaser) with the game's own SwitchWeapon (plugin >= 0.3.13; older plugins ignore it and keep Crackshot:
        check the game's log for "[weapon] last stage")."""
        flags = (1 if render else 0) | (2 if mute else 0) | (4 if hide_ui else 0) | (8 if boxes else 0)
        k = int(reset_speed)
        if not 1 <= k <= 10:
            raise ValueError(f"reset_speed must be 1..10, got {reset_speed}")
        if k > 1:
            flags |= k << 8
        if legacy_reader:
            flags |= 16
        if chaser_s4:
            flags |= 32
        return self._request(P.CMD_CONFIG, flags, fps_cap, float(speed))

    def observe(self) -> np.ndarray:
        return self._request(P.CMD_OBSERVE)

    def dump_colliders(self) -> np.ndarray:
        return self._request(P.CMD_DUMP)

    def dump_audit(self, tag: int) -> np.ndarray:
        """Plugin >= 0.3.7: full scene audit into BepInEx/LogOutput.log, marked "[audit tag]" (tag > 0)."""
        return self._request(P.CMD_DUMP, int(tag))

    def close(self) -> None:
        try:
            self._request(P.CMD_RELEASE)
        except (OSError, BridgeError):
            pass
        if self._shm is not None:
            self._req_seq = self._resp_seq = None  # release the buffer exports before closing
            try:
                self._shm.close()
            except BufferError:  # a traceback still references a view; the GC will unmap it
                pass
            self._shm = None
        self.sock.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def describe(obs: np.ndarray) -> str:
    """One-line human-readable summary of a raw observation."""
    o = obs
    return (
        f"frame={o[P.I_FRAME]:.0f} t={o[P.I_LEVEL_TIME]:.2f} started={o[P.I_STARTED]:.0f} "
        f"ending={o[P.I_ENDING]:.0f} won={o[P.I_WON]:.0f} dead={o[P.I_DEAD]:.0f} | "
        f"boss hp={o[P.I_BOSS_HP]:.0f}/{o[P.I_BOSS_HP_MAX]:.0f} phase={o[P.I_BOSS_PHASE]:.0f} "
        f"state={o[P.I_BOSS_STATE]:.0f} pos=({o[P.I_BOSS_X]:.0f},{o[P.I_BOSS_Y]:.0f}) | "
        f"P1 hp={o[P.I_P_HP]:.0f} super={o[P.I_P_SUPER]:.1f} pos=({o[P.I_P_X]:.0f},{o[P.I_P_Y]:.0f}) "
        f"gnd={o[P.I_P_GROUNDED]:.0f} dash={o[P.I_P_DASHING]:.0f} duck={o[P.I_P_DUCKING]:.0f} "
        f"vuln={o[P.I_P_VULNERABLE]:.0f} | haz={o[P.I_N_HAZ]:.0f} gspeed={o[P.I_GLOBAL_SPEED]:.2f}"
        + (
            f" | stage {o[P.I_STAGE_ORD]:.0f}/{o[P.I_N_STAGES]:.0f} (name {o[P.I_STAGE_NAME]:.0f} idx {o[P.I_STAGE_INDEX]:.0f})"
            f" scene={o[P.I_SCENE]:.0f} mode={o[P.I_MODE]:.0f} chalice={o[P.I_P_CHALICE]:.0f}"
            f" djump={o[P.I_P_DJUMPED]:.0f} roll={o[P.I_P_ROLLING]:.0f} hpmax={o[P.I_P_HP_MAX]:.0f}"
            f" solids={o[P.I_N_SOLID]:.0f} targets={o[P.I_N_TARGET]:.0f}"
            + (" SKIP-FAILED" if o[P.I_SKIP_FAILED] > 0 else "")
            if len(o) >= P.OBS_LEN_V03 else ""
        )
    )
