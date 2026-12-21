"""Offline test: a fake bridge speaks the wire protocol (TCP and shared memory); the real env talks to it."""
import mmap
import socket
import struct
import threading
import time

import numpy as np

from cuphead_rl import CupheadGoopyEnv
from cuphead_rl import protocol as P

_I32 = struct.Struct("<i")


class FakeBridge:
    def __init__(self, srv: socket.socket, port: int):
        self.srv, self.port = srv, port
        self.log = []
        self.boss_hp, self.p_hp, self.frame = 1200.0, 3.0, 0
        self.mm = None

    def respond(self, cmd, a0, a1):
        self.log.append((cmd, a0, a1))
        if cmd == P.CMD_RESET:
            self.boss_hp, self.p_hp, self.frame = 1200.0, 3.0, 0
        elif cmd in (P.CMD_STEP, P.CMD_HUMAN_STEP):
            if cmd == P.CMD_HUMAN_STEP:
                a0 = P.A_RIGHT | P.A_SHOOT | P.A_LOCK  # what the "person" holds
            self.frame += a1
            if a0 & P.A_SHOOT:
                self.boss_hp -= 30.0
            if self.frame % 40 == 0:
                self.p_hp -= 1.0
        o = np.zeros(P.OBS_LEN, dtype="<f4")
        o[P.I_FRAME] = self.frame
        o[P.I_STARTED] = 1
        o[P.I_BOSS_HP], o[P.I_BOSS_HP_MAX] = self.boss_hp, 1200
        o[P.I_P_HP] = self.p_hp
        o[P.I_DEAD] = 1.0 if self.p_hp <= 0 else 0.0
        o[P.I_ENDING] = 1.0 if (self.p_hp <= 0 or self.boss_hp <= 0) else 0.0
        o[P.I_N_HAZ] = 2
        o[P.HEADER:P.HEADER + 12] = [100, -100, 50, 80, 1, 0, -50, 0, 20, 20, 3, 1]
        if cmd == P.CMD_HUMAN_STEP:
            o = np.append(o, np.float32(a0)).astype("<f4")
        return o

    def run(self):
        conn, _ = self.srv.accept()
        while True:  # TCP phase
            data = b""
            while len(data) < 16:
                chunk = conn.recv(16 - len(data))
                if not chunk:
                    return
                data += chunk
            cmd, a0, a1, _ = struct.unpack("<iiif", data)
            if cmd == P.CMD_USE_SHM:
                self.mm = mmap.mmap(-1, P.SHM_SIZE, tagname=f"CupheadRL_{self.port}")
                _I32.pack_into(self.mm, 0, P.SHM_MAGIC)
                last = _I32.unpack_from(self.mm, P.SHM_OFF_REQSEQ)[0]
                o = self.respond(cmd, a0, a1)
                conn.sendall(struct.pack("<ii", 0, len(o)) + o.tobytes())
                break
            o = self.respond(cmd, a0, a1)
            conn.sendall(struct.pack("<ii", 0, len(o)) + o.tobytes())
            if cmd == P.CMD_RELEASE:
                conn.close()
                return
        mm = self.mm
        while True:  # shared-memory phase
            while _I32.unpack_from(mm, P.SHM_OFF_REQSEQ)[0] == last:
                time.sleep(0)
            last = _I32.unpack_from(mm, P.SHM_OFF_REQSEQ)[0]
            cmd, a0, a1, _ = struct.unpack_from("<iiif", mm, P.SHM_OFF_REQ)
            o = self.respond(cmd, a0, a1)
            struct.pack_into("<ii", mm, P.SHM_OFF_RESP, 0, len(o))
            mm[P.SHM_OFF_RESP + 8:P.SHM_OFF_RESP + 8 + 4 * len(o)] = o.tobytes()
            _I32.pack_into(mm, P.SHM_OFF_RESPSEQ, last)
            if cmd == P.CMD_RELEASE:
                conn.close()
                return


def run_episode(transport):
    srv = socket.socket()
    srv.bind(("127.0.0.1", 0))
    srv.listen(1)
    port = srv.getsockname()[1]
    fake = FakeBridge(srv, port)
    th = threading.Thread(target=fake.run, daemon=True)
    th.start()

    env = CupheadGoopyEnv(port=port, frame_skip=4, transport=transport)
    assert env.client.transport == ("tcp" if transport == "tcp" else "shm"), env.client.transport
    obs, info = env.reset()
    assert obs.shape == env.observation_space.shape and obs.dtype == np.float32
    total, steps, done = 0.0, 0, False
    while not done:
        obs, r, term, trunc, info = env.step(np.array([2, 0, 0, 1, 0, 0]))  # right + shoot
        assert np.isfinite(obs).all()
        total += r
        steps += 1
        done = term or trunc
    env.close()
    th.join(timeout=5)

    # 30 steps of shooting = 900 dmg (+7.5); 3 hits at frames 40/80/120 (-6) -> death at step 30
    assert term and info["player_hp"] == 0 and steps == 30
    assert abs(total - 1.5) < 1e-4, total
    cmds = [c for c, _, _ in fake.log]
    assert cmds[-1] == P.CMD_RELEASE and P.CMD_CONFIG in cmds and P.CMD_RESET in cmds
    assert (P.CMD_STEP, P.A_RIGHT | P.A_SHOOT, 4) in fake.log
    print(f"ok [{env.client.transport}]: {steps} steps, return {total:.3f}")


def run_human(transport):
    srv = socket.socket()
    srv.bind(("127.0.0.1", 0))
    srv.listen(1)
    port = srv.getsockname()[1]
    fake = FakeBridge(srv, port)
    th = threading.Thread(target=fake.run, daemon=True)
    th.start()
    env = CupheadGoopyEnv(port=port, frame_skip=4, transport=transport)
    env.reset()
    steps, done, total = 0, False, 0.0
    while not done:
        obs, r, term, trunc, info = env.step_human()
        assert obs.shape == env.observation_space.shape
        assert list(info["action"]) == [2, 0, 0, 1, 0, 0], info["action"]
        assert info["mask"] == P.A_RIGHT | P.A_SHOOT | P.A_LOCK
        total += r
        steps += 1
        done = term or trunc
    env.close()
    th.join(timeout=5)
    assert steps == 30 and abs(total - 1.5) < 1e-4, (steps, total)
    print(f"ok human [{env.client.transport}]: {steps} steps recorded")


if __name__ == "__main__":
    run_episode("tcp")
    run_episode("auto")
    run_human("tcp")
    run_human("auto")
