"""Offline test: train_envs sends a game that is not in the Saltbaker fight there (CMD_ENTER, plugin >= 0.3.12),
leaves a game already in it alone, warns on another difficulty, and explains a refusal (DLC unavailable)."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from cuphead_rl import protocol as P  # noqa: E402
from cuphead_rl import train_envs  # noqa: E402
from cuphead_rl.client import BridgeError  # noqa: E402


def obs(scene=0, mode=1, boss_max=0.0):
    o = np.zeros(P.OBS_LEN, dtype=np.float32)
    o[P.I_SCENE], o[P.I_MODE], o[P.I_BOSS_HP_MAX] = scene, mode, boss_max
    return o


TITLE = obs()
SALT_REG = obs(P.SCENE_SALTBAKER, 1, 1500.0)
SALT_EXP = obs(P.SCENE_SALTBAKER, 2, 1500.0)
GOOPY = obs(P.SCENE_GOOPY, 1, 1200.0)


class StubClient:
    """What connect() uses of CupheadClient. `refuse`: how many enter_fight calls fail first."""
    made, refuse, first = [], 0, TITLE

    def __init__(self, port=0, transport="auto"):
        self.port, self.calls, self.closed = port, [], False
        StubClient.made.append(self)

    def observe(self):
        return StubClient.first

    def enter_fight(self, slot, mode):
        self.calls.append((slot, mode))
        if StubClient.refuse > 0:
            StubClient.refuse -= 1
            raise BridgeError("command 9 failed (status 1)")
        return obs(P.SCENE_SALTBAKER, mode, 1500.0)

    def close(self):
        self.closed = True


def test_enter_fight_helper():
    logs = []
    c = StubClient()
    assert train_envs.enter_fight(c, SALT_REG, True, True, 2, 1, "", logs.append) is SALT_REG
    assert c.calls == [] and logs == []
    said = set()
    for _ in range(3):  # another difficulty: left alone, warned once
        assert train_envs.enter_fight(c, SALT_EXP, True, True, 2, 1, " (port 7)", logs.append, said) is SALT_EXP
    assert c.calls == [] and len(logs) == 1 and "Expert" in logs[0] and "port 7" in logs[0], logs
    o = train_envs.enter_fight(c, TITLE, True, True, 1, 2, "", logs.append)
    assert c.calls == [(1, 2)] and int(o[P.I_MODE]) == 2 and train_envs.in_fight(o, True)
    assert train_envs.enter_fight(c, TITLE, True, False, 2, 1, "", logs.append) is None   # --no-enter
    assert train_envs.enter_fight(c, TITLE, False, True, 2, 1, "", logs.append) is None   # Goopy: never sent
    assert train_envs.enter_fight(c, GOOPY, False, True, 2, 1, "", logs.append) is GOOPY
    assert train_envs.enter_fight(c, GOOPY, True, False, 2, 1, "", logs.append) is None   # Goopy is not Saltbaker
    StubClient.refuse = 1
    try:
        train_envs.enter_fight(c, TITLE, True, True, 2, 1, "", logs.append)
        raise AssertionError("no EnterRefused")
    except train_envs.EnterRefused as e:
        assert "Steam" in str(e) and "0.3.12" in str(e)
    print("ok enter_fight: in fight -> untouched, other difficulty -> one warning, title -> sent in, refusal explained")


def test_connect():
    real = train_envs.CupheadClient, train_envs._build, train_envs.time.sleep
    train_envs.CupheadClient = StubClient
    train_envs._build = lambda a, client, port, tag, log: ("env", client)
    sleeps = []
    train_envs.time.sleep = sleeps.append
    o = dict(salt=True, transport="auto", enter_slot=2, enter_mode=1)
    try:
        StubClient.made, StubClient.refuse, StubClient.first = [], 0, TITLE
        env, client = train_envs.connect(o, 50556, wait=False, tag="p50556", log=lambda m: None)
        assert env == "env" and client.calls == [(2, 1)] and not client.closed

        StubClient.made, StubClient.refuse = [], 1   # refused, no waiting: exits with the hint
        try:
            train_envs.connect(o, 50556, wait=False, log=lambda m: None)
            raise AssertionError("no SystemExit")
        except SystemExit as e:
            assert "Steam" in str(e)
        assert StubClient.made[0].closed

        StubClient.made, StubClient.refuse = [], 2   # refused twice, then the restarted game goes in
        logs = []
        env, client = train_envs.connect(o, 50556, wait=True, log=logs.append)
        assert len(StubClient.made) == 3 and client is StubClient.made[2] and sleeps == [10, 10]
        assert sum("would not enter" in m for m in logs) == 1, logs   # said once, not every 10 s

        StubClient.made, StubClient.first = [], TITLE   # --no-enter: not sent, exits as before
        try:
            train_envs.connect(dict(o, no_enter=True), 50555, wait=False, log=lambda m: None)
            raise AssertionError("no SystemExit")
        except SystemExit as e:
            assert "enter the fight" in str(e)
        assert StubClient.made[0].calls == []
    finally:
        train_envs.CupheadClient, train_envs._build, train_envs.time.sleep = real
        StubClient.first = TITLE
    print("ok connect: enters from the title, explains a refusal, waits for a restarted game, --no-enter honoured")


if __name__ == "__main__":
    test_enter_fight_helper()
    test_connect()
