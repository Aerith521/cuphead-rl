"""Several games played side by side for one learner (train_ppo --ports): one worker process per game.

Each worker owns one game's env (built by a picklable factory, e.g. train_envs.connect) and answers
commands over a pipe; the learner (ppo.train) sends each game its next action as soon as that game's
last step comes back, so the games never wait for each other (a game in a 0.3-0.6 s reset holds up
nobody). Each worker and its game are pinned to their own CPU block (cuphead_rl/affinity.py).

Messages from a worker:
    ("spaces", observation_space, action_space)   once, after the first connect
    ("reset", obs, info)                           answer to ("reset", curriculum kwargs)
    ("step", obs, r, term, trunc, info)            answer to ("step", action); info["episode_result"] at the end
                                                   of an episode; no automatic reset
    ("lost", reason)                               the game went away during a command; the worker now waits
    ("back", None)                                 ... and has reconnected; it needs a ("reset", kwargs)
    ("error", traceback)                           anything else: the worker has stopped
"""
from __future__ import annotations

import multiprocessing as mp
import sys
import time
import traceback
from multiprocessing.connection import wait as _wait


def _worker(conn, factory, port: int, mask: int | None) -> None:
    from .client import BridgeError
    env = None

    def connect():
        e = factory()
        if mask:
            from .affinity import pin_pair
            pin_pair(port, mask, log=lambda m: print(m, flush=True))
            torch = sys.modules.get("torch")
            if torch is not None:
                # a CPU shield in this worker: torch would start one thread per core of the machine on the few
                # CPUs this game and worker are pinned to (4 logical CPUs each with 8 games: 1 thread; 2 were no faster, 2026-12-15)
                torch.set_num_threads(max(1, bin(mask).count("1") // 4))
        return e

    try:
        env = connect()
        conn.send(("spaces", env.observation_space, env.action_space))
        while True:
            cmd, arg = conn.recv()
            if cmd == "close":
                break
            reply = None
            try:  # only the game's errors here; a broken pipe to the learner ends the worker below
                if cmd == "reset":
                    if arg:
                        env.set_curriculum(**arg)
                    obs, info = env.reset()
                    reply = ("reset", obs, info)
                elif cmd == "step":
                    obs, r, term, trunc, info = env.step(arg)
                    if term or trunc:
                        info = dict(info)
                        info["episode_result"] = getattr(env, "episode_result", None)
                    reply = ("step", obs, float(r), bool(term), bool(trunc), info)
                else:
                    raise ValueError(f"unknown command {cmd!r}")
            except (BridgeError, OSError) as e:
                reply = None
                conn.send(("lost", f"{type(e).__name__}: {e}"))
                try:
                    env.close()
                except Exception:
                    pass
                env = None
                time.sleep(10)  # let a closing game finish exiting
                env = connect()  # waits until the game is back in the fight
                conn.send(("back", None))
            if reply is not None:
                conn.send(reply)
    except (KeyboardInterrupt, EOFError, BrokenPipeError):
        pass  # Ctrl+C reaches every process in the console; the learner saves its checkpoint
    except BaseException:
        try:
            conn.send(("error", traceback.format_exc()))
        except Exception:
            pass
    finally:
        if env is not None:
            try:
                env.close()
            except Exception:
                pass


class WorkerError(RuntimeError):
    pass


class EnvPool:
    """N games, each in its own worker process. Not a gymnasium VectorEnv: steps are sent and collected
    per game (send / poll) so that every game runs at its own pace."""

    def __init__(self, factories, ports, masks=None, log=print):
        ctx = mp.get_context("spawn")
        self.ports = list(ports)
        self.num_envs = len(self.ports)
        masks = list(masks) if masks is not None else [None] * self.num_envs
        self.conns, self.procs = [], []
        for f, port, mask in zip(factories, self.ports, masks):
            here, there = ctx.Pipe()
            p = ctx.Process(target=_worker, args=(there, f, port, mask), daemon=True, name=f"game-{port}")
            p.start()
            there.close()
            self.conns.append(here)
            self.procs.append(p)
        log(f"waiting for {self.num_envs} games to connect (ports {', '.join(map(str, self.ports))})")
        spaces = [self._recv(i) for i in range(self.num_envs)]
        self.observation_space, self.action_space = spaces[0][1], spaces[0][2]
        for i, s in enumerate(spaces):
            if s[1].shape != self.observation_space.shape or list(s[2].nvec) != list(self.action_space.nvec):
                raise WorkerError(f"port {self.ports[i]} gives obs {s[1].shape} / actions {list(s[2].nvec)}, "
                                  f"port {self.ports[0]} {self.observation_space.shape} / {list(self.action_space.nvec)}")

    def _recv(self, i: int):
        try:
            msg = self.conns[i].recv()
        except (EOFError, OSError):
            raise WorkerError(f"the worker for port {self.ports[i]} exited "
                              f"(exit code {self.procs[i].exitcode})") from None
        if msg[0] == "error":
            raise WorkerError(f"the worker for port {self.ports[i]} failed:\n{msg[1]}")
        return msg

    def send(self, i: int, cmd: str, arg=None) -> None:
        try:
            self.conns[i].send((cmd, arg))
        except (BrokenPipeError, OSError):
            raise WorkerError(f"the worker for port {self.ports[i]} exited "
                              f"(exit code {self.procs[i].exitcode})") from None

    def poll(self, timeout: float | None = None) -> list[tuple[int, tuple]]:
        """Every message that has arrived, waiting up to `timeout` s for the first one."""
        ready = _wait(self.conns, timeout)
        index = {id(c): i for i, c in enumerate(self.conns)}
        return [(index[id(c)], self._recv(index[id(c)])) for c in ready]

    def close(self) -> None:
        for c in self.conns:
            try:
                c.send(("close", None))
            except Exception:
                pass
        deadline = time.time() + 15
        for p in self.procs:
            p.join(timeout=max(0.0, deadline - time.time()))
            if p.is_alive():
                p.terminate()
        for c in self.conns:
            c.close()
