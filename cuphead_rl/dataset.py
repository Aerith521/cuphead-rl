"""Step-by-step episode data for model learning (world model, behaviour cloning).

Wrap an environment in EpisodeRecorder and every finished episode is written to its own
compressed file, out_dir/<prefix>_<n>.npz, where T is the number of steps:

    obs         float32 (T+1, obs_dim)  features; obs[0] after reset, obs[t+1] after action t
    raw         float32 (T+1, OBS_LEN)  bridge observations the features came from (game env only)
    actions     int8    (T, 6)          MultiDiscrete action taken at step t
    masks       int32   (T,)            button mask sent to the game (pressed, for human play)
    rewards     float32 (T,)            reward for step t
    terminated  bool                    ended by a win or a death
    truncated   bool                    cut by the time limit
    won         bool
    frame_skip  int                     game frames per step
    source      str                     who acted: "ppo", "policy", "random", "human", ...
    meta        str                     JSON: run name, session, episode number, end time, ...

Only finished episodes are written. A file is written under a temporary name and then renamed,
so a crash never leaves half a file behind.
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any, Iterator

import numpy as np

from . import protocol as P
from .env import ACTION_NVEC, action_to_mask, mask_to_action

FORMAT_VERSION = 1


class EpisodeRecorder:
    """Wraps an env (CupheadGoopyEnv or anything with the same step/reset API) and saves each
    finished episode. Everything else is passed through to the wrapped env."""

    def __init__(self, env, out_dir: Path, source: str, prefix: str | None = None,
                 meta: dict[str, Any] | None = None):
        self.env = env
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.source = source
        self.prefix = prefix or time.strftime("%Y%m%d_%H%M%S")
        self.meta = dict(meta or {})
        self.saved_episodes = 0
        self.saved_steps = 0
        self.saved_bytes = 0
        self.discarded_steps = 0
        self.last_path: Path | None = None
        self._n = len(list(self.out_dir.glob(f"{self.prefix}_*.npz")))
        self._buf: dict[str, list] | None = None

    def __getattr__(self, name):  # client, observation_space, action_space, ...
        if name == "env":
            raise AttributeError(name)
        return getattr(self.env, name)

    # ----------------------------------------------------------------- env API
    def reset(self, **kw):
        obs, info = self.env.reset(**kw)
        if self._buf is not None and self._buf["actions"]:
            self.discarded_steps += len(self._buf["actions"])
        self._buf = {"obs": [np.array(obs, np.float32)], "raw": [], "actions": [], "masks": [], "rewards": []}
        self._add_raw()
        return obs, info

    def step(self, action):
        out = self.env.step(action)
        a = np.asarray(action)
        # Each env maps its own action layout to buttons (the Saltbaker env has a lock button).
        self._add(out, a, getattr(self.env, "action_to_mask", action_to_mask)(a))
        return out

    def step_human(self):
        out = self.env.step_human()
        self._add(out, out[4]["action"], out[4]["mask"])
        return out

    def close(self):
        if self._buf is not None and self._buf["actions"]:
            self.discarded_steps += len(self._buf["actions"])
        self._buf = None
        self.env.close()

    # ----------------------------------------------------------------- internals
    def _add_raw(self) -> None:
        raw = getattr(getattr(self.env, "unwrapped", self.env), "_raw", None)
        if raw is not None:
            self._buf["raw"].append(np.array(raw, np.float32))

    def _add(self, out, action: np.ndarray, mask: int) -> None:
        obs, r, term, trunc, info = out
        b = self._buf
        if b is None:
            raise RuntimeError("step() before reset()")
        b["obs"].append(np.array(obs, np.float32))
        self._add_raw()
        b["actions"].append(np.asarray(action, np.int8))
        b["masks"].append(int(mask))
        b["rewards"].append(float(r))
        if term or trunc:
            self._write(bool(term), bool(trunc), bool(info.get("won", False)))
            self._buf = None

    def _write(self, terminated: bool, truncated: bool, won: bool) -> None:
        b = self._buf
        T = len(b["actions"])
        self._n += 1
        path = self.out_dir / f"{self.prefix}_{self._n:05d}.npz"
        meta = {**self.meta, "format": FORMAT_VERSION, "session": self.prefix, "episode": self._n,
                "end_time": time.strftime("%Y-%m-%d %H:%M:%S")}
        arrays = {
            "obs": np.stack(b["obs"]),
            "actions": np.stack(b["actions"]),
            "masks": np.asarray(b["masks"], np.int32),
            "rewards": np.asarray(b["rewards"], np.float32),
            "terminated": np.bool_(terminated),
            "truncated": np.bool_(truncated),
            "won": np.bool_(won),
            "frame_skip": np.int32(getattr(self.env, "frame_skip", 1)),
            "source": np.str_(self.source),
            "meta": np.str_(json.dumps(meta)),
        }
        if len(b["raw"]) == T + 1:
            arrays["raw"] = np.stack(b["raw"])
        tmp = path.with_suffix(".tmp")
        with open(tmp, "wb") as f:
            np.savez_compressed(f, **arrays)
        os.replace(tmp, path)
        self.saved_episodes += 1
        self.saved_steps += T
        self.saved_bytes += path.stat().st_size
        self.last_path = path


# --------------------------------------------------------------------------- reading
def load_episode(path: Path) -> dict[str, Any]:
    """Reads one episode file into a dict of arrays (scalars as Python values, meta as a dict)."""
    with np.load(path, allow_pickle=False) as z:
        ep = {k: z[k] for k in z.files}
    for k in ("terminated", "truncated", "won"):
        ep[k] = bool(ep.get(k, False))
    ep["frame_skip"] = int(ep.get("frame_skip", 4))
    ep["source"] = str(ep.get("source", "unknown"))
    ep["meta"] = json.loads(str(ep["meta"])) if "meta" in ep else {}
    ep["path"] = str(path)
    return ep


def episode_files(*dirs: Path) -> list[Path]:
    files: list[Path] = []
    for d in dirs:
        d = Path(d)
        files += sorted(d.glob("*.npz")) if d.is_dir() else [d]
    return files


def iter_episodes(*dirs: Path) -> Iterator[dict[str, Any]]:
    for f in episode_files(*dirs):
        yield load_episode(f)


def parse_spec(spec) -> tuple[Path, int]:
    """'demos@10' -> (Path('demos'), 10): a data folder (or file) and how many times to repeat its
    episodes when training, to give a small but important set (human demos) more weight."""
    s = str(spec)
    if "@" in s:
        path, n = s.rsplit("@", 1)
        return Path(path), int(n)
    return Path(s), 1


def load_specs(specs, max_episodes: int | None = None, val_every: int | None = None, features: str = "env",
               keep_raw: bool = False, half: bool = False, workers: int = 1):
    """Loads episodes from 'dir' or 'dir@N' specs. Returns (train, val, n_unique): with val_every,
    every val_every-th episode of each folder goes to val (once); the rest are repeated N times.
    features: the Saltbaker hazard encoding (hazard_repr.MODES), computed from the recorded raw
    observations where needed, so recordings from before and after round 4 (299 / 331 features) mix:
    "env" = rounds 1-3 features, "env2" = with hazard velocities, "track", "grid", "ego". Converted
    episodes drop their raw observations unless keep_raw. half: features as float16 (large grids).
    workers > 1 reads and converts files in that many processes (same result, same order)."""
    jobs = []
    for spec in specs:
        d, rep = parse_spec(spec)
        files = episode_files(d)
        if max_episodes:
            files = files[:max_episodes]
        jobs += [(f, i, rep) for i, f in enumerate(files)]
    args = [(f, features, keep_raw, half) for f, _, _ in jobs]
    if workers > 1 and len(args) > 1:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(workers) as ex:
            eps = list(ex.map(_load_one, args, chunksize=8))
    else:
        eps = [_load_one(a) for a in args]
    train, val = [], []
    for ep, (_, i, rep) in zip(eps, jobs):
        if val_every and i % val_every == 0:
            val.append(ep)
        else:
            train.extend([ep] * rep)
    return train, val, len(jobs)


def _load_one(args) -> dict[str, Any]:
    f, features, keep_raw, half = args
    ep = prepare(load_episode(f))
    from .hazard_repr import convert_episode, is_salt_env_width
    if is_salt_env_width(ep["obs"].shape[1]):
        ep = dict(ep)
        ep["obs"] = convert_episode(ep["obs"], ep.get("raw"), features)
        if features != "env" and not keep_raw:
            ep.pop("raw")
    elif features != "env":
        raise ValueError(f"{f}: hazard encoding {features!r} needs a Saltbaker recording")
    if half:
        ep["obs"] = ep["obs"].astype(np.float16)
    return ep


def prepare(ep: dict[str, Any]) -> dict[str, Any]:
    """Makes `actions` mean what the game received, for model learning. Goopy: aim-lock steps of human
    demos are relabelled (without_lock). Saltbaker: actions are read back from the button masks, since
    a run may hold or block buttons whatever its policy picked (--always-shoot / --no-lock)."""
    from .layouts import effective_actions, for_episode, is_saltbaker
    if is_saltbaker(for_episode(ep)):
        ep = dict(ep)
        ep["actions"] = effective_actions(ep)
        return ep
    return without_lock(ep)


def without_lock(ep: dict[str, Any]) -> dict[str, Any]:
    """Human demos may hold the aim-lock button, which the agent's action space lacks: while it is
    held the direction keys only aim and the player does not move. Those steps are relabelled as
    'no direction' (also in the last-action part of the next observation), so that every action
    means the same thing in all data."""
    lock = (ep["masks"] & P.A_LOCK) > 0
    if not lock.any():
        return ep
    ep = dict(ep)
    ep["actions"] = ep["actions"].copy()
    ep["actions"][lock, 0] = 0
    ep["actions"][lock, 1] = 0
    ep["obs"] = ep["obs"].copy()
    k = len(ACTION_NVEC)
    ep["obs"][1:][lock, -k:] = ep["actions"][lock] / np.maximum(ACTION_NVEC - 1, 1)
    dirs = P.A_LOCK | P.A_LEFT | P.A_RIGHT | P.A_UP | P.A_DOWN
    ep["masks"] = np.where(lock, ep["masks"] & ~dirs, ep["masks"]).astype(np.int32)
    return ep


def bc_arrays(episodes) -> tuple[np.ndarray, np.ndarray]:
    """(observation, action) pairs for imitation. Steps where the game is frozen (hit pause, phase
    change: global speed 0) are left out, since the buttons pressed there have no effect."""
    from .layouts import for_episode
    xs, ys = [], []
    for ep in episodes:
        obs, act = ep["obs"][:-1], ep["actions"]
        live = obs[:, for_episode(ep).speed] > 0
        xs.append(obs[live].astype(np.float32))
        ys.append(act[live].astype(np.int64))
    return np.concatenate(xs), np.concatenate(ys)


def check_episode(ep: dict[str, Any]) -> None:
    """Raises AssertionError if the arrays of one episode do not line up."""
    T = len(ep["actions"])
    assert T >= 1, "empty episode"
    assert ep["obs"].shape[0] == T + 1, (ep["obs"].shape, T)
    assert ep["rewards"].shape == (T,) and ep["masks"].shape == (T,)
    if "raw" in ep:
        assert ep["raw"].shape[0] == T + 1, (ep["raw"].shape, T)
    if ep["actions"].shape[1] == len(ACTION_NVEC):
        for a, m in zip(ep["actions"], ep["masks"]):
            assert np.array_equal(mask_to_action(int(m)), a.astype(np.int64)), (a, m)
    else:  # Saltbaker: shoot (3) and lock (6) may be overridden by the run's button rules
        from .salt_env import masks_to_actions
        free = [0, 1, 2, 4, 5]
        eff = masks_to_actions(ep["masks"])
        assert np.array_equal(eff[:, free], ep["actions"][:, free].astype(np.int64)), "actions vs masks"
