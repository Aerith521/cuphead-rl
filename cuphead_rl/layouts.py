"""Where things sit in each fight's feature vector, for code that works on recorded episodes of any
fight: the world model, its evaluation, Dreamer and imitation learning. A layout is recognised by the
feature count (Goopy and the toy env: 177, Saltbaker: 299; Saltbaker with tracked hazards 315, a
hazard grid 1865 or the grid + player-centred map + timing 3187, see hazard_repr), so old data and
checkpoints need no tag.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import env as goopy
from . import hazard_repr as H
from . import protocol as P
from . import salt_env as salt


@dataclass(frozen=True)
class Layout:
    name: str
    obs_dim: int
    nvec: tuple[int, ...]
    player: slice            # feature groups, for per-group prediction errors
    boss: slice
    hazards: slice
    speed: int               # global game speed (0 while the game is frozen: hit pause, stage change)
    player_hp: int           # player HP feature; HP = feature * player_hp_scale
    player_hp_scale: float
    boss_hp: int             # boss HP as a fraction of its total
    key_features: tuple[int, ...]  # weighted up in the world model's observation loss
    has_lock: bool           # the action space has the aim-lock button (Saltbaker)
    features: str = "env"    # how the hazards are encoded (hazard_repr.MODES); recordings hold "env"
    hazard_weight: float = 1.0  # weight of each hazard feature in the observation loss
    hit_hp: int = -1         # feature whose drop means a hit (world model hit head): HP / max HP if there is one
    stage: int = -1          # first of the boss stage one-hot features (-1: none)
    # [start, stop, weight] observation-loss weights of feature ranges (WMConfig.group_weights)
    group_weights: tuple = ()


def _goopy() -> Layout:
    pf, bf = goopy.PLAYER_FEATS, goopy.BOSS_FEATS
    hz = pf + bf + 1
    phase = pf + 7  # 3 phase one-hot features
    return Layout("goopy", goopy.OBS_DIM, tuple(int(n) for n in goopy.ACTION_NVEC),
                  slice(0, pf), slice(pf, pf + bf), slice(hz, hz + P.MAX_HAZ * goopy.HAZ_FEATS),
                  speed=pf + bf, player_hp=4, player_hp_scale=3.0, boss_hp=pf + 6,
                  key_features=(4, pf + 6, phase, phase + 1, phase + 2), has_lock=False, hit_hp=4)


def _saltbaker(mode: str = "env") -> Layout:
    pf, bf = salt.PLAYER_FEATS, salt.BOSS_FEATS
    hz = pf + bf + 1
    n_haz = H.hazard_dim(mode)
    # boss block: rel pos (2), pos (2), velocity (2), stage one-hot (4), attack one-hot (5), hp, stage left
    stage = pf + 6
    hp = pf + 6 + salt.N_STAGES + 5
    env_total = float(H.hazard_dim("env"))  # total loss weight of the env's hazard slots (144)
    if mode == "grid":  # 12x as many hazard features as the env's slots: the same total weight
        weights = ((hz, hz + n_haz, env_total / n_haz),)
    elif mode == "ego":  # the world grid and the player-centred map each weigh as much as the env's slots
        g, e = hz + H.EGO_GRID, hz + H.EGO_GRID + H.EGO_MAP
        weights = ((hz, g, env_total / H.EGO_GRID), (g, e, env_total / H.EGO_MAP))
    else:
        weights = ()
    return Layout("saltbaker" if mode == "env" else f"saltbaker_{mode}", H.obs_dim(mode),
                  tuple(int(n) for n in salt.ACTION_NVEC),
                  slice(0, pf), slice(pf, pf + bf), slice(hz, hz + n_haz),
                  speed=pf + bf, player_hp=4, player_hp_scale=4.0, boss_hp=hp,
                  # player HP (capped feature) and HP / max HP, boss HP, how much of the stage is left,
                  # and which stage it is
                  key_features=(4, pf - 1, hp, hp + 1, *range(stage, stage + salt.N_STAGES)), has_lock=True,
                  features=mode, hazard_weight=env_total / n_haz if mode == "grid" else 1.0,
                  # HP / max HP: the capped HP feature cannot show a hit above 12 HP (practice HP goes to 20)
                  hit_hp=pf - 1, stage=stage, group_weights=weights)


GOOPY = _goopy()
SALTBAKER = _saltbaker()                 # rounds 1-3 env features (299)
SALTBAKER_ENV2 = _saltbaker("env2")      # env features since round 4, with hazard velocities (331)
SALTBAKER_TRACK = _saltbaker("track")
SALTBAKER_GRID = _saltbaker("grid")
SALTBAKER_EGO = _saltbaker("ego")
SALT_LAYOUTS = (SALTBAKER, SALTBAKER_ENV2, SALTBAKER_TRACK, SALTBAKER_GRID, SALTBAKER_EGO)
_BY_DIM = {lay.obs_dim: lay for lay in (GOOPY, *SALT_LAYOUTS)}
assert len(_BY_DIM) == 6, "two layouts with the same feature count"


def is_saltbaker(lay: Layout) -> bool:
    return lay in SALT_LAYOUTS


def for_obs_dim(obs_dim: int) -> Layout:
    try:
        return _BY_DIM[int(obs_dim)]
    except KeyError:
        raise ValueError(f"no feature layout has {obs_dim} features (known: {sorted(_BY_DIM)})") from None


def for_episode(ep: dict) -> Layout:
    return for_obs_dim(ep["obs"].shape[1])


def effective_actions(ep: dict) -> np.ndarray:
    """The actions as the game received them. Saltbaker runs may hold or block buttons whatever the
    policy picked (--always-shoot / --no-lock); the recorded masks are what was really pressed."""
    if is_saltbaker(for_episode(ep)):
        return salt.masks_to_actions(ep["masks"]).astype(ep["actions"].dtype)
    return ep["actions"]
