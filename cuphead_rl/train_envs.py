"""The game env as scripts/train_ppo.py trains on it: connect to one game, build the Saltbaker/Goopy env,
recorder and shield wrappers. A module (not inside the script) so that the worker processes of a
multi-game run (train_ppo --ports, cuphead_rl/vec_env.py) can build the same env for their own game.

`o` is train_ppo's arguments as a dict (vars(args)) plus: salt, max_seconds, stage_probs_list,
data_dir (None = don't record), run_name. Optional keys: no_enter, enter_slot, enter_mode (see enter_fight).
"""
from __future__ import annotations

import time
from types import SimpleNamespace

from . import protocol as P
from .client import BridgeError, CupheadClient


def _say(m: str) -> None:  # worker processes print straight to the console
    print(m, flush=True)


def make_shield(a, log=_say):
    import torch
    kind = torch.load(a.shield, map_location="cpu", weights_only=False).get("kind")
    if kind == "danger_map":
        from .map_shield import load as load_map_shield
        tau, margin = a.shield_tau or 0.3, a.shield_margin or 0.15
        sh = load_map_shield(a.shield, a.shield_motion, horizon=a.shield_horizon, tau=tau, margin=margin,
                             device=a.shield_device)
    else:
        from .danger import Shield
        from .danger import load as load_danger
        tau, margin = a.shield_tau or 0.25, a.shield_margin or 0.1
        sh = Shield(load_danger(a.shield), horizon=a.shield_horizon, tau=tau, margin=margin)
    log(f"shield: {type(sh).__name__} from {a.shield} on {getattr(sh, 'device', 'cpu')}, replaces the action if its risk > {tau} and an "
        f"alternative is safer by {margin}; reward -{a.shield_penalty} each time"
        + (f" - {a.shield_blocked_cost} x the risk it blocked" if a.shield_blocked_cost else ""))
    stages = rule_stages(a)
    if stages:
        if kind != "danger_map":
            raise SystemExit("--s1-shield / --s2-shield need --shield with a heatmap (it decides the other stages and "
                             "gives the features)")
        from .s2_shield import S2Shield
        sh = S2Shield(horizon=a.s2_horizon, margin=a.s2_margin, base=sh, stages=stages)
        log(f"stage label(s) {stages}: rule shield S2Shield (game rules: "
            f"{' + '.join({0: 's1_predict', 1: 's2_predict', 2: 's3_predict', 3: 's4_rules (platforms, pit, pillars, heart)'}[s] for s in stages)} "
            f"+ player_sim), "
            f"{a.s2_horizon} steps ahead, {a.s2_margin} px; steps in only when the policy's buttons leave no way out")
    return sh


def rule_stages(a) -> tuple[int, ...]:
    """Stage labels the rule shield (s2_shield.S2Shield) decides: 0 with --s1-shield, 1 with --s2-shield,
    2 with --s3-shield, 3 with --s4-shield."""
    return tuple(s for s, on in ((0, getattr(a, "s1_shield", False)), (1, getattr(a, "s2_shield", False)),
                                 (2, getattr(a, "s3_shield", False)), (3, getattr(a, "s4_shield", False))) if on)


MODES = {0: "Simple", 1: "Regular", 2: "Expert"}


def in_fight(ob, salt: bool) -> bool:
    """The observation is from a running boss fight (salt: the Saltbaker fight)."""
    if ob[P.I_BOSS_HP_MAX] <= 0:
        return False
    return not salt or (len(ob) >= P.OBS_LEN_V03 and int(ob[P.I_SCENE]) == P.SCENE_SALTBAKER)


class EnterRefused(RuntimeError):
    """The game would not go into the Saltbaker fight by itself (CMD_ENTER failed)."""


def enter_fight(client: CupheadClient, ob, salt: bool, enter: bool, slot: int, mode: int, where: str, log=_say,
                said: set | None = None):
    """Returns an observation from the fight: `ob` if the game already is in it, else (salt and enter) the
    game is sent there itself (plugin >= 0.3.12: save slot `slot`, difficulty `mode`, ~3 s from the title
    screen) and the fight's first observation is returned. None: not in the fight and not sent there.
    Warns once (per `said` set) when a game already in the fight plays another difficulty than `mode`.
    Raises EnterRefused when the game refuses; BridgeError/OSError when the connection fails."""
    said = set() if said is None else said
    if in_fight(ob, salt):
        if salt and enter and len(ob) >= P.OBS_LEN_V03 and int(ob[P.I_MODE]) != mode and "mode" not in said:
            log(f"WARNING: the game{where} is in the fight on {MODES.get(int(ob[P.I_MODE]), '?')}, not on "
                f"{MODES.get(mode, mode)} (--enter-mode): left as it is. Restart that fight on {MODES.get(mode, mode)} "
                f"or pass --enter-mode {int(ob[P.I_MODE])}, or the games train on different difficulties")
            said.add("mode")
        return ob
    if not (salt and enter):
        return None
    log(f"the game{where} is not in the fight: sending it there (save slot {slot}, {MODES.get(mode, mode)})")
    try:
        ob = client.enter_fight(slot, mode)
    except BridgeError as e:
        raise EnterRefused(
            f"the game{where} would not enter the Saltbaker fight ({e}). Usually it started before Steam had "
            "logged in, so it cannot see the DLC: stop that game and start it again (scripts/launch_games.ps1 "
            "waits for the login). Or its plugin is older than 0.3.12. The game's BepInEx log says which "
            "(BepInEx_instances/<port>/LogOutput.log for games started by launch_games.ps1).") from e
    if not in_fight(ob, salt):
        raise EnterRefused(f"the game{where} reported the fight as entered but it is not running (scene "
                           f"{int(ob[P.I_SCENE]) if len(ob) >= P.OBS_LEN_V03 else '?'})")
    return ob


def connect(o: dict, port: int, wait: bool, tag: str | None = None, log=_say):
    """Connects to the game on `port`, makes sure it is in the fight and returns the wrapped env. Saltbaker:
    a game on the title screen / map is sent into the fight itself (enter_fight; off with no_enter), else
    this only peeks (one frozen frame) every 10 s until someone enters the fight.
    wait=False: raises SystemExit instead of waiting. tag: added to the recorder's file names (several
    games recording into one folder need different ones, e.g. p50556)."""
    a = SimpleNamespace(**o)
    salt = a.salt
    enter = not getattr(a, "no_enter", False)
    slot, mode = getattr(a, "enter_slot", 2), getattr(a, "enter_mode", 1)
    fight = "Saltbaker fight as Ms. Chalice" if salt else "Goopy fight"
    where = f" (port {port})" if port != P.DEFAULT_PORT or tag else ""
    announced, said = None, set()
    while True:
        err = None
        try:
            client = CupheadClient(port=port, transport=a.transport)
            try:
                ob = enter_fight(client, client.observe(), salt, enter, slot, mode, where, log, said)
            except EnterRefused as e:
                client.close()
                if not wait:
                    raise SystemExit(str(e))
                if announced != "refused":
                    log(f"{e} Waiting for it to come back.")
                    announced = "refused"
                time.sleep(10)
                continue
            if ob is not None:
                return _build(a, client, port, tag, log)
            client.close()
        except (OSError, BridgeError) as e:
            err = e
        if not wait:
            if err is not None:
                raise SystemExit(f"no answer from the game{where} ({type(err).__name__}: {err}). Is Cuphead running, "
                                 "and is no other script (an older training run) still connected to it?")
            raise SystemExit(f"the game{where} is not in the {fight}: start Cuphead, enter the fight, run again")
        if announced != "waiting":
            log(f"waiting for the game{where}: start Cuphead (scripts/launch_games.ps1)"
                + (" - it is sent into the fight by itself" if salt and enter else f" and enter the {fight}"))
            announced = "waiting"
        time.sleep(10)


def _floats(spec):
    return [float(x) for x in spec.split(",")] if spec else None


def _hp_choices(spec):
    """'4:1,2,2,3' (or several, ';'-separated) -> {3: [1, 2, 2, 3]}: start stage numbers from 1."""
    if not spec:
        return None
    out = {}
    for part in spec.split(";"):
        k, v = part.split(":")
        out[int(k) - 1] = [int(h) for h in v.split(",")]
    return out


def _build(a, client, port: int, tag, log):
    from . import CupheadGoopyEnv
    from .dataset import EpisodeRecorder
    from .salt_env import CupheadSaltbakerEnv
    hide_ui = not (a.render or a.show_ui)
    if a.salt:
        env = CupheadSaltbakerEnv(port=port, frame_skip=a.frame_skip, max_seconds=a.max_seconds,
                                  render_game=a.render, hide_ui=hide_ui,
                                  client=client, stage_probs=a.stage_probs_list, start_hp=a.hp_start,
                                  settle=a.settle, reset_speed=a.reset_speed,
                                  hit_penalty=a.hit_penalty,
                                  alive_bonus=a.alive_bonus, always_shoot=a.always_shoot,
                                  no_lock=a.no_lock, parry_bonus=a.parry_bonus,
                                  live_starts=getattr(a, "live_starts", 0.0) or 0.0,
                                  stage_hit_penalty=_floats(getattr(a, "hit_penalty_stages", None)),
                                  hp_choices=_hp_choices(getattr(a, "hp_choices", None)),
                                  end_after_stage=(a.end_after_stage - 1 if getattr(a, "end_after_stage", None)
                                                   else None),
                                  clear_hp_bonus=_floats(getattr(a, "clear_hp_bonus", None)),
                                  clear_hp_bonus_stage=(a.clear_hp_bonus_stage - 1
                                                        if getattr(a, "clear_hp_bonus_stage", None) else None),
                                  death_penalty=getattr(a, "death_penalty", 0.0) or 0.0,
                                  proximity=_floats(getattr(a, "proximity", None)),
                                  gamma=getattr(a, "gamma", 0.99),
                                  dash_cost=getattr(a, "dash_cost", 0.0) or 0.0,
                                  chaser_s4=bool(getattr(a, "chaser_s4", False)))
    else:
        env = CupheadGoopyEnv(port=port, frame_skip=a.frame_skip, max_seconds=a.max_seconds,
                              render_game=a.render, hide_ui=hide_ui, client=client)
    log(f"connected to the game{f' on port {port}' if tag else ''} over {env.client.transport}")
    if a.data_dir is not None:
        prefix = f"{time.strftime('%Y%m%d_%H%M%S')}_{tag}" if tag else None
        env = EpisodeRecorder(env, a.data_dir, source="ppo", prefix=prefix, meta={"run": a.run_name})
    if a.shield is not None and a.salt:
        sh = make_shield(a, log)
        if hasattr(sh, "observe_state"):   # heatmap shield: features, imitation
            from .map_shield import MapWrapper
            teach = dict(teacher=(getattr(a, "s2_teacher", 0.0) or 0.0) > 0,
                         doom_penalty=getattr(a, "s2_doom_penalty", 0.0) or 0.0,
                         room=getattr(a, "s2_room", 0.0) or 0.0)
            if (teach["teacher"] or teach["doom_penalty"] or teach["room"]
                    or (getattr(a, "s2_fade_steps", 0) or 0)) and not rule_stages(a):
                raise SystemExit("--s2-teacher / --s2-doom-penalty / --s2-room / --s2-fade-steps need --s2-shield "
                                 "or --s1-shield")
            env = MapWrapper(env, sh, penalty=a.shield_penalty, features=a.map_features,
                             blocked_cost=a.shield_blocked_cost, pit=a.pit_features,
                             landing=getattr(a, "landing_features", False),
                             climb=getattr(a, "climb_reward", 0.0) or 0.0, **teach)
            if teach["teacher"] or teach["doom_penalty"] or teach["room"]:
                log(f"rule-shield teacher (stage labels {rule_stages(a)}): safe-set labels "
                    f"{'on' if teach['teacher'] else 'off'}, "
                    f"doom penalty {teach['doom_penalty']}, room shaping {teach['room']}")
        else:
            from .danger import ShieldWrapper
            env = ShieldWrapper(env, sh, penalty=a.shield_penalty, blocked_cost=a.shield_blocked_cost)
    elif a.map_features:
        raise SystemExit("--map-features needs --shield with a heatmap (runs/dmap_v1/danger_map.pt)")
    return env
