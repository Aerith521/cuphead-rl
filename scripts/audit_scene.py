"""What in the Saltbaker fight does the observation miss? Plays each boss stage for a while (random buttons,
always shooting), has the plugin (>= 0.3.7) write a full scene audit to BepInEx/LogOutput.log several times,
then summarizes per stage:
  - every kind of collider and whether the observation covers it (hazard / solid / target / player / none)
  - every fight object (Saltbaker*, turrets, boss parts) and the player's stats, motor and weapons, with the
    fields that changed between audits (live state the observation could use)

    uv run python scripts/audit_scene.py                        # all 4 stages, 20 HP, 12 s each
    uv run python scripts/audit_scene.py --stages 1 --seconds 20
Report: runs/audit/saltbaker_audit.txt (and the raw audit lines next to it).
"""
from __future__ import annotations

import argparse
import re
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from cuphead_rl import protocol as P
from cuphead_rl.client import CupheadClient

ROOT = Path(__file__).resolve().parent.parent
LOG = Path(r"E:\SteamLibrary\steamapps\common\Cuphead\BepInEx\LogOutput.log")
OUT = ROOT / "runs" / "audit"
COL = re.compile(r"\[audit (\d+)\] col cov=(\S+) name=(.*?) tag=(\S*) layer=(\S*) enabled=(\S+) trigger=(\S+) "
                 r"centre=\(([-\d]+),([-\d]+)\) size=\(([-\d]+),([-\d]+)\) parent=(.*?) comps=\[(.*)\]")
OBJ = re.compile(r"\[audit (\d+)\] obj (\S+) go=(.*?) active=(\S+) enabled=(\S+) pos=\(([-\d]+),([-\d]+)\) \| (.*)")


def kind_name(name: str) -> str:
    """Instance names without clone / number suffixes, so copies of one thing group together."""
    name = re.sub(r"\(Clone\)", "", name)
    return re.sub(r"[\s_]*\(?\d+\)?$", "", name).strip()


SALT_FIELDS = ["I_PIT_ON", "I_PIT_Y", "I_P_FEET_Y", "I_CAM_X", "I_CAM_Y", "NEXT_ATTACK0", "I_TURRET_NEXT",
               "I_TURRET_DIR", "I_BOSS_ON_LEFT", "I_PHASE2_STARTED", "I_PHASE2_HP_PRED", "I_BOUNCER_DEAD",
               "I_PILLAR_TIMER", "I_SUPPRESS_CENTER", "I_HEART_DX", "I_HEART_DY", "I_HEART_SPEED", "I_HEART_MOVING",
               "I_Y_SCROLL", "I_CRACK_ON"]


def salt_report(k: int, obs: np.ndarray) -> None:
    """Plugin 0.3.8's new fields over one stage: range and how often they change; pit hits."""
    np.save(OUT / f"stage{k + 1}_obs.npy", obs)
    print(f"  plugin 0.3.8 fields in stage {k + 1} ({len(obs)} steps):", flush=True)
    for name in SALT_FIELDS:
        v = obs[:, getattr(P, name)]
        print(f"    {name:18s} min {v.min():9.2f} max {v.max():9.2f} changes {int((np.diff(v) != 0).sum()):4d}", flush=True)
    for i in range(4):
        o = P.TURRET_ST0 + i * P.TURRET_ST_DIM
        t = obs[:, o:o + P.TURRET_ST_DIM]
        if np.abs(t).sum() > 0:
            print(f"    turret {i}: activated {t[:, 0].mean():.0%} of steps, health {t[:, 1].min():.0f}..{t[:, 1].max():.0f}, "
                  f"pink {t[:, 2].max():.0f}, x {t[:, 3].min():.0f}..{t[:, 3].max():.0f}", flush=True)
    hp, feet, line = obs[:, P.I_P_HP], obs[:, P.I_P_FEET_Y], obs[:, P.I_PIT_Y]
    for t in np.flatnonzero(hp[1:] < hp[:-1]):
        lowest = feet[max(0, t - 1):t + 2].min()
        if lowest < line[t] + 60:
            print(f"    pit hit? step {t}: feet y {feet[t]:.0f} -> lowest {lowest:.0f}, pit line {line[t]:.0f}, "
                  f"box centre y {obs[t, P.I_P_Y]:.0f}", flush=True)


def play(c: CupheadClient, stages, seconds: float, hp: int, audits: int, rng) -> dict[int, list[int]]:
    tags: dict[int, list[int]] = {}
    tag = int(time.time()) % 100000 * 10
    for k in stages:
        o = c.reset(stage=k, hp=hp)
        print(f"stage {k + 1}: reset done, boss HP {o[P.I_BOSS_HP]:.0f}, stage {int(o[P.I_STAGE_ORD]) + 1}", flush=True)
        steps = int(seconds * 15)
        at = set(np.linspace(steps // audits, steps - 1, audits).astype(int))
        tags[k] = []
        seen = [o]
        for t in range(steps):
            mask = P.A_SHOOT
            for bit, p in ((P.A_LEFT, 0.3), (P.A_RIGHT, 0.3), (P.A_UP, 0.4), (P.A_JUMP, 0.3), (P.A_DASH, 0.1),
                           (P.A_DOWN, 0.1), (P.A_SUPER, 0.05)):
                if rng.random() < p:
                    mask |= bit
            if mask & P.A_LEFT and mask & P.A_RIGHT:
                mask &= ~P.A_RIGHT
            o = c.step(mask, 4)
            seen.append(o)
            if t in at:
                tag += 1
                c.dump_audit(tag)
                tags[k].append(tag)
            if o[P.I_ENDING] > 0 or o[P.I_DEAD] > 0:
                print(f"  fight ended after {t / 15:.1f} s", flush=True)
                break
        print(f"  stage {k + 1}: {len(tags[k])} audits, now in stage {int(o[P.I_STAGE_ORD]) + 1}, "
              f"turret unpaid {o[P.I_TURRET_UNPAID]:.0f} paid {o[P.I_TURRET_PAID]:.0f} kills {o[P.I_TURRET_KILLS]:.0f} "
              f"turret HP {o[P.I_TURRET_HP]:.0f}", flush=True)
        salt_report(k, np.asarray(seen, np.float32))
    return tags


def summarize(lines: list[str], tags: dict[int, list[int]]) -> str:
    stage_of = {t: k for k, ts in tags.items() for t in ts}
    cols = defaultdict(lambda: defaultdict(lambda: {"n": 0, "cov": set(), "info": ""}))
    objs = defaultdict(lambda: defaultdict(list))  # stage -> type -> [(go, fields dict)]
    for ln in lines:
        m = COL.search(ln)
        if m:
            t = int(m.group(1))
            if t not in stage_of:
                continue
            key = (kind_name(m.group(3)), m.group(4), m.group(5))
            d = cols[stage_of[t]][key]
            d["n"] += 1
            d["cov"].add(m.group(2))
            d["info"] = f"size {m.group(10)}x{m.group(11)} parent {kind_name(m.group(12))} comps [{m.group(13)}]"
            continue
        m = OBJ.search(ln)
        if m:
            t = int(m.group(1))
            if t not in stage_of:
                continue
            fields = {}
            for part in m.group(8).split("; "):
                if "=" in part:
                    a, b = part.split("=", 1)
                    fields[a] = b
            objs[stage_of[t]][m.group(2)].append((m.group(3), m.group(4), fields))
    out = []
    for k in sorted(tags):
        n_audit = max(len(tags[k]), 1)
        out.append(f"\n=================== stage {k + 1} ({len(tags[k])} audits) ===================")
        out.append("colliders (kind, tag, layer): seen per audit, covered as")
        rows = sorted(cols[k].items(), key=lambda kv: ("none" not in kv[1]["cov"], kv[0]))
        for (name, tag, layer), d in rows:
            cov = "/".join(sorted(d["cov"]))
            flag = "  <-- NOT IN OBS" if cov == "none" else ""
            out.append(f"  {d['n'] / n_audit:5.1f}x  {cov:14s} {name} tag={tag} layer={layer} {d['info'][:160]}{flag}")
        out.append("objects: fields that changed between audits (live state); count = instances per audit")
        for typ, insts in sorted(objs[k].items()):
            by_field = defaultdict(set)
            for _, _, f in insts:
                for a, b in f.items():
                    by_field[a].add(b)
            changing = {a: sorted(v)[:6] for a, v in by_field.items() if len(v) > 1}
            static = {a: next(iter(v)) for a, v in by_field.items() if len(v) == 1}
            out.append(f"  {typ}: {len(insts) / n_audit:.1f} per audit")
            for a, v in sorted(changing.items()):
                out.append(f"      ~ {a}: {', '.join(v)}")
            numeric = {a: b for a, b in static.items() if re.fullmatch(r"-?[\d.]+|True|False", b)}
            if numeric:
                out.append("      = " + "; ".join(f"{a}={b}" for a, b in sorted(numeric.items()))[:900])
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stages", type=int, nargs="+", default=[1, 2, 3, 4], help="boss stages 1-4")
    ap.add_argument("--seconds", type=float, default=12.0)
    ap.add_argument("--hp", type=int, default=20)
    ap.add_argument("--audits", type=int, default=4, help="audits per stage")
    ap.add_argument("--port", type=int, default=P.DEFAULT_PORT)
    ap.add_argument("--log", type=Path, default=LOG)
    args = ap.parse_args()
    out = OUT
    out.mkdir(parents=True, exist_ok=True)
    start = args.log.stat().st_size if args.log.exists() else 0
    c = CupheadClient(port=args.port)
    o = c.configure(render=True, mute=True, hide_ui=False)
    if len(o) < P.OBS_LEN:
        raise SystemExit(f"plugin sent {len(o)} floats, expected {P.OBS_LEN}: install plugin 0.3.8+ and restart the game")
    tags = play(c, [s - 1 for s in args.stages], args.seconds, args.hp, args.audits, np.random.default_rng(0))
    c.close()
    time.sleep(1.0)  # let BepInEx flush the log
    with open(args.log, "r", encoding="utf-8", errors="replace") as f:
        f.seek(start)
        lines = [ln for ln in f.read().splitlines() if "[audit " in ln]
    (out / "saltbaker_audit_raw.log").write_text("\n".join(lines), encoding="utf-8")
    report = summarize(lines, tags)
    (out / "saltbaker_audit.txt").write_text(report, encoding="utf-8")
    print(report[:6000])
    print(f"\nreport: {out / 'saltbaker_audit.txt'} ({len(lines)} audit lines)")


if __name__ == "__main__":
    main()
