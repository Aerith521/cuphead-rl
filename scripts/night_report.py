"""Morning report of a night run: how the training went (per stage, from the per-step recordings) and
what the survival tests (scripts/eval_shield.py runs) measured. Markdown in Chinese for the user.

    uv run python scripts/night_report.py --run salt_ppo_v6 --base salt_ppo_v5 --evals night_v6_stage1 ... \
        --out runs/night_20261214_report.md
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
from pathlib import Path

import numpy as np

from cuphead_rl import protocol as P

ROOT = Path(__file__).resolve().parents[1]
STEPS_PER_MIN = 900
NAMES = {"plain": "不带护盾", "map": "热力图护盾", "mlp": "MLP 护盾", "plan": "规划器"}


def stage_windows(run: str, n_windows: int = 5, last_only: bool = False):
    """Per training window: for each stage, minutes in it, hits per minute in it, median seconds to clear it."""
    files = sorted(glob.glob(str(ROOT / "data" / run / "*.npz")))
    rows = list(csv.DictReader(open(ROOT / "runs" / run / "episodes.csv", encoding="utf-8")))
    eps = []
    for i, f in enumerate(files[:len(rows)]):
        raw = np.load(f)["raw"]
        ph = raw[:, P.I_BOSS_PHASE].astype(int)
        hp = raw[:, P.I_P_HP]
        hit = np.r_[False, hp[1:] < hp[:-1] - 1e-6]
        per = {}
        for s in range(4):
            m = ph == s
            if m.any():
                per[s] = (int(m.sum()), int(hit[m].sum()), bool((ph > s).any()))
        eps.append((int(rows[i]["global_step"]), int(ph[0]), per, rows[i]))
    if not eps:
        return []
    last = eps[-1][0]
    edges = np.linspace(0, last, n_windows + 1)
    if last_only:
        edges = edges[-2:]
    out = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        w = [e for e in eps if lo < e[0] <= hi]
        cells = []
        for s in range(4):
            n = sum(e[2][s][0] for e in w if s in e[2])
            h = sum(e[2][s][1] for e in w if s in e[2])
            clear_t = [e[2][s][0] / 15 for e in w if s in e[2] and e[2][s][2] and e[1] <= s]
            hp0 = [float(e[3]["start_hp"]) for e in w if e[1] == s]
            sh = [float(e[3].get("shielded") or 0) / max(float(e[3]["length"]), 1) for e in w if e[1] == s]
            cells.append({"min": n / STEPS_PER_MIN, "hpm": h / max(n / STEPS_PER_MIN, 1e-9),
                          "clear_s": float(np.median(clear_t)) if clear_t else None,
                          "hp": float(np.mean(hp0)) if hp0 else None, "shield": float(np.mean(sh)) if sh else None})
        out.append((lo, hi, len(w), cells))
    return out


def fmt_windows(title: str, wins) -> list[str]:
    lines = [f"**{title}**", "",
             "| 训练步数 | 局数 | 阶段1 挨打/分 · 过关用时 · 练习血量 | 阶段2 | 阶段3 | 阶段4 | 护盾接管（阶段1） |",
             "|---|---|---|---|---|---|---|"]
    for lo, hi, n, cells in wins:
        def c(x):
            t = f"{x['clear_s']:.0f}秒" if x["clear_s"] else "-"
            hp = f"{x['hp']:.1f}血" if x["hp"] else "-"
            return f"{x['hpm']:.1f} · {t} · {hp}"
        sh = cells[0]["shield"]
        lines.append(f"| {lo / 1e4:.0f}–{hi / 1e4:.0f} 万 | {n} | " + " | ".join(c(x) for x in cells)
                     + f" | {sh:.1%} |" if sh is not None else " | - |")
    return lines + [""]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="salt_ppo_v6")
    ap.add_argument("--base", default="salt_ppo_v5")
    ap.add_argument("--evals", nargs="*", default=[])
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    L = [f"# 夜间训练报告：{args.run}", ""]
    run_dir = ROOT / "runs" / args.run
    if (run_dir / "episodes.csv").exists():
        rows = list(csv.DictReader(open(run_dir / "episodes.csv", encoding="utf-8")))
        if rows:
            st, wall = int(rows[-1]["global_step"]), float(rows[-1]["wall_s"])
            L += [f"训练了 {st:,} 步、{len(rows)} 局，用时 {wall / 3600:.1f} 小时（每秒 {st / max(wall, 1):.0f} 步）。", ""]
        cur = run_dir / "curriculum.json"
        if cur.exists():
            L += [f"最后的练习血量（阶段 1–4）：{json.load(open(cur))['hp']}", ""]
        try:
            L += fmt_windows(f"{args.base} 最后一段（对比基准）", stage_windows(args.base, last_only=True))
            L += fmt_windows(f"{args.run} 训练过程", stage_windows(args.run))
        except Exception as e:  # noqa: BLE001
            L += [f"（训练统计出错：{e}）", ""]
    else:
        L += ["没有找到训练记录（训练没有开始？）", ""]

    L += ["## 生存测试", "",
          "阶段 1 测试：从阶段 1 开始、20 滴练习血，打过阶段 1 或死亡为止。整场测试：4 滴血（游戏本来的血量）从头打。", "",
          "| 测试 | 方式 | 局数 | 每分钟挨打 | 阶段1 过关率 | 阶段1 平均用时 | 护盾接管 | 整场：boss 掉血 · 到阶段2/3/4 · 胜 |",
          "|---|---|---|---|---|---|---|---|"]
    for name in args.evals:
        f = ROOT / "runs" / name / "summary.json"
        if not f.exists():
            L.append(f"| {name} | （没有结果） | | | | | | |")
            continue
        s = json.load(open(f, encoding="utf-8"))
        for arm, v in s.items():
            if arm.startswith("watch_"):
                continue
            whole = (f"{v['boss_dealt']:.0%} · {v['reach']['2']:.0%}/{v['reach']['3']:.0%}/{v['reach']['4']:.0%} · {v['wins']}"
                     if "end" in name or "real" in name else "-")
            L.append(f"| {name} | {NAMES.get(arm, arm)} | {v['episodes']} | {v['hits_per_min']} ± {v['hits_per_min_se']} | "
                     f"{v['stage1_clear_rate']:.0%} | {v['stage1_seconds_mean']:.0f} 秒 | {v['shield_used']:.0%} | {whole} |")
    L.append("")
    args.out.write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
