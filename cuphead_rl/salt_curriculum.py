"""Adaptive per-stage difficulty for the Saltbaker fight: each start stage gets its own player HP.

Round 1 (salt_ppo_v1) lowered every stage's HP on one fixed schedule. Stages 3 and 4 kept up, but
stages 1 and 2 got worse as HP fell: with 4 HP the policy died in ~15 s, too soon to learn to dodge.
Here each start stage's HP follows its own results instead. Every `block` episodes started at a
stage (at its current HP), the share that cleared that stage decides:

    share >= lower_at     -> 1 HP less (down to hp_min, the game's own 4)
    share <  raise_below  -> 1 HP more (up to hp_max)
    otherwise             -> unchanged

so each stage is practised where it clears now and then, and moves toward the real fight's HP once it
does so reliably. The state is a plain dict (state_dict / load_state_dict) so a resumed run keeps it.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Sequence

N_STAGES = 4


class StageCurriculum:
    def __init__(self, hp_init: Sequence[int], hp_min: int = 4, hp_max: int = 20, block: int = 40,
                 lower_at: float = 0.5, raise_below: float = 0.15):
        if len(hp_init) != N_STAGES:
            raise ValueError(f"hp_init needs {N_STAGES} values, got {list(hp_init)}")
        if not 0.0 <= raise_below < lower_at <= 1.0:
            raise ValueError(f"need 0 <= raise_below < lower_at <= 1, got {raise_below}, {lower_at}")
        self.hp_min, self.hp_max, self.block = int(hp_min), int(hp_max), int(block)
        self.lower_at, self.raise_below = float(lower_at), float(raise_below)
        self.hp = [min(max(int(h), self.hp_min), self.hp_max) for h in hp_init]
        self.n = [0] * N_STAGES        # episodes in the current block, per start stage
        self.clears = [0] * N_STAGES
        self.history: list[dict] = []  # one entry per finished block

    def record(self, stage: int, hp: int, cleared: bool, step: int = 0) -> str | None:
        """Counts one finished episode. Returns a message when the stage's HP changes."""
        if not 0 <= stage < N_STAGES or hp != self.hp[stage]:
            return None  # started elsewhere than asked, or at an HP from before the last change
        self.n[stage] += 1
        self.clears[stage] += int(bool(cleared))
        if self.n[stage] < self.block:
            return None
        rate = self.clears[stage] / self.n[stage]
        old = self.hp[stage]
        if rate >= self.lower_at:
            self.hp[stage] = max(old - 1, self.hp_min)
        elif rate < self.raise_below:
            self.hp[stage] = min(old + 1, self.hp_max)
        self.history.append({"step": int(step), "stage": stage + 1, "hp": old, "episodes": self.n[stage],
                             "clear_rate": round(rate, 4), "new_hp": self.hp[stage]})
        self.n[stage] = self.clears[stage] = 0
        verdict = "unchanged" if self.hp[stage] == old else f"HP {old} -> {self.hp[stage]}"
        return f"stage {stage + 1} at {old} HP: cleared {rate:.0%} of {self.block}; {verdict}"

    def summary(self) -> str:
        return " ".join(f"s{k + 1}:{h}HP({self.clears[k]}/{self.n[k]})" for k, h in enumerate(self.hp))

    # ------------------------------------------------------------------ persistence
    def state_dict(self) -> dict:
        return {"hp": list(self.hp), "n": list(self.n), "clears": list(self.clears), "history": self.history,
                "hp_min": self.hp_min, "hp_max": self.hp_max, "block": self.block,
                "lower_at": self.lower_at, "raise_below": self.raise_below}

    def load_state_dict(self, d: dict) -> None:
        self.hp, self.n, self.clears = list(d["hp"]), list(d["n"]), list(d["clears"])
        self.history = list(d.get("history", []))

    def save(self, path: Path) -> None:
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_text(json.dumps(self.state_dict(), indent=1), encoding="utf-8")
        tmp.replace(path)

    def load(self, path: Path) -> bool:
        if not path.exists():
            return False
        self.load_state_dict(json.loads(path.read_text(encoding="utf-8")))
        return True
