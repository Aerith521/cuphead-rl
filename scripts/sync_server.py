"""Copy code and episode data to the GPU server, or fetch results back. Uses ssh + tar only.

    uv run python scripts/sync_server.py                                   # code only
    uv run python scripts/sync_server.py --data data/goopy_ppo_v1 data/toy_test   # + new data files
    uv run python scripts/sync_server.py --pull wm_v1                      # runs/wm_v1 results -> here

Data is sent incrementally: only .npz files the server does not have yet. Code goes to
~/<dest> (default ~/projects/cuphead-rl): cuphead_rl/, scripts/, tests/, pyproject.toml.
Nothing game-derived (research/, backups/, downloads/, plugin/) is sent.
"""
from __future__ import annotations

import argparse
import io
import os
import subprocess
import tarfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CODE = ["cuphead_rl", "scripts", "tests", "pyproject.toml"]
PULL_FILES = ["eval.txt", "eval.json", "predictions.png", "args.json", "wm_best.pt", "train.log",
              "agent.pt", "agent_best.pt", "danger.pt", "danger_map.pt", "heatmaps.png",
              "motion.pt", "eval_v5.txt", "eval_dreamer.txt", "DONE"]


def ssh(remote: str, cmd: str, data: bytes | None = None, tries: int = 5) -> bytes:
    """Runs cmd on the server (the first connection sometimes gets closed: retry)."""
    last = None
    for i in range(tries):
        p = subprocess.run(["ssh", "-o", "ConnectTimeout=15", remote, cmd], input=data, capture_output=True)
        if p.returncode == 0:
            return p.stdout
        last = p.stderr.decode(errors="replace").strip()
        if p.returncode != 255:  # the command itself failed: retrying won't help
            break
        time.sleep(3)
    raise SystemExit(f"ssh {remote} failed: {last}")


def tar_bytes(paths: list[Path]) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        for p in paths:
            tf.add(p, arcname=p.relative_to(ROOT).as_posix(),
                   filter=lambda ti: None if "__pycache__" in ti.name or ti.name.endswith(".pyc") else ti)
    return buf.getvalue()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", nargs="*", type=Path, default=[])
    ap.add_argument("--pull", nargs="*", default=[], help="run names under runs/ to fetch results from")
    ap.add_argument("--no-code", action="store_true")
    ap.add_argument("--remote", default=os.environ.get("CUPHEAD_RL_SERVER", "gpu-server"),
                    help="ssh alias of the GPU server (default: $CUPHEAD_RL_SERVER or gpu-server)")
    ap.add_argument("--dest", default="projects/cuphead-rl")
    args = ap.parse_args()
    dest = args.dest

    if not args.no_code:
        blob = tar_bytes([ROOT / c for c in CODE])
        ssh(args.remote, f"mkdir -p {dest} && tar xzf - -C {dest}", blob)
        print(f"code -> {args.remote}:~/{dest} ({len(blob) / 1e3:.0f} KB)")

    for d in args.data:
        d = (ROOT / d).resolve() if not d.is_absolute() else d
        rel = d.relative_to(ROOT).as_posix()
        have = set(ssh(args.remote, f"mkdir -p {dest}/{rel} && ls {dest}/{rel}").decode().split())
        new = [f for f in sorted(d.glob("*.npz")) if f.name not in have]
        if not new:
            print(f"{rel}: server already has all {len(have)} files")
            continue
        for i in range(0, len(new), 2000):
            part = new[i:i + 2000]
            blob = tar_bytes(part)
            ssh(args.remote, f"tar xzf - -C {dest}", blob)
        print(f"{rel}: sent {len(new)} new files ({sum(f.stat().st_size for f in new) / 1e6:.1f} MB), "
              f"server had {len(have)}")

    for run in args.pull:
        local = ROOT / "runs" / run
        local.mkdir(parents=True, exist_ok=True)
        names = " ".join(PULL_FILES)
        blob = ssh(args.remote, f"cd {dest}/runs/{run} && tar czf - $(ls {names} 2>/dev/null)")
        with tarfile.open(fileobj=io.BytesIO(blob), mode="r:gz") as tf:
            tf.extractall(local, filter="data")
            got = tf.getnames()
        print(f"runs/{run}: fetched {', '.join(got) or 'nothing'}")


if __name__ == "__main__":
    main()
