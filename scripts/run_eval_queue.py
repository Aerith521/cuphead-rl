"""Runs a list of eval_shield jobs over several game windows: each window takes the next job when it is free.

Job file: one job per line, "<name> <eval_shield args...>" (no --port, --name); # comments and blank lines skipped.
Each job's output goes to runs/<name>.log; a job whose log already holds a summary is skipped (rerun-safe).

    uv run python scripts/run_eval_queue.py jobs.txt --ports 50555-50558
"""
from __future__ import annotations

import argparse
import queue
import shlex
import subprocess
import sys
import threading
import time
from pathlib import Path

from cuphead_rl.affinity import parse_ports

ROOT = Path(__file__).resolve().parents[1]
GPU_PY = ROOT / ".venv-gpu" / "Scripts" / "python.exe"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("jobs")
    ap.add_argument("--ports", default="50555-50558")
    a = ap.parse_args()
    jobs: queue.Queue = queue.Queue()
    for line in Path(a.jobs).read_text(encoding="utf-8").splitlines():
        line = line.split("#", 1)[0].strip()
        if not line:
            continue
        name, *args = shlex.split(line)
        log = ROOT / "runs" / f"{name}.log"
        if log.exists() and "=== summary" in log.read_text(encoding="utf-8", errors="ignore"):
            print(f"skip {name} (done)", flush=True)
            continue
        jobs.put((name, args))
    py = str(GPU_PY if GPU_PY.exists() else sys.executable)
    tries: dict[str, int] = {}

    def worker(port: int) -> None:
        while True:
            try:
                name, args = jobs.get_nowait()
            except queue.Empty:
                return
            t0 = time.time()
            with open(ROOT / "runs" / f"{name}.log", "w", encoding="utf-8") as f:
                rc = subprocess.call([py, "scripts/eval_shield.py", "--port", str(port), "--name", name, *args],
                                     cwd=ROOT, stdout=f, stderr=subprocess.STDOUT)
            print(f"{time.strftime('%H:%M')} {name} on {port}: exit {rc} in {time.time() - t0:.0f}s", flush=True)
            if rc != 0:
                # most likely this window died: give the job back (once) and retire the window
                tries[name] = tries.get(name, 0) + 1
                if tries[name] < 2:
                    jobs.put((name, args))
                print(f"{time.strftime('%H:%M')} port {port} retired after a failed job", flush=True)
                return

    threads = [threading.Thread(target=worker, args=(p,)) for p in parse_ports(a.ports)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    print(f"{time.strftime('%H:%M')} queue done", flush=True)


if __name__ == "__main__":
    main()
