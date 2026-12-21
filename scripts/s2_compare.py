"""Summarize eval_shield logs of stage-2 tests: hits per episode / minute, clear rate, shield use, dashes.

    uv run python scripts/s2_compare.py s2_v6_base s2_v6_s2shield      # log name prefixes under runs/
"""
import glob
import re
import sys

import numpy as np

PAT = re.compile(r"ep +\d+ \[\w+ *\] +(\d+)s in stage 1, +(\d+) hits .*?boss dealt (\d+)%, (\w+), shield used (\d+)%, "
                 r"(\d+) parries.*?(\d+) dashes/min")

for prefix in sys.argv[1:]:
    rows = []
    # only <prefix>_<job number>.log: the glob alone also matched renamed old batches (<prefix>_1.motionv2.log)
    own = re.compile(re.escape(prefix) + r"_\d+\.log$")
    for f in sorted(f for f in glob.glob(f"runs/{prefix}_*.log") if own.search(f)):
        for line in open(f, encoding="utf-8", errors="ignore"):
            m = PAT.search(line)
            if m:
                rows.append([float(m.group(1)), float(m.group(2)), float(m.group(3)), m.group(4) == "cleared",
                             float(m.group(5)), float(m.group(6)), float(m.group(7))])
    if not rows:
        print(f"{prefix}: no episodes")
        continue
    R = np.array(rows, dtype=float)
    sec, hits = R[:, 0], R[:, 1]
    per = hits / sec * 60
    print(f"{prefix:22s}: {len(R)} eps, hits/ep {hits.mean():.2f}, hits/min {hits.sum() / sec.sum() * 60:.2f} "
          f"(+- {per.std(ddof=1) / np.sqrt(len(per)):.2f}), stage {sec.mean():.0f}s, cleared {R[:, 3].mean():.0%}, "
          f"shield used {R[:, 4].mean():.0f}%, parries/ep {R[:, 5].mean():.2f}, dashes/min {R[:, 6].mean():.0f}, "
          f"<=1 hit {np.mean(hits <= 1):.0%}, <=2 hits {np.mean(hits <= 2):.0%}")
