#!/usr/bin/env bash
# Copies <run>/latest.pt to <run>/<prefix>_snap_MMDD_HHMM.pt once an hour while a train_ppo run is alive.
#   bash scripts/hourly_snapshots.sh runs/salt_s2_spec_v1 s2
cd "$(dirname "$0")/.." || exit 1
RUN=$1; PFX=${2:-snap}
training() { powershell -NoProfile -Command "if (Get-CimInstance Win32_Process -Filter \"Name = 'python.exe'\" | Where-Object { \$_.CommandLine -match 'train_ppo' }) { exit 0 } else { exit 1 }"; }
sleep 3600
while training; do
  if [ -f "$RUN/latest.pt" ]; then
    f="$RUN/${PFX}_snap_$(date +%m%d_%H%M).pt"; cp "$RUN/latest.pt" "$f"
    echo "$(date +%H:%M) $f (step $(tail -1 $RUN/episodes.csv | cut -d, -f2))"
  fi
  sleep 3600
done
echo "$(date +%H:%M) training ended, no more snapshots"
