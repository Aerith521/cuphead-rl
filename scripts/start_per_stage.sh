#!/usr/bin/env bash
# Start the four per-stage networks (scripts/train_per_stage.ps1) on the 8 running headless games, 2 each, 40 s apart
# so their workers do not all allocate at once; then wait for all of them. Logs: runs/salt_stageN_v1.log.
# FROM=--resume uses runs/salt_stageN_v1/latest.pt (after a crash); STAGES="1 3" starts only those.
cd "$(dirname "$0")/.." || exit 1
FROM=${FROM:---init}
STAGES=${STAGES:-1 2 3 4}
say() { echo "[$(date '+%m-%d %H:%M:%S')] $*"; }
declare -A PORTS=([1]=50556-50557 [2]=50558-50559 [3]=50560-50561 [4]=50562-50563)
pids=()
for s in $STAGES; do
  ck=""; [ "$FROM" = "--resume" ] && ck="-Ckpt runs/salt_stage${s}_v1/latest.pt"
  echo "=== started $(date '+%Y-%m-%d %H:%M:%S') stage $s on ${PORTS[$s]} ($FROM) ===" >> runs/salt_stage${s}_v1.log
  PYTHONUNBUFFERED=1 powershell -NoProfile -ExecutionPolicy Bypass -Command \
    "& .\scripts\train_per_stage.ps1 -Stage $s -Ports ${PORTS[$s]} -From '$FROM' $ck" >> runs/salt_stage${s}_v1.log 2>&1 &
  pids+=($!)
  say "stage $s: pid $! on ${PORTS[$s]}"
  sleep 40
done
for p in "${pids[@]}"; do wait "$p"; say "pid $p exited with $?"; done
