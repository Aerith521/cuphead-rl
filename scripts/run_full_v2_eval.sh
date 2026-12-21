#!/usr/bin/env bash
# Full-fight eval of the four per-stage networks (runs/jobs_full_v2_eval.txt), after stage 1's training stops at
# 2026-12-17 12:00:
#   1. wait until no train_ppo runs (stage 1 stops itself after its first update past 12:00);
#   2. fix the networks as stage1_final / stage3_final / stage4_final (args.json stays beside them);
#   3. start the games of 50556-50563 that are not running (50559 crashed at 02:07), wait until all listen,
#      put them back in the fight;
#   4. run the 8 jobs, one per game.
#   bash scripts/run_full_v2_eval.sh >> runs/full_v2_eval_chain.log 2>&1
cd "$(dirname "$0")/.." || exit 1
PORTS=50556-50563
say() { echo "[$(date '+%m-%d %H:%M:%S')] $*"; }
count_py() { powershell -NoProfile -Command "@(Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | Where-Object { \$_.CommandLine -match '$1' }).Count" | tr -d '\r'; }

say "waiting for the training runs to stop"
while [ "$(count_py train_ppo)" != "0" ]; do sleep 20; done
say "no train_ppo left"
grep -E "^upd " runs/salt_stage1_v2.log | tail -1 | cut -c1-200
cp runs/salt_stage1_v2/latest.pt runs/salt_stage1_v2/stage1_final.pt
cp runs/salt_stage3_v2/latest.pt runs/salt_stage3_v2/stage3_final.pt
cp runs/salt_stage4_v2/latest.pt runs/salt_stage4_v2/stage4_final.pt
ls -la runs/salt_stage1_v2/stage1_final.pt runs/salt_stage3_v2/stage3_final.pt runs/salt_stage4_v2/stage4_final.pt

powershell -NoProfile -ExecutionPolicy Bypass -File scripts/launch_games.ps1 -Ports $PORTS -Headless | grep -v "already running"
for i in $(seq 1 60); do
  n=$(powershell -NoProfile -Command "@(Get-NetTCPConnection -State Listen -ErrorAction SilentlyContinue | Where-Object { \$_.LocalPort -ge 50556 -and \$_.LocalPort -le 50563 }).Count" | tr -d '\r')
  [ "$n" = "8" ] && break; sleep 5
done
say "$n of 8 games listen"
.venv/Scripts/python.exe scripts/kick_fight.py $PORTS 2>&1 | tail -8
say "eval: runs/jobs_full_v2_eval.txt on $PORTS"
.venv/Scripts/python.exe scripts/run_eval_queue.py runs/jobs_full_v2_eval.txt --ports $PORTS
say "eval done"
