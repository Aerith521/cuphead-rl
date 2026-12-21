#!/usr/bin/env bash
# Expert full-fight eval of the four per-stage networks (runs/jobs_full_v2_expert.txt), 2026-12-17:
#   1. refuse if a train / eval already uses 50556-50563;
#   2. restart those 8 headless games (a game already in a fight keeps its difficulty: enter_fight returns at once),
#      wait until all listen, send each into the Saltbaker fight on Expert (save slot 2, mode 2) and check the mode;
#   3. run the 8 jobs, one per game.
#   bash scripts/run_full_v2_expert.sh >> runs/full_v2_expert_chain.log 2>&1
cd "$(dirname "$0")/.." || exit 1
PORTS=50556-50563
say() { echo "[$(date '+%m-%d %H:%M:%S')] $*"; }
busy=$(powershell -NoProfile -Command "@(Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | Where-Object { \$_.CommandLine -match 'train_ppo|run_eval_queue' -or (\$_.CommandLine -match 'eval_shield' -and \$_.CommandLine -notmatch '--port 50555') }).Count" | tr -d '\r')
[ "$busy" != "0" ] && { say "$busy train / eval processes use the games: not starting"; exit 1; }

say "restarting games $PORTS"
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/launch_games.ps1 -Ports $PORTS -Stop
sleep 8
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/launch_games.ps1 -Ports $PORTS -Headless | grep -c "started pid" | sed 's/^/started games: /'
for i in $(seq 1 60); do
  n=$(powershell -NoProfile -Command "@(Get-NetTCPConnection -State Listen -ErrorAction SilentlyContinue | Where-Object { \$_.LocalPort -ge 50556 -and \$_.LocalPort -le 50563 }).Count" | tr -d '\r')
  [ "$n" = "8" ] && break; sleep 5
done
say "$n of 8 games listen; entering Expert"
.venv/Scripts/python.exe - <<'EOF' || exit 1
from cuphead_rl import protocol as P
from cuphead_rl.client import CupheadClient
from cuphead_rl.train_envs import enter_fight
bad = 0
for port in range(50556, 50564):
    c = CupheadClient(port=port)
    ob = enter_fight(c, c.observe(), True, True, 2, 2, f" on {port}")
    mode = int(ob[P.I_MODE])
    print(f"{port}: scene {int(ob[P.I_SCENE])}, mode {mode} ({'Expert' if mode == 2 else 'NOT Expert'})", flush=True)
    bad += mode != 2
    c.close()
raise SystemExit(1 if bad else 0)
EOF
say "eval: runs/jobs_full_v2_expert.txt on $PORTS"
.venv/Scripts/python.exe scripts/run_eval_queue.py runs/jobs_full_v2_expert.txt --ports $PORTS
say "eval done"
