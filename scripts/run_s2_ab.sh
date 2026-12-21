#!/usr/bin/env bash
# Stage-2 A/B for the hit cut (scripts/train_s2_ab.ps1), 2026-12-16, chained so it starts once the games are free:
#   1. wait until salt_stage2_v1 has stopped (its --stop-at is 15:00);
#   2. wait for the research session's per-stage eval (runs/jobs_per_stage_eval.txt) to start and finish; if no eval
#      starts within EVAL_WAIT_MIN minutes, stop here without touching the games (someone else decides);
#   3. refuse to go on if any train_ppo / eval runs;
#   4. copy runs/salt_stage2_v1/latest.pt to runs/salt_s2ab_start/start.pt + args.json (kept if it exists: rerun-safe);
#   5. restart the 8 headless games (they have leaked ~1-1.4 GB each since 12-15 22:00; commit was 3.6 GB free at 13:50);
#   6. train ctrl on 50556-50559 and cut on 50560-50563 for HOURS hours (both stop at the same --stop-at);
#   7. evaluate start / ctrl / cut on stage 2 (runs/jobs_s2_ab_eval.txt), then print scripts/s2_ab_report.py.
# Crashed games are not restarted (the user wants no watchdog): a run goes on with the games it has left.
#   bash scripts/run_s2_ab.sh >> runs/s2_ab_chain.log 2>&1     DRY=1 bash scripts/run_s2_ab.sh  (only says what it would do)
cd "$(dirname "$0")/.." || exit 1
HOURS=${HOURS:-3}
SPEED=${SPEED:-380}                  # steps/s of one arm on 4 games: only sets how fast the lr decays
EVAL_WAIT_MIN=${EVAL_WAIT_MIN:-40}
DRY=${DRY:-0}
SKIP_WAIT=${SKIP_WAIT:-0}            # 1: skip steps 1-2 (e.g. after a reboot: salt_stage2_v1 stopped, no eval to wait for)
PORTS=50556-50563
START=runs/salt_s2ab_start/start.pt   # in its own folder with salt_stage2_v1's args.json: eval_shield takes the button
                                       # rules (--always-shoot / --no-lock) from the args.json next to a checkpoint

say() { echo "[$(date '+%m-%d %H:%M:%S')] $*"; }
ps1() { powershell -NoProfile -ExecutionPolicy Bypass "$@" | tr -d '\r'; }
count_run() { ps1 -File scripts/count_run.ps1 -Run "$1" | tail -1; }
count_py() {   # python processes whose command line matches the regex $1
  ps1 -Command "@(Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | Where-Object { \$_.CommandLine -match '$1' }).Count" | tail -1
}
mem() { ps1 -File scripts/mem_status.ps1; }   # commit limit, free commit, free RAM (GB)
listening() { netstat -an -p TCP | grep -cE ":(5055[6-9]|5056[0-3]) .*LISTEN"; }

say "=== stage-2 A/B chain: HOURS=$HOURS SPEED=$SPEED EVAL_WAIT_MIN=$EVAL_WAIT_MIN DRY=$DRY SKIP_WAIT=$SKIP_WAIT; memory now: $(mem)"

# 1. the current run
if [ "$SKIP_WAIT" = 1 ]; then say "SKIP_WAIT: not waiting for salt_stage2_v1 or the per-stage eval"
elif [ "$DRY" = 1 ]; then say "DRY: would wait for salt_stage2_v1 to stop (now $(count_run salt_stage2_v1) processes)"
else
  while [ "$(count_run salt_stage2_v1)" != "0" ]; do sleep 30; done
  say "salt_stage2_v1 has stopped: $(grep -E '^upd ' runs/salt_stage2_v1.log | tail -1 | cut -c1-120)"
fi

# 2. the research session's eval
if [ "$SKIP_WAIT" = 1 ]; then :
elif [ "$DRY" = 1 ]; then say "DRY: would wait up to $EVAL_WAIT_MIN min for run_eval_queue / eval_shield to start, then for it to end"
else
  seen=0
  for _ in $(seq 1 $((EVAL_WAIT_MIN * 2))); do
    [ "$(count_py 'run_eval_queue|eval_shield')" != "0" ] && { seen=1; break; }
    sleep 30
  done
  if [ "$seen" = 0 ]; then
    say "no eval started within $EVAL_WAIT_MIN min after salt_stage2_v1 stopped: not touching the games, A/B not started"
    exit 2
  fi
  say "per-stage eval running: waiting for it to end"
  idle=0
  while [ "$idle" -lt 3 ]; do   # 3 checks in a row (90 s) with no eval process
    if [ "$(count_py 'run_eval_queue|eval_shield')" = "0" ]; then idle=$((idle + 1)); else idle=0; fi
    sleep 30
  done
  say "per-stage eval has ended"
fi

# 3. nothing else on the games
busy=$(count_py 'train_ppo|run_eval_queue|eval_shield|record_')
if [ "$DRY" = 1 ]; then say "DRY: python processes on the games now: $busy (must be 0 at this point)"
elif [ "$busy" != "0" ]; then say "something else still uses python on the games ($busy processes): A/B not started"; exit 3; fi

# 4. the shared starting point
if [ -f "$START" ]; then say "keeping existing $START"
elif [ "$DRY" = 1 ]; then say "DRY: would copy runs/salt_stage2_v1/latest.pt to $START"
else mkdir -p "$(dirname "$START")" && cp runs/salt_stage2_v1/args.json "$(dirname "$START")/args.json" \
  && cp runs/salt_stage2_v1/latest.pt "$START" && say "copied runs/salt_stage2_v1/latest.pt ($(date -r runs/salt_stage2_v1/latest.pt '+%H:%M')) and args.json to $START"
fi

# 5. fresh games (KEEP_GAMES=1: keep them when all 8 already listen, e.g. just started after a reboot)
if [ "${KEEP_GAMES:-0}" = 1 ] && [ "$(listening)" -ge 8 ]; then say "KEEP_GAMES: all 8 games listen, not restarting them; memory: $(mem)"
elif [ "$DRY" = 1 ]; then say "DRY: would restart the 8 headless games on $PORTS"
else
  say "restarting the games; memory before: $(mem)"
  ps1 -File scripts/launch_games.ps1 -Ports $PORTS -Stop | tail -2
  sleep 15
  ps1 -File scripts/launch_games.ps1 -Ports $PORTS -Headless | tail -3
  for _ in $(seq 1 72); do [ "$(listening)" -ge 8 ] && break; sleep 5; done
  say "$(listening) of 8 games listening; memory after: $(mem)"
  [ "$(listening)" -ge 8 ] || { say "games did not all come up: A/B not started"; exit 4; }
fi

# 6. both arms, same stop time
STOP=$(date -d "+$HOURS hours" '+%Y-%m-%d %H:%M')
ANNEAL=$(awk -v h="$HOURS" -v s="$SPEED" 'BEGIN { printf "%d", h * 3600 * s / 0.95 }')
say "arms stop at $STOP, lr 3e-5 decaying to its floor over $ANNEAL steps"
if [ "$DRY" = 1 ]; then
  for a in "ctrl 50556-50559 0" "cut 50560-50563 4"; do set -- $a
    ps1 -Command "& .\scripts\train_s2_ab.ps1 -Arm $1 -Ports $2 -PinSlot $3 -StopAt '$STOP' -AnnealSteps $ANNEAL -DryRun"
  done
  say "DRY: would then evaluate with runs/jobs_s2_ab_eval.txt on $PORTS"; exit 0
fi
pids=()
for a in "ctrl 50556-50559 0" "cut 50560-50563 4"; do set -- $a
  echo "=== started $(date '+%Y-%m-%d %H:%M:%S') arm $1 on $2 from $START, stop $STOP ===" >> runs/salt_s2ab_$1.log
  PYTHONUNBUFFERED=1 powershell -NoProfile -ExecutionPolicy Bypass -Command \
    "& .\scripts\train_s2_ab.ps1 -Arm $1 -Ports $2 -PinSlot $3 -StopAt '$STOP' -AnnealSteps $ANNEAL" >> runs/salt_s2ab_$1.log 2>&1 &
  pids+=($!)
  say "arm $1: pid $! on $2"
  sleep 40
done
for p in "${pids[@]}"; do wait "$p"; say "pid $p exited with $?"; done
for a in ctrl cut; do say "$a: $(grep -E '^upd ' runs/salt_s2ab_$a.log | tail -1 | cut -c1-150)"; done

# 7. evaluation
if [ ! -f runs/salt_s2ab_ctrl/latest.pt ] || [ ! -f runs/salt_s2ab_cut/latest.pt ]; then
  say "an arm left no latest.pt: no eval"; exit 5
fi
.venv/Scripts/python.exe scripts/kick_fight.py $PORTS 2>&1 | tail -8
say "eval: runs/jobs_s2_ab_eval.txt"
.venv/Scripts/python.exe scripts/run_eval_queue.py runs/jobs_s2_ab_eval.txt --ports $PORTS >> runs/jobs_s2_ab_eval.out 2>&1
tail -3 runs/jobs_s2_ab_eval.out
.venv/Scripts/python.exe -I scripts/s2_ab_report.py
say "=== chain done"
