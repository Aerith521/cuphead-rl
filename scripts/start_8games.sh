#!/bin/bash
# After the 2026-12-15 22:00 pause + reboot (the user restarts so a 32 GB pagefile takes effect, then wants 8 headless
# games with the GPU shields until 12:00): starts the games and resumes salt_full_v1 on 8 games if the commit limit
# allows it, else on 4. Guards an 8-game run and falls back to 4 games once if memory runs short, it stalls or dies
# early, or it is not 10% faster than the 4-game run was. lr: decays to its floor by about 12:00 (anneal steps =
# steps so far + seconds left x 700 on 8 games, x 450 on 4; the research session's choice), the run ends by --stop-at. Never restarts crashed games (the user wants no watchdog).
#   bash scripts/start_8games.sh          DRY=1 bash scripts/start_8games.sh  (only says what it would do)
cd "$(dirname "$0")/.." || exit 1
RUN=${RUN:-salt_full_v1}
LOG=runs/$RUN.log
CK=runs/$RUN/latest.pt
END=$(date -d "2026-12-16 12:00" +%s)
PORTS4=50556-50559
EXTRA=50560-50563
PORTS8=50556-50563

say() { echo "[$(date '+%m-%d %H:%M:%S')] $*"; }
mem() { powershell -NoProfile -ExecutionPolicy Bypass -File scripts/mem_status.ps1 | tr -d '\r'; }   # limit, free commit, free RAM (GB)
gpu() { nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader 2>/dev/null | tr -d '\r'; }
lt() { awk -v a="$1" -v b="$2" 'BEGIN { exit !(a < b) }'; }
running() { powershell -NoProfile -ExecutionPolicy Bypass -File scripts/count_run.ps1 -Run "$RUN" | tr -d '\r'; }
last_step() { grep -E '^upd ' "$LOG" | tail -1 | awk '{ for (i = 1; i <= NF; i++) if ($i == "step") print $(i + 1) }'; }
# overall steps/s (2048 / (collect + update)) of every update after the line containing $1 (or of the whole log)
speeds() { awk -v m="$1" 'm != "" && index($0, m) { on = 1; next }
  (m == "" || on) && /^upd / { c = u = 0; for (i = 1; i <= NF; i++) { if ($i == "collect") c = $(i + 1); if ($i == "update") u = $(i + 1) }
    sub(/s$/, "", c); sub(/s$/, "", u); if (c + u > 0) printf "%.0f\n", 2048 / (c + u) }' "$LOG"; }
median() { sort -n | awk '{ a[NR] = $1 } END { if (NR) print a[int((NR + 1) / 2)]; else print 0 }'; }
listening() { netstat -an -p TCP | grep -cE ":($1) .*LISTEN"; }   # $1: port regex
games() {   # $1 ports, $2 port regex, $3 how many: start headless games, wait until they listen
  powershell -NoProfile -ExecutionPolicy Bypass -File scripts/launch_games.ps1 -Ports "$1" -Headless 2>&1 | tr -d '\r' | tail -4
  for _ in $(seq 1 72); do [ "$(listening "$2")" -ge "$3" ] && return 0; sleep 5; done
  return 1
}
wait_ckpt() {   # until the next checkpoint (every 5 updates, written atomically); 1 if none within 5 min
  local t0; t0=$(stat -c %Y "$CK")
  for _ in $(seq 1 300); do [ "$(stat -c %Y "$CK")" -gt "$t0" ] && return 0; sleep 1; done
  return 1
}
stop_run() { powershell -NoProfile -ExecutionPolicy Bypass -File scripts/stop_run.ps1 -Run "$RUN" | tr -d '\r'; sleep 3; }
TPID=""
start_run() {   # $1 ports, $2 anneal steps (lr reaches its 5% floor there; the run itself ends by --stop-at), $3 marker
  echo "=== $3 ===" >> "$LOG"
  PYTHONUNBUFFERED=1 powershell -NoProfile -ExecutionPolicy Bypass -Command "& .\scripts\train_full_v1.ps1 -From '--resume' -Ckpt runs/$RUN/latest.pt -Ports $1 -TotalSteps 100000000 -AnnealSteps $2" >> "$LOG" 2>&1 &
  TPID=$!
  say "started: $3 (--anneal-steps $2)"
}
P4RE="5055[6-9]"
P8RE="5055[6-9]|5056[0-3]"

[ "$(running)" -gt 0 ] && { say "$RUN is already running: not starting another"; exit 1; }
read -r LIM CFREE RFREE <<< "$(mem)"
REF4=$(speeds "" | tail -20 | median)
say "commit limit $LIM GB, commit free $CFREE GB, free RAM $RFREE GB; GPU $(gpu); 4-game speed before the pause $REF4 steps/s; last: $(grep -E '^upd ' "$LOG" | tail -1 | cut -c1-30)"
MODE=8
if lt "$LIM" 58; then MODE=4; say "commit limit $LIM GB < 58 (pagefile not enlarged): 4 games"; fi
[ -n "$DRY" ] && { say "DRY: would start $MODE games and resume"; exit 0; }

if [ "$MODE" = 8 ]; then
  games "$PORTS8" "$P8RE" 8 || say "only $(listening "$P8RE")/8 games listening after 6 min"
  read -r LIM CFREE RFREE <<< "$(mem)"
  say "games listening: $(listening "$P8RE")/8; commit free $CFREE GB, free RAM $RFREE GB"
  # 8 CUDA workers commit ~2.7 GB each and the learner ~2 GB
  if [ "$(listening "$P8RE")" -lt 8 ] || lt "$CFREE" 27 || lt "$RFREE" 5; then
    say "not enough room or games for 8: 4 games"
    powershell -NoProfile -ExecutionPolicy Bypass -File scripts/launch_games.ps1 -Ports $EXTRA -Stop 2>&1 | tr -d '\r' | tail -2
    MODE=4
  fi
fi
if [ "$MODE" = 4 ]; then
  [ "$(listening "$P4RE")" -ge 4 ] || games "$PORTS4" "$P4RE" 4 || { say "only $(listening "$P4RE")/4 games listening: not starting"; exit 1; }
  S=$(last_step); S=${S:-0}
  start_run $PORTS4 $(( S + (END - $(date +%s)) * 450 )) "resumed $(date '+%Y-%m-%d %H:%M:%S') on 4 games ($PORTS4, start_8games.sh)"
  wait "$TPID"; rc=$?
  say "4-game run exited with $rc ($(grep -E '^upd ' "$LOG" | tail -1 | cut -c1-30)); memory: $(mem)"
  exit 0
fi

S=$(last_step); S=${S:-0}
M8="resumed $(date '+%Y-%m-%d %H:%M:%S') on 8 games ($PORTS8, start_8games.sh)"
start_run $PORTS8 $(( S + (END - $(date +%s)) * 700 )) "$M8"

fallback() {   # once: back to 4 games, then no more guarding
  say "FALLBACK to 4 games: $1"
  if [ "$(running)" -gt 0 ]; then wait_ckpt || say "no checkpoint within 5 min"; stop_run; fi
  wait "$TPID" 2>/dev/null
  powershell -NoProfile -ExecutionPolicy Bypass -File scripts/launch_games.ps1 -Ports $EXTRA -Stop 2>&1 | tr -d '\r' | tail -2
  S=$(last_step); S=${S:-0}
  start_run $PORTS4 $(( S + (END - $(date +%s)) * 450 )) "resumed $(date '+%Y-%m-%d %H:%M:%S') on 4 games ($PORTS4) after: $1"
  wait "$TPID"; rc=$?
  say "4-game run exited with $rc ($(grep -E '^upd ' "$LOG" | tail -1 | cut -c1-30)); memory: $(mem)"
  exit 0
}
T0=$(date +%s); checked=0; low=0
while kill -0 "$TPID" 2>/dev/null; do
  sleep 20
  now=$(date +%s)
  read -r LIM CFREE RFREE <<< "$(mem)"
  if lt "$CFREE" 2 || lt "$RFREE" 0.8; then low=$((low + 1)); else low=0; fi
  [ "$low" -ge 2 ] && fallback "memory short (commit free $CFREE GB, free RAM $RFREE GB)"
  n=$(speeds "$M8" | wc -l)
  [ "$n" -eq 0 ] && [ $((now - T0)) -gt 600 ] && fallback "no update within 10 min on 8 games"
  if [ "$checked" -eq 0 ] && [ "$n" -ge 25 ]; then
    checked=1
    S8=$(speeds "$M8" | sed -n '6,25p' | median)
    say "8-game speed (median of updates 6-25): $S8 steps/s vs 4 games $REF4; commit free $CFREE GB, free RAM $RFREE GB, GPU $(gpu)"
    lt "$S8" "$(awk -v r="$REF4" 'BEGIN { print r * 1.1 }')" && fallback "8 games not faster ($S8 vs $REF4 steps/s)"
  fi
  [ $((now - T0)) -gt 1800 ] && sleep 40   # after the first half hour: about once a minute
done
wait "$TPID"; rc=$?
[ "$(date +%s)" -lt $((END - 300)) ] && fallback "the 8-game run exited at $(date '+%H:%M') with $rc"
say "8-game run finished with $rc ($(grep -E '^upd ' "$LOG" | tail -1 | cut -c1-30)); memory: $(mem)"
