#!/bin/bash
# Overnight watchdog (asked for by the user for the night of 2026-12-14/15). Follows the phase that
# scripts/overnight_pipeline_20261215.sh writes to runs/overnight_phase:
#   train_v2 / train_mix: train_ppo alive, episodes.csv growing, every port finishing episodes, step rate >= 250/s
#   tests1 / full / final: the pipeline alive, eval logs still being written, no window retired by the test queue
#   all phases: game ports listening, disk; server runs listed in runs/overnight_server_runs.txt (one ssh per check)
# Healthy -> one line in the .log. A problem -> a line in the .md incident file, then exit (the exit wakes Claude,
# who handles it and starts this again); phase "done" -> exit too. Also: hourly copies of the training checkpoint,
# and pulls s4j / s4k once both are DONE (the pipeline tests them).
#   bash scripts/overnight_watch.sh [first-delay-seconds]
cd "$(dirname "$0")/.." || exit 1
LOG=runs/overnight_watch_20261215.log
MD=runs/overnight_watch_20261215.md
STATE=runs/overnight_watch_state
MIN_RATE=250
PERIOD=600
PY=.venv/Scripts/python.exe
touch $STATE
get() { grep "^$1=" $STATE | tail -1 | cut -d= -f2; }
put() { grep -v "^$1=" $STATE > $STATE.tmp; echo "$1=$2" >> $STATE.tmp; mv $STATE.tmp $STATE; }
say() { echo "$(date '+%m-%d %H:%M') $*" >> $LOG; }
event() {   # $1 = ANOMALY | DONE, rest = details
  local kind=$1; shift
  say "EVENT $kind: $*"
  printf -- "- **%s %s** %s\n" "$(date '+%m-%d %H:%M')" "$kind" "$*" >> $MD
  echo "EVENT $kind: $*"
  exit 0
}
training() { powershell -NoProfile -Command "if (Get-CimInstance Win32_Process -Filter \"Name = 'python.exe'\" | Where-Object { \$_.CommandLine -match 'train_ppo' }) { exit 0 } else { exit 1 }"; }
pipeline() { powershell -NoProfile -Command "if (Get-CimInstance Win32_Process -Filter \"Name = 'bash.exe'\" | Where-Object { \$_.CommandLine -match 'overnight_pipeline' }) { exit 0 } else { exit 1 }"; }
listening() { powershell -NoProfile -Command "(Get-NetTCPConnection -State Listen -ErrorAction SilentlyContinue | Where-Object { \$_.LocalPort -ge 50555 -and \$_.LocalPort -le 50560 }).LocalPort -join ' '"; }
portlist() { local out=() part p; for part in $(tr ',' ' ' < runs/overnight_ports); do
  if [[ $part == *-* ]]; then for ((p=${part%-*}; p<=${part#*-}; p++)); do out+=($p); done; else out+=($part); fi; done; echo "${out[@]}"; }

say "watchdog started (phase $(cat runs/overnight_phase 2>/dev/null), ports $(portlist))"
sleep ${1:-0}   # optional delay before the first check (after a restart, let the games reconnect first)
while true; do
  ph=$(cat runs/overnight_phase 2>/dev/null); ports=($(portlist)); msg=""; extra=""
  [ "$ph" == "done" ] && event DONE "pipeline finished: all tests done"
  [ "$(get lastph)" != "$ph" ] && { put lastph "$ph"; put phase_t $(date +%s); say "phase now $ph"; }
  ph_age=$(( $(date +%s) - $(get phase_t) ))
  pipeline || event ANOMALY "the overnight pipeline script is not running (phase $ph)"
  case $ph in
  train_v2|train_mix)
    if [ $ph == train_v2 ]; then RUN=runs/salt_s4_spec_v2; DATA=data/salt_s4_spec_v2; snap=v2_snap; agemax=300
    else RUN=runs/salt_mix_v1; DATA=data/salt_mix_v1; snap=mix_snap; agemax=600; fi
    CSV=$RUN/episodes.csv; step=$(tail -1 $CSV 2>/dev/null | cut -d, -f2)
    if ! training; then
      sleep 120; [ "$(cat runs/overnight_phase)" != "$ph" ] && continue   # the pipeline moved on: fine
      training || {
        [ $ph == train_v2 ] && [ "${step:-0}" -ge 9950000 ] && continue
        [ $ph == train_mix ] && [ $((10#$(date +%H%M))) -ge 850 ] && continue
        event ANOMALY "train_ppo is not running in phase $ph (last episode at step $step)"; }
    fi
    age=$(( $(date +%s) - $(stat -c %Y $CSV 2>/dev/null || date +%s) ))
    [ $ph_age -gt 900 ] && [ $(find $DATA -name "*.npz" -mmin -10 2>/dev/null | wc -l) -eq 0 ] &&       event ANOMALY "phase $ph for $((ph_age / 60)) min but no episode in the last 10 min (games not in the fight?)"
    [ $age -gt $agemax ] && event ANOMALY "$CSV not updated for ${age}s (trainer hung?) at step $step"
    rate=$(tail -3000 $CSV | awk -F, -v span=$PERIOD '
        NR>0 && $2 ~ /^[0-9]+$/ {n++; w[n]=$3; s[n]=$2} END { if (n<2) {print -1; exit}; W=w[n]; f=0
         for (i=n; i>=1; i--) { if (w[i] < W-span) break; if (i<n && s[i] > s[i+1]) break; f=i }
         if (f==0 || w[n]-w[f] < 300) print -1; else printf "%d", (s[n]-s[f])/(w[n]-w[f]) }')
    [ "$rate" -ge 0 ] && [ "$rate" -lt $MIN_RATE ] && event ANOMALY "step rate ${rate}/s over the last 10 min (< $MIN_RATE) at step $step"
    up=" $(listening) "; counts=()
    for p in "${ports[@]}"; do
      n=$(find $DATA -name "*_p${p}_*.npz" -mmin -10 2>/dev/null | wc -l); counts+=($n); msg="$msg p$p:$n"
      [[ "$up" != *" $p "* ]] && event ANOMALY "game on port $p is gone (not listening);$msg"
      [ $n -eq 0 ] && [ -f $CSV ] && [ $age -lt 900 ] && \
        [ $(find $DATA -name "*.npz" -mmin -10 | wc -l) -gt 0 ] && event ANOMALY "port $p finished no episode in 10 min (game frozen or out of the fight?);$msg"
    done
    med=$(printf "%s\n" "${counts[@]}" | sort -n | awk '{a[NR]=$1} END {print a[int((NR+1)/2)]}'); slow=""
    for i in "${!ports[@]}"; do [ $med -ge 8 ] && [ $((counts[i] * 10)) -lt $((med * 6)) ] && slow="$slow ${ports[i]}"; done
    if [ -n "$slow" ]; then
      [ "$(get slow)" == "$slow" ] && event ANOMALY "window(s)$slow much slower than the others two checks running;$msg"
      put slow "$slow"; say "WARN slow window(s)$slow;$msg"
    else put slow ""; fi
    newest=$(ls -t $RUN/${snap}_*.pt 2>/dev/null | head -1)
    if [ -f $RUN/latest.pt ] && { [ -z "$newest" ] || [ $(( $(date +%s) - $(stat -c %Y $newest) )) -ge 3540 ]; }; then
      cp $RUN/latest.pt $RUN/${snap}_$(date +%m%d_%H%M).pt && say "snapshot ${snap}_$(date +%m%d_%H%M).pt (step $step)"
    fi
    extra="step $step, ${rate}/s, eps/10min$msg" ;;
  tests1|full|final)
    up=" $(listening) "
    for p in "${ports[@]}"; do [[ "$up" != *" $p "* ]] && event ANOMALY "game on port $p is gone (not listening) during $ph"; done
    nl=$(ls -t runs/*.log | grep -v overnight | head -1); lage=$(( $(date +%s) - $(stat -c %Y $nl) ))
    [ $lage -gt 900 ] && event ANOMALY "no eval log written for ${lage}s during $ph (newest $nl)"
    ret=$(grep -c "retired" runs/overnight_pipeline.log 2>/dev/null); ret=${ret:-0}; r0=$(get retired); r0=${r0:-0}
    [ $ret -gt $r0 ] && { put retired $ret; event ANOMALY "the test queue retired a window after a failed job: $(grep retired runs/overnight_pipeline.log | tail -1)"; }
    extra="$(grep -c " exit " runs/overnight_pipeline.log) test jobs finished so far, newest log $nl" ;;
  *) extra="phase '$ph'" ;;
  esac
  free_gb=$(df -BG /c | tail -1 | awk '{print $4}' | tr -d G)
  [ $free_gb -lt 5 ] && event ANOMALY "only ${free_gb} GB free on C:"
  # ---- server --------------------------------------------------------------------------------------------
  # the server bans an address that connects too often (12-12 and 12-14: ~2 h): one ssh every 30 min at most
  runs_srv=$(cat runs/overnight_server_runs.txt 2>/dev/null); srv=" server: next check later"; last=$(get last_srv)
  if [ -n "$runs_srv" ] && [ $(( $(date +%s) - ${last:-0} )) -ge 1740 ]; then
    put last_srv $(date +%s); srv=""
    if out=$(ssh -o ConnectTimeout=20 -o BatchMode=yes "${CUPHEAD_RL_SERVER:-gpu-server}" "bash ~/projects/cuphead-rl/scripts/watch_probe.sh $runs_srv" 2>&1); then
      k=$(get sshfail); [ "${k:-0}" -ge 2 ] && printf -- "- %s ssh to the server works again (after %s refused checks)\n" "$(date '+%m-%d %H:%M')" "$k" >> $MD
      put sshfail 0; done_jk=0; pend=""
      while read -r tag name d lage s; do
        [ "$tag" != "RUN" ] && continue
        t=${name#dreamer_salt_}
        if [ "$lage" == "NA" ]; then srv="$srv $t:pending"; pend="$pend $t"; continue; fi
        srv="$srv $t:$s"
        if [ "$d" == "-" ]; then
          [ "$lage" -gt 900 ] && event ANOMALY "server $name: train.log not written for ${lage}s (step $s)"
        elif [ "$d" == "exit_0" ]; then [[ $t == s4j || $t == s4k ]] && done_jk=$((done_jk + 1)); srv="$srv(done)"
        else event ANOMALY "server $name ended with $d (step $s)"; fi
      done <<< "$out"
      if [ $done_jk -eq 2 ] && [ "$(get pulled)" != "1" ]; then
        for r in dreamer_salt_s4j dreamer_salt_s4k; do
          $PY scripts/sync_server.py --no-code --pull $r >> $LOG 2>&1
          scp -q "${CUPHEAD_RL_SERVER:-gpu-server}:projects/cuphead-rl/runs/$r/agent_*.pt" runs/$r/ >> $LOG 2>&1
        done
        if [ -f runs/dreamer_salt_s4j/agent.pt ] && [ -f runs/dreamer_salt_s4k/agent.pt ]; then
          put pulled 1; say "server: s4j and s4k DONE, pulled to runs/ (with snapshots)"
          printf -- "- %s server s4j / s4k finished (exit 0) and pulled to runs/\n" "$(date '+%m-%d %H:%M')" >> $MD
        fi
      fi
      if [ "$(get pulled)" == "1" ] && [ -n "$pend" ]; then
        [ "$(get pending)" == "$pend" ] && event ANOMALY "server run(s)$pend still not started two checks after they should have"
        put pending "$pend"
      else put pending ""; fi
    else
      k=$(get sshfail); k=$(( ${k:-0} + 1 )); put sshfail $k; srv="ssh failed ($k in a row)"
      [ $k -eq 2 ] && printf -- "- %s ssh to the server refused twice (%s): probably its rate-limit ban; the server jobs run on their own, checks go on every 30 min\n" "$(date '+%m-%d %H:%M')" "$(echo "$out" | tail -1)" >> $MD
    fi
  fi
  say "ok [$ph] $extra, C: ${free_gb} GB |$srv"
  sleep $PERIOD
done
