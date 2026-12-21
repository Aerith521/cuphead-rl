#!/bin/bash
# Local overnight pipeline, night of 2026-12-14/15 (keeps the game windows busy until the 10:00 review).
#   1. waits for the v2 run (salt_s4_spec_v2, to 10M steps) to end
#   2. tests1: every hourly v2 snapshot + the final one at stage 4 with 4 HP (settled / live, 30 each);
#              Dreamer s4j / s4k at 4 HP (settled, live) and 9 HP live -> best v2 checkpoint; tells the server
#              which Dreamer is better (s4_swap.sh)
#   3. full:   best v2: 24 full fights (v6 for stages 1-3 + v2 for stage 4, 9 HP), 12 full fights with v2 alone,
#              stage 4 live at 2 and 3 HP -> HP on entering stage 4 (eval_shield's hp_enter_s4)
#   4. mix:    salt_mix_v1 = resume of the best v2: half the episodes full fights from stage 1 at 9 HP, half stage-4
#              starts with the HP drawn from the measured entry HP (1-3 if too few fights reached stage 4);
#              hit penalty 6 in stages 1-3, 3 in stage 4; stops by itself at 08:55
#   5. final:  the mix checkpoint vs the best v2 (4 HP, 2 HP, full fights both ways) + the server's newest Dreamers
# The current phase is in runs/overnight_phase (read by scripts/overnight_watch.sh); ports in runs/overnight_ports.
#   bash scripts/overnight_pipeline_20261215.sh
cd "$(dirname "$0")/.." || exit 1
PY=.venv/Scripts/python.exe; GPY=.venv-gpu/Scripts/python.exe
R=runs/salt_s4_spec_v2; V6=runs/salt_ppo_v6/latest.pt
phase() { echo "$1" > runs/overnight_phase; echo "$(date +%H:%M) phase $1"; }
ports() { cat runs/overnight_ports; }
training() { powershell -NoProfile -Command "if (Get-CimInstance Win32_Process -Filter \"Name = 'python.exe'\" | Where-Object { \$_.CommandLine -match 'train_ppo' }) { exit 0 } else { exit 1 }"; }
queue() { $PY scripts/run_eval_queue.py "$1" --ports "$(ports)"; }
SRV=${CUPHEAD_RL_SERVER:-gpu-server}   # ssh alias of the GPU server (~/.ssh/config)
srv() { ssh -o ConnectTimeout=20 -o BatchMode=yes "$SRV" "$@"; }
[ -f runs/overnight_ports ] || echo 50555-50558 > runs/overnight_ports

# ---- 1. wait for v2 -------------------------------------------------------------------------------------------
[ "$(cat runs/overnight_phase 2>/dev/null)" == "" ] && phase train_v2
# go on only once v2 reached its 10M steps (a crash is restarted by Claude; touch runs/overnight_force to go on anyway)
v2done() { [ "$(tail -1 $R/episodes.csv | cut -d, -f2)" -ge 9950000 ] || [ -f runs/overnight_force ]; }
while training || ! v2done; do sleep 60; done
echo "$(date +%H:%M) v2 training ended: $(tail -1 $R/episodes.csv | cut -d, -f1-2)"
cp $R/latest.pt $R/v2_final.pt

# ---- 2. tests1 ------------------------------------------------------------------------------------------------
phase tests1
J=runs/overnight_jobs_1.txt; : > $J; pre=()
for f in $(ls $R/v2_snap_*.pt | sort) $R/v2_final.pt; do
  b=$(basename $f .pt); p=t_$b; pre+=($p)
  echo "${p}_hp4_settled --policy $f --arms map --device cuda --until end --stage 3 --hp 4 --episodes 30" >> $J
  echo "${p}_hp4_live --policy $f --arms map --device cuda --until end --stage 3 --hp 4 --live --episodes 30" >> $J
done
for d in s4j s4k; do
  A=runs/dreamer_salt_$d/agent.pt; [ -f $A ] || { echo "no $A (not pulled yet)"; continue; }
  echo "dr_${d}_hp4_settled --policy $A --arms plain --until end --stage 3 --hp 4 --episodes 30" >> $J
  echo "dr_${d}_hp4_live --policy $A --arms plain --until end --stage 3 --hp 4 --live --episodes 30" >> $J
  echo "dr_${d}_live --policy $A --arms plain --until end --stage 3 --hp 9 --live --episodes 30" >> $J
done
echo "$(date +%H:%M) tests1: $(wc -l < $J) tests on $(ports)"
queue $J
BEST=$($PY scripts/s4_test_table.py --best "${pre[@]}"); BPT=$R/${BEST#t_}.pt
echo "$BEST" > runs/overnight_best_v2.txt; echo "$(date +%H:%M) best v2 checkpoint: $BEST ($BPT)"
DBEST=$($PY - <<'PYEOF'
import sys; sys.path.insert(0, "scripts")
from s4_test_table import stats
def key(d):
    s, l, n = (stats(f"dr_{d}_{t}") or {"wins": 0, "hits_min": 99} for t in ("hp4_settled", "hp4_live", "live"))
    return (s["wins"] + l["wins"], n["wins"], -n["hits_min"])
print(max(("s4j", "s4k"), key=key))
PYEOF
)
echo "$(date +%H:%M) better Dreamer: $DBEST -> server keeps its hit-12 branch, adds s4n (hit 18)"
echo "$DBEST" > runs/overnight_best_dreamer.txt
if [ "$DBEST" == "s4j" ]; then keep=dreamer_salt_s4l; else keep=dreamer_salt_s4m; fi
tested() { grep -q "=== summary" runs/dr_$1_live.log 2>/dev/null; }
if ! tested s4j || ! tested s4k; then
  # s4j / s4k were never pulled (the server refused ssh): nothing to compare, so both hit-12 branches go on
  echo "$(date +%H:%M) s4j / s4k not tested -> no swap; s4l and s4m both continue"
  echo "dreamer_salt_s4l dreamer_salt_s4m" > runs/overnight_server_runs.txt
else
  echo "$keep dreamer_salt_s4n" > runs/overnight_server_runs.txt
  if ! srv "bash ~/projects/cuphead-rl/scripts/s4_swap.sh $DBEST"; then
    echo "$(date +%H:%M) s4_swap failed (ssh refused?) -> s4l and s4m both continue"
    echo "dreamer_salt_s4l dreamer_salt_s4m" > runs/overnight_server_runs.txt
  fi
fi

# ---- 3. full fights with the best v2 --------------------------------------------------------------------------
phase full
J=runs/overnight_jobs_2.txt; : > $J
for s in 1 2 3 4; do echo "full_best_sw_$s --policy $V6 --policy-s4 $BPT --arms map --device cuda --until end --stage 0 --hp 9 --episodes 6 --seed $s" >> $J; done
for s in 1 2; do echo "full_best_alone_$s --policy $BPT --arms map --device cuda --until end --stage 0 --hp 9 --episodes 6 --seed $s" >> $J; done
for h in 2 3; do echo "${BEST}_hp${h}_live --policy $BPT --arms map --device cuda --until end --stage 3 --hp $h --live --episodes 30" >> $J; done
queue $J
LIST=$($PY - <<'PYEOF'
import csv, glob
v = []
for f in glob.glob("runs/full_best_sw_*/episodes.csv"):
    for r in csv.DictReader(open(f, encoding="utf-8")):
        h = r.get("hp_enter_s4", "")
        if h not in ("", None) and float(h) >= 1:
            v.append(int(float(h)))
print(",".join(str(h) for h in sorted(v)) if len(v) >= 8 else "1,2,3")
PYEOF
)
echo "$(date +%H:%M) stage-4 start HP for the mix (from the full fights' entry HP): $LIST"; echo "$LIST" > runs/overnight_mix_hp.txt

# ---- 4. mixed training ----------------------------------------------------------------------------------------
phase train_mix
$PY scripts/kick_fight.py "$(ports)"   # tests can leave a game outside the fight (scene 0 after a win)
STEP0=$($PY -c "import torch; print(torch.load('$BPT', map_location='cpu', weights_only=False)['state']['global_step'])" 2>/dev/null)
mkdir -p runs/salt_mix_v1
echo "$(date +%H:%M) salt_mix_v1 from $BPT (step $STEP0) on $(ports)"
CMD="$GPY scripts/train_ppo.py --env saltbaker --run-name salt_mix_v1 --resume $BPT --shield runs/dmap_v1/danger_map.pt \
 --shield-motion runs/motion_v1/motion.pt --shield-device cuda --map-features --pit-features --landing-features \
 --climb-reward 1.0 --shield-bc 1.0 --shield-pg-skip --ports $(ports) --stage-probs 1,0,0,1 --live-starts 0.8 \
 --hp-start 9 --hp-choices 4:$LIST --hit-penalty 3.0 --hit-penalty-stages 6,6,6,3 --alive-bonus 0.005 \
 --always-shoot --no-lock --parry-bonus 1.0 --reset-speed 4 --lr 1.5e-4 --total-steps $((STEP0 + 6000000))"
echo "$CMD" > runs/salt_mix_v1/cmd.txt   # restart after a crash: same command, --resume runs/salt_mix_v1/latest.pt
$CMD --stop-at "2026-12-15 08:55" > runs/salt_mix_v1/stdout.log 2>&1
echo "$(date +%H:%M) salt_mix_v1 ended (exit $?): $(tail -1 runs/salt_mix_v1/episodes.csv | cut -d, -f1-2)"
# a crash before 08:50 is the watchdog's to handle (Claude restarts training with the same command, phase stays)
while [ "$(cat runs/overnight_phase)" == "train_mix" ] && { training || [ $((10#$(date +%H%M))) -lt 850 ]; }; do sleep 60; done
cp runs/salt_mix_v1/latest.pt runs/salt_mix_v1/mix_final.pt

# ---- 5. final comparison --------------------------------------------------------------------------------------
phase final
M=runs/salt_mix_v1/mix_final.pt
J=runs/overnight_jobs_3.txt; : > $J
echo "mix_hp4_live --policy $M --arms map --device cuda --until end --stage 3 --hp 4 --live --episodes 30" >> $J
echo "mix_hp4_settled --policy $M --arms map --device cuda --until end --stage 3 --hp 4 --episodes 30" >> $J
for s in 1 2 3 4; do echo "full_mix_sw_$s --policy $V6 --policy-s4 $M --arms map --device cuda --until end --stage 0 --hp 9 --episodes 6 --seed $s" >> $J; done
for s in 1 2; do echo "full_mix_alone_$s --policy $M --arms map --device cuda --until end --stage 0 --hp 9 --episodes 6 --seed $s" >> $J; done
echo "mix_hp2_live --policy $M --arms map --device cuda --until end --stage 3 --hp 2 --live --episodes 30" >> $J
for r in $(cat runs/overnight_server_runs.txt); do
  mkdir -p runs/$r
  for k in 1 2 3; do
    scp -q "$SRV:projects/cuphead-rl/runs/$r/agent.pt" runs/$r/agent.pt && $PY -c "import torch; torch.load('runs/$r/agent.pt', map_location='cpu', weights_only=False)" 2>/dev/null && break
    sleep 30
  done
  [ -f runs/$r/agent.pt ] || continue
  t=${r#dreamer_salt_}
  echo "dr_${t}_live --policy runs/$r/agent.pt --arms plain --until end --stage 3 --hp 9 --live --episodes 30" >> $J
  echo "dr_${t}_hp4_live --policy runs/$r/agent.pt --arms plain --until end --stage 3 --hp 4 --live --episodes 30" >> $J
done
echo "$(date +%H:%M) final: $(wc -l < $J) tests"
queue $J
phase done
echo "$(date +%H:%M) pipeline done"
