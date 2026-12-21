# Overnight 2026-12-15 -> 16 (salt_full_v1): the policy for stages 1-3 of the full fight; stage 4 stays with the
# stage-4 expert (runs/salt_s4_spec_v2/v2_snap_1215_0330.pt, eval_shield --policy-s4), which is why stage 4 is not
# trained here: one policy for all four stages (salt_mix_v1, 12-15) dropped the expert's stage 4 from 23/30 to 7/30.
#
# Why stages 1-3: with v6 in front of the stage-4 expert (192 full fights at 9 HP) the fight is won in stages 1-3.
#   HP taken into stage 4 -> win rate (v2_0330 / v2_final expert, 96 fights): 1 HP 0/13, 2: 2/10, 3: 6/10, 4: 13/20,
#   5: 9/10, 6+: 10/10. HP lost per stage: stage 1 2.2 (in ~40 s), stage 2 3.2, stage 3 0.8 (deaths: 20 in stage 2,
#   22 in stage 3). S2Shield (--s2-shield) cut stage 2 from 3.67 to 1.19 hits/min for v6; stage 1 is now the
#   largest leak, so most episodes start at stage 1.
#
# Episodes: start at stage 1 / 2 / 3 with weights 4 / 1 / 1 (80% of stage 2-3 starts play the stage's opening),
#   end the moment stage 4 begins (--end-after-stage 3), or at death.
#   HP: 9 at stage 1; stage-2 and stage-3 starts draw it from the lists below (about the HP real fights arrive with,
#   stage 3 down to 2 HP because that is where its deaths are).
# Reward: hit -3 per HP; stage clear +5; on reaching stage 4 also 20 x the win rate above for the HP left
#   (--clear-hp-bonus-stage 3: that clear only); death -10; proximity shaping 2 within 120 px; parry +1.
# Shields: S2Shield in stage 2, the heatmap shield in stages 1 and 3; the policy imitates their replacements
#   (--shield-bc 1.0) and the policy gradient skips those steps.
# Learning: from salt_s2_spec_v3 (4M steps of stage 2 with S2Shield, from v6); lr 1e-4 decaying linearly to 0 at
#   -TotalSteps (default 32M ~ the steps by 12:00 at ~500/s; the decay floors at 5%); 50 critic-only updates first;
#   stops at -StopAt (default 2026-12-16 12:00, the user's choice) and saves.
#   -AnnealSteps (empty = not passed = decay over -TotalSteps as above): decay over this many steps instead, so a
#   run with a large -TotalSteps ends by -StopAt and still reaches the low lr (the loop ends at total_steps).
#   Started 18:26 on 4 headless games from v6; paused 22:00 for the user's reboot (32 GB pagefile), then resumed
#   on 8 games if they fit (scripts/start_8games.sh) with -TotalSteps 100000000 and
#   -AnnealSteps = steps so far + seconds left until 12:00 x 700 (8 games) or x 450 (4 games).
#   A copy of the network every hour (runs/salt_full_v1/snap_MMDD_HHMM.pt) to pick the best one in the morning.
#
# Start (4 headless games first; training enters the fight itself):
#   powershell -ExecutionPolicy Bypass -File scripts/launch_games.ps1 -Ports 50556-50559 -Headless
#   & .\scripts\train_full_v1.ps1
# If the v3 eval (runs/jobs_v3_eval.txt) shows clear forgetting in stages 1/3 (full_v3_map_a/b reaching stage 4
#   in <= 68% vs v6's 83%, or clearly less boss damage before stage 4), or S2Shield stage 2 worse than v6's 1.19
#   hits/min by more than 2 SE, start from v6 instead:
#   & .\scripts\train_full_v1.ps1 -Ckpt runs/salt_ppo_v6/latest.pt
# Resume after a crash (after the 22:00 pause: pass the same -TotalSteps / -AnnealSteps as the last
#   "=== resumed" line of runs/salt_full_v1.log, or just run bash scripts/start_8games.sh again):
#   & .\scripts\train_full_v1.ps1 -From '--resume' -Ckpt runs/salt_full_v1/latest.pt -Ports 50556-50563 `
#       -TotalSteps 100000000 -AnnealSteps <steps so far + seconds left until 12:00 x 700>
# Morning eval: runs/jobs_full_v1_eval.txt (full fights with the stage-4 expert).
param([string]$From = "--init", [string]$Ckpt = "runs/salt_s2_spec_v3/latest.pt", [string]$Ports = "50556-50559",
      [string]$StopAt = "2026-12-16 12:00", [string]$TotalSteps = "32000000", [string]$AnnealSteps = "")
$anneal = @()
if ($AnnealSteps) { $anneal = @("--anneal-steps", $AnnealSteps) }
& .venv-gpu\Scripts\python.exe scripts/train_ppo.py --env saltbaker --run-name salt_full_v1 $From $Ckpt `
  --shield runs/dmap_v1/danger_map.pt --shield-motion runs/motion_v1/motion.pt --shield-device cuda --s2-shield `
  --map-features --pit-features --shield-bc 1.0 --shield-pg-skip --ports $Ports `
  --stage-probs 4,1,1,0 --live-starts 0.8 --hp-start 9 `
  --hp-choices "2:4,5,6,6,7,7,7,8,8,9;3:2,3,4,4,5,5,6,6,6,7,7,8,8,9" `
  --hit-penalty 3.0 --end-after-stage 3 `
  --clear-hp-bonus "0,0,3.4,10,12.6,18,19.4,19.8,20,20" --clear-hp-bonus-stage 3 --death-penalty 10 --proximity "2,120" `
  --alive-bonus 0 --always-shoot --no-lock --parry-bonus 1.0 --reset-speed 4 `
  --lr 1e-4 --critic-warmup 50 --ent-coef 0.003 --total-steps $TotalSteps --stop-at $StopAt --snapshot-minutes 60 @anneal
