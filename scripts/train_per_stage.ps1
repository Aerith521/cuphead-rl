# Four networks, one per Saltbaker stage (the user's plan, 2026-12-16 00:00; replaces salt_full_v1, which trained one
# network for stages 1-3). Each trains only its own stage, starting with its hit budget + 1 HP, so going over the
# budget is a death (-10): stage 1 at most 1 hit -> 2 HP, stage 2 at most 1 -> 2 HP, stage 3 no hit -> 1 HP, stage 4
# at most 1 -> 2 HP. The episode ends when the stage is cleared (stages 1-3: --end-after-stage) or the fight is won.
#
#   stage 1: from salt_full_v1 (its best stage 1), rule shield with s1_predict (--s1-shield) as teacher:
#            safe-set imitation, doom penalty, room shaping, intervention chance fading 1 -> 0.2 over 4M steps.
#   stage 2: from salt_s2_spec_v3, the same with s2_predict (--s2-shield).
#   stage 3: from salt_full_v1; heatmap shield (no rule shield for stage 3 yet).
#   stage 4: from the stage-4 expert runs/salt_s4_spec_v2/v2_snap_1215_0330.pt with its own inputs and rewards
#            (--landing-features, --climb-reward 1, --alive-bonus 0.005, ent 0.01) plus the death penalty;
#            Crackshot (the bridge cannot switch to Chaser yet).
# Learning: lr 1e-4 decaying to its 5% floor at -AnnealSteps (8M ~ 12 h x ~185 steps/s on 2 games), 50 critic-only
#   updates first, stop at -StopAt and save; a copy every hour (runs/<run>/snap_MMDD_HHMM.pt).
#
#   & .\scripts\train_per_stage.ps1 -Stage 1 -Ports 50556-50557
#   resume: & .\scripts\train_per_stage.ps1 -Stage 1 -Ports 50556-50557 -From '--resume' -Ckpt runs/salt_stage1_v1/latest.pt
param([Parameter(Mandatory=$true)][int]$Stage, [Parameter(Mandatory=$true)][string]$Ports, [string]$From = "--init",
      [string]$Ckpt = "", [string]$StopAt = "2026-12-16 12:00", [string]$AnnealSteps = "8000000",
      [string[]]$Extra = @())  # -Extra: more train_ppo args appended last (argparse: the last value wins), e.g. --pin-slots 8:0
# 8 games shared by 4 runs: each game gets the 4 CPUs it had with one run on all 8 (stage N: blocks 2N-2, 2N-1)
$common = @("--env", "saltbaker", "--run-name", "salt_stage${Stage}_v1", "--ports", $Ports, "--pin-slots", "8:$(2 * ($Stage - 1))",
  "--shield", "runs/dmap_v1/danger_map.pt", "--shield-motion", "runs/motion_v1/motion.pt", "--shield-device", "cuda",
  "--map-features", "--pit-features", "--shield-bc", "1.0", "--shield-pg-skip",
  "--hit-penalty", "3.0", "--death-penalty", "10", "--always-shoot", "--no-lock", "--parry-bonus", "1.0", "--reset-speed", "4",
  "--live-starts", "0.8", "--lr", "1e-4", "--critic-warmup", "50", "--total-steps", "100000000", "--anneal-steps", $AnnealSteps,
  "--stop-at", $StopAt, "--snapshot-minutes", "60")
$teacher = @("--s2-teacher", "1.0", "--s2-teacher-decay", "6000000", "--s2-doom-penalty", "0.7", "--s2-room", "1.0",
  "--s2-fade-steps", "4000000", "--s2-fade-end", "0.2")
switch ($Stage) {
  1 { $init = "runs/salt_full_v1/latest.pt"
      $own = @("--stage-probs", "1,0,0,0", "--hp-start", "2", "--hp-choices", "1:2", "--end-after-stage", "1",
               "--proximity", "2,120", "--ent-coef", "0.003", "--s1-shield") + $teacher }
  2 { $init = "runs/salt_s2_spec_v3/latest.pt"
      $own = @("--stage-probs", "0,1,0,0", "--hp-choices", "2:2", "--end-after-stage", "2",
               "--proximity", "2,120", "--ent-coef", "0.003", "--s2-shield") + $teacher }
  3 { $init = "runs/salt_full_v1/latest.pt"
      $own = @("--stage-probs", "0,0,1,0", "--hp-choices", "3:1", "--end-after-stage", "3",
               "--proximity", "2,120", "--ent-coef", "0.003") }
  4 { $init = "runs/salt_s4_spec_v2/v2_snap_1215_0330.pt"
      $own = @("--stage-probs", "0,0,0,1", "--hp-choices", "4:2", "--landing-features", "--climb-reward", "1.0",
               "--alive-bonus", "0.005", "--ent-coef", "0.01") }
  default { throw "-Stage must be 1-4" }
}
if (-not $Ckpt) { $Ckpt = $init }
& .venv-gpu\Scripts\python.exe scripts/train_ppo.py $From $Ckpt @common @own @Extra
