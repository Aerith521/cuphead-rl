
# Stage-3 network v2 (2026-12-16): the stage-3 network salt_stage3_v1 (85.5% clears at 1 HP, still rising slowly)
# fine-tuned with a rule teacher, the way stage 2 was trained to pass.
#
# Why stage 3 still loses 15% at 1 HP: it was the only stage without a rule teacher, only the heatmap shield (a
# learned motion model), which cannot know where the bouncing body lands: on 1200 episodes the hits were the body
# 61% (65% of those it falling onto her, 25% the opening drop right above her, ~15% the brim at a landing), the
# cutter wheels 22%, the turrets' parting shots 17% (16 of 28 in the first 30 steps).
#
# The teacher now knows stage 3 (cuphead_rl/s3_predict.py, --s3-shield), read from the game code and fitted on the
# recordings (data/salt_stage3_v1): the body's drop at her x, its landing frame, the sprite's jump at the launch and
# its bounces (9 steps ahead p50/p90 0.2/0.5 px; constant velocity 500/1083), both directions while the side is
# not known yet; the wheels' 11-step wait, either side, turning at the edge (0/9 px); the parting shots aimed at
# her (0 px). Offline on 600 episodes it saw 70 of 71 stage-3 hits coming (a doomed press or no way out within
# 9 steps before), and calls a press doomed on 0.13% of the steps of episodes without a hit.
# So stage 2's teacher settings: safe-set imitation, the doom penalty -0.7 at the step whose buttons leave no way
# out, room shaping 1.0, the shield stepping in on doomed steps with a chance fading 1 -> 0.2; death -10 at 1 HP,
# hit -3, 50 critic-only updates first (new reward terms).
# The schedules are shorter than stage 2's (a fine-tune of a passing network, maybe 2 games for a few hours):
# teacher decay 3M, fade 2M, lr anneal 4M steps (~185 steps/s on 2 games = ~0.67M/h). Lengthen them for more games.
#
#   & .\scripts\train_stage3_rules.ps1 -Ports 50556-50557 -StopAt "2026-12-17 08:00"
#   resume: add -From '--resume' -Ckpt runs/salt_stage3_v2/latest.pt
#   another reward scheme: -Extra @('--flag', 'value', ...) (argparse: the last value wins)
param([Parameter(Mandatory=$true)][string]$Ports, [Parameter(Mandatory=$true)][string]$StopAt,
      [string]$From = "--init", [string]$Ckpt = "runs/salt_stage3_v1/latest.pt", [string]$RunName = "salt_stage3_v2",
      [string]$TeacherDecay = "3000000", [string]$FadeSteps = "2000000", [string]$AnnealSteps = "4000000",
      [string]$PinSlots = "8:4", [string[]]$Extra = @())
$args_ = @("--env", "saltbaker", "--run-name", $RunName, "--ports", $Ports, "--pin-slots", $PinSlots,
  "--shield", "runs/dmap_v1/danger_map.pt", "--shield-motion", "runs/motion_v1/motion.pt", "--shield-device", "cuda",
  "--map-features", "--pit-features", "--shield-bc", "1.0", "--shield-pg-skip",
  "--s3-shield", "--s2-teacher", "1.0", "--s2-teacher-decay", $TeacherDecay, "--s2-doom-penalty", "0.7", "--s2-room", "1.0",
  "--s2-fade-steps", $FadeSteps, "--s2-fade-end", "0.2",
  "--stage-probs", "0,0,1,0", "--hp-choices", "3:1", "--end-after-stage", "3", "--live-starts", "0.8",
  "--hit-penalty", "3.0", "--death-penalty", "10", "--proximity", "2,120", "--always-shoot", "--no-lock",
  "--parry-bonus", "1.0", "--ent-coef", "0.003", "--reset-speed", "4",
  "--lr", "1e-4", "--critic-warmup", "50", "--total-steps", "100000000", "--anneal-steps", $AnnealSteps,
  "--stop-at", $StopAt, "--snapshot-minutes", "60")
& .venv-gpu\Scripts\python.exe scripts/train_ppo.py $From $Ckpt @args_ @Extra
