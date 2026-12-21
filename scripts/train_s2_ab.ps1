# Stage-2 A/B for the hit cut (OC-STORM, ICLR 2026, appendix E.5; train_ppo --hit-cut), 2026-12-16.
# Both arms start from the same checkpoint (salt_stage2_v1 at 15:00, copied to runs/salt_s2ab_start/start.pt) with --init
# (fresh optimizer, step count and reward scale), 4 games each, the same lr, the same time, and the stage-2 setup
# salt_stage2_v1 has now: 2 HP (1-hit budget), episode ends when stage 2 is cleared, rule shield stepping in on
# doomed steps with chance 0.2 (--s2-fade-steps 1: from the first step), doom penalty 0.7, room 1.0, proximity 2,120,
# shield imitation 1.0, no teacher loss (its weight had faded to 0 at 6M steps). They differ only in the hit reward:
#   ctrl: hit -3, death -10 (as salt_stage2_v1)
#   cut : --hit-cut, hit 0, death 0 (the paper's setting: a hit ends the value horizon, losing what comes after it
#         is the whole cost)
# Both: 50 critic-only updates first (the cut changes what the value means), lr 3e-5 decaying to its 5% floor.
#
#   & .\scripts\train_s2_ab.ps1 -Arm ctrl -Ports 50556-50559 -PinSlot 0 -StopAt "2026-12-16 18:40" -AnnealSteps 4300000
#   & .\scripts\train_s2_ab.ps1 -Arm cut  -Ports 50560-50563 -PinSlot 4 -StopAt "2026-12-16 18:40" -AnnealSteps 4300000
#   -DryRun: print the train_ppo command instead of running it
param([Parameter(Mandatory=$true)][ValidateSet("ctrl", "cut")][string]$Arm, [Parameter(Mandatory=$true)][string]$Ports,
      [Parameter(Mandatory=$true)][int]$PinSlot, [Parameter(Mandatory=$true)][string]$StopAt,
      [string]$AnnealSteps = "4300000", [string]$Init = "runs/salt_s2ab_start/start.pt", [switch]$DryRun)
$common = @("--init", $Init, "--env", "saltbaker", "--run-name", "salt_s2ab_$Arm", "--ports", $Ports, "--pin-slots", "8:$PinSlot",
  "--shield", "runs/dmap_v1/danger_map.pt", "--shield-motion", "runs/motion_v1/motion.pt", "--shield-device", "cuda",
  "--map-features", "--pit-features", "--shield-bc", "1.0", "--shield-pg-skip",
  "--always-shoot", "--no-lock", "--parry-bonus", "1.0", "--reset-speed", "4", "--live-starts", "0.8",
  "--lr", "3e-5", "--critic-warmup", "50", "--total-steps", "100000000", "--anneal-steps", $AnnealSteps,
  "--stop-at", $StopAt, "--snapshot-minutes", "60",
  "--stage-probs", "0,1,0,0", "--hp-choices", "2:2", "--end-after-stage", "2", "--proximity", "2,120", "--ent-coef", "0.003",
  "--s2-shield", "--s2-doom-penalty", "0.7", "--s2-room", "1.0", "--s2-fade-steps", "1", "--s2-fade-end", "0.2")
if ($Arm -eq "ctrl") { $own = @("--hit-penalty", "3.0", "--death-penalty", "10") }
else { $own = @("--hit-cut", "--hit-penalty", "0", "--death-penalty", "0") }
if ($DryRun) { "train_ppo.py " + (($common + $own) -join " "); exit 0 }
& .venv-gpu\Scripts\python.exe scripts/train_ppo.py @common @own
