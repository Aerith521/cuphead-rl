
# Stage-4 network v2 (2026-12-16): trained the way stage 2 was trained to pass (91% from 2 HP), with Chaser.
#
# Why the stage-4 expert (runs/salt_s4_spec_v2) fails from 2 HP: it learned with 4-6 HP, no death penalty and only
# the heatmap shield (a learned motion model, inaccurate on the platforms), so a hit was cheap and a bad dash got its
# blame seconds later. 49% of its hits are the salt pillars (85% of those while dashing), 38% the pit, 11% the heart.
# salt_stage4_v1 copied only "2 HP + death -10" from stage 2, without stage 2's rule teacher, and collapsed (4-9%).
#
# What stage 2 had and v1 did not: the rule shield as a teacher (cuphead_rl/s2_shield.S2Shield). For stage 4 it now
# knows the game's last-stage rules (cuphead_rl/s4_rules.py, --s4-shield): her exact movement on the sinking
# platforms (with the floor in the first ~5 s), the pit line, the pillars, the heart flying and bouncing, and her
# parry circle (radius 80, PARRY_DX/DY) - dashing into the pink heart is a parry, not a hit. Offline on 40 expert
# episodes (scripts/s2_teacher_check.py data/salt_s4_spec_v2 40 3): after a movement set it calls safe a hit
# followed within 9 steps 2.2% of the time, after one it calls unsafe 66.5%; it saw every pit and pillar hit coming.
# So, exactly stage 2's teacher settings:
#   - safe-set imitation (--s2-teacher 1.0, decaying over -TeacherDecay steps)
#   - the doom penalty -0.7 at the step whose buttons leave no way out (not seconds later when the hit lands)
#   - room shaping 1.0; the shield steps in on doomed steps with a chance fading 1 -> 0.2 over -FadeSteps steps
#   - death penalty -10, hit -3
# Kept from the stage-4 expert: its inputs and shaping (landing + pit + map features, climb 1, alive 0.005,
# ent 0.01, live starts 0.5) and the parry bonus 1 (parries fill the super meter: EX damage; the parry bounce saves
# low jumps). Chaser in stage 4 (plugin 0.3.13, --chaser-s4). HP adapts per 40 episodes from 4 down to 2 (1 less at
# >= 50% wins, 1 more under 15%). 50 critic-only updates first (new rewards, new weapon), as stage 2.
#
# Schedules sized for 2 games for a few hours (~185 steps/s = ~0.67M steps/h): teacher decay 3M, fade 2M, lr anneal
# 6M (stage 2 had 6M / 4M / 8M on 2 games over ~12 h); pass longer ones for more games or time.
#
#   & .\scripts\train_stage4_chaser.ps1 -Ports 50562-50563 -StopAt "2026-12-17 08:00"
#   resume: add -From '--resume' -Ckpt runs/salt_stage4_v2/latest.pt
# Needs plugin 0.3.13 installed (plugin/build.ps1, with every game closed); check a game's
# BepInEx_instances/<port>/LogOutput.log for "[weapon] last stage: ... -> level_weapon_homing" after the first episodes.
param([Parameter(Mandatory=$true)][string]$Ports, [Parameter(Mandatory=$true)][string]$StopAt,
      [string]$From = "--init", [string]$Ckpt = "runs/salt_s4_spec_v2/v2_snap_1215_0330.pt",
      [string]$TeacherDecay = "3000000", [string]$FadeSteps = "2000000",
      [string]$AnnealSteps = "6000000", [string]$PinSlots = "8:6", [string]$RunName = "salt_stage4_v2",
      [switch]$HitCut,         # OC-STORM's hit cut (--hit-cut, hit and death penalties 0), see below
      [string[]]$Extra = @())  # -Extra: more train_ppo args appended last (argparse: the last value wins)
$args_ = @("--env", "saltbaker", "--run-name", $RunName, "--ports", $Ports, "--pin-slots", $PinSlots,
  "--chaser-s4",
  "--shield", "runs/dmap_v1/danger_map.pt", "--shield-motion", "runs/motion_v1/motion.pt", "--shield-device", "cuda",
  "--map-features", "--pit-features", "--landing-features", "--shield-bc", "1.0", "--shield-pg-skip",
  "--s4-shield", "--s2-teacher", "1.0", "--s2-teacher-decay", $TeacherDecay, "--s2-doom-penalty", "0.7", "--s2-room", "1.0",
  "--s2-fade-steps", $FadeSteps, "--s2-fade-end", "0.2",
  "--stage-probs", "0,0,0,1", "--live-starts", "0.5",
  "--hp-adaptive", "--hp-init", "9,9,4,4", "--hp-min", "2", "--hp-max", "4", "--hp-block", "40",
  "--hp-lower-at", "0.5", "--hp-raise-below", "0.15",
  "--hit-penalty", "3.0", "--death-penalty", "10", "--alive-bonus", "0.005", "--climb-reward", "1.0", "--parry-bonus", "1.0",
  "--always-shoot", "--no-lock", "--ent-coef", "0.01", "--reset-speed", "4",
  "--lr", "1e-4", "--critic-warmup", "50", "--total-steps", "100000000", "--anneal-steps", $AnnealSteps,
  "--stop-at", $StopAt, "--snapshot-minutes", "60")
# -HitCut (the other session's suggestion, 2026-12-16): a hit ends the value horizon (the critic learns damage until
# the next hit) and hits / deaths cost nothing; the doom penalty and the teacher stay. On stage 2 (A/B from a trained
# network, 4 games x 3 h each, 120 episodes each) it made no difference: 88.3% vs 85.8% (+2.5 +- 4.3) unshielded.
if ($HitCut) { $args_ += @("--hit-cut", "--hit-penalty", "0", "--death-penalty", "0") }
& .venv-gpu\Scripts\python.exe scripts/train_ppo.py $From $Ckpt @args_ @Extra
