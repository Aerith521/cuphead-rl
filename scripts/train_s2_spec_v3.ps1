# Stage-2 specialist v3 (salt_s2_spec_v3), 2026-12-15: v2's reward and setup, with the stage-2 shield from the game's
# rules (cuphead_rl/s2_shield.S2Shield, --s2-shield) as the teacher instead of the heatmap shield.
#   In the game (v6, stage 2, live start, 9 HP, 40 episodes each): 1.19 hits/min with S2Shield vs 3.67 with the map
#   shield. It steps in only when the policy's buttons leave no way out (~1-2% of steps); --shield-bc 1.0 makes the
#   policy imitate those replacements, --shield-pg-skip leaves them out of the policy gradient.
#   Reward (as v2): hit 3 per HP, stage-2 clear +5 plus 20 x the full-fight win rate with that HP, death -10,
#   proximity shaping 2 within 120 px, no alive bonus. Network from v6 (--init), fixed lr 1e-4, 50 critic-only updates.
# Games: 4 headless instances (scripts/launch_games.ps1 -Ports 50556-50559 -Headless); training enters the fight itself.
# Resume after a crash:  & .\scripts\train_s2_spec_v3.ps1 -From '--resume' -Ckpt runs/salt_s2_spec_v3/latest.pt
param([string]$From = "--init", [string]$Ckpt = "runs/salt_ppo_v6/latest.pt", [string]$Ports = "50556-50559")
& .venv-gpu\Scripts\python.exe scripts/train_ppo.py --env saltbaker --run-name salt_s2_spec_v3 $From $Ckpt `
  --shield runs/dmap_v1/danger_map.pt --shield-motion runs/motion_v1/motion.pt --shield-device cuda --s2-shield `
  --map-features --pit-features --shield-bc 1.0 --shield-pg-skip --ports $Ports `
  --stage-probs 0,1,0,0 --live-starts 0.8 --hp-start 9 `
  --hp-choices "2:4,5,5,5,5,6,6,6,6,6,6,7,7,7,7,7,7,7,7,7,7,8,8,8,8,8,8,8,9,9" `
  --hit-penalty 3.0 --end-after-stage 2 `
  --clear-hp-bonus "0,0,0.4,2.4,12,13.4,18.6,19.4,19.6,19.8" --death-penalty 10 --proximity "2,120" `
  --alive-bonus 0 --always-shoot --no-lock --parry-bonus 1.0 --reset-speed 4 `
  --lr 1e-4 --no-anneal-lr --critic-warmup 50 --ent-coef 0.003 --total-steps 4000000
