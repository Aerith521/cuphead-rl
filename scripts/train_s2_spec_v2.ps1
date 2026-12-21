# Stage-2 specialist v2 (salt_s2_spec_v2), 2026-12-15: same as v1 but a dodge-oriented reward.
#   hit 3 per HP (= 15 s of boss-damage reward at v6's 0.2 points/s)
#   stage-2 clear: +5 as before, plus 20 x the full-fight win rate after entering stage 3 with that HP
#     (192 full fights v6 + stage-4 expert: HP 1:0 2:.02 3:.12 4:.60 5:.67 6:.93 7:.97 8:.98 9:.99)
#   death -10; proximity shaping phi = -2 * max(0, 1 - gap/120 px) to the nearest damaging hazard
#   alive bonus 0 (with the episode ending at the clear it would pay for stalling)
# Network from v6 (--init), fixed lr 1e-4, 50 critic-only updates first.
# Resume after a crash:  & .\scripts\train_s2_spec_v2.ps1 -From '--resume' -Ckpt runs/salt_s2_spec_v2/latest.pt
param([string]$From = "--init", [string]$Ckpt = "runs/salt_ppo_v6/latest.pt")
& .venv-gpu\Scripts\python.exe scripts/train_ppo.py --env saltbaker --run-name salt_s2_spec_v2 $From $Ckpt `
  --shield runs/dmap_v1/danger_map.pt --shield-motion runs/motion_v1/motion.pt --shield-device cuda `
  --map-features --pit-features --shield-bc 1.0 --shield-pg-skip --ports 50555-50558 `
  --stage-probs 0,1,0,0 --live-starts 0.8 --hp-start 9 `
  --hp-choices "2:4,5,5,5,5,6,6,6,6,6,6,7,7,7,7,7,7,7,7,7,7,8,8,8,8,8,8,8,9,9" `
  --hit-penalty 3.0 --end-after-stage 2 `
  --clear-hp-bonus "0,0,0.4,2.4,12,13.4,18.6,19.4,19.6,19.8" --death-penalty 10 --proximity "2,120" `
  --alive-bonus 0 --always-shoot --no-lock --parry-bonus 1.0 --reset-speed 4 `
  --lr 1e-4 --no-anneal-lr --critic-warmup 50 --ent-coef 0.003 --total-steps 4000000
