# Stage-2 specialist (salt_s2_spec_v1), 2026-12-15.
# Network from v6 (--init: fresh optimizer, step 0), stage-2 starts only, episode ends at the stage-2 clear.
# Start HP drawn like the real entry HP of stage 2 in 192 full fights (4:7 5:26 6:39 7:64 8:42 9:14 -> 30 draws).
# Hit penalty 6 in stage 2 (v6 had 3). Fixed lr 1e-4 (no decay, no recomputation from total steps);
# the first 50 updates (~100k steps) train only the value net under the new reward, the policy stays v6's.
# Resume after a crash: same line with --resume runs/salt_s2_spec_v1/latest.pt instead of --init ...
# Run:  & .\scripts\train_s2_spec.ps1
param([string]$From = "--init", [string]$Ckpt = "runs/salt_ppo_v6/latest.pt")
& .venv-gpu\Scripts\python.exe scripts/train_ppo.py --env saltbaker --run-name salt_s2_spec_v1 $From $Ckpt `
  --shield runs/dmap_v1/danger_map.pt --shield-motion runs/motion_v1/motion.pt --shield-device cuda `
  --map-features --pit-features --shield-bc 1.0 --shield-pg-skip --ports 50555-50558 `
  --stage-probs 0,1,0,0 --live-starts 0.8 --hp-start 9 `
  --hp-choices "2:4,5,5,5,5,6,6,6,6,6,6,7,7,7,7,7,7,7,7,7,7,8,8,8,8,8,8,8,9,9" `
  --hit-penalty 3.0 --hit-penalty-stages 6,6,6,3 --end-after-stage 2 `
  --alive-bonus 0.005 --always-shoot --no-lock --parry-bonus 1.0 --reset-speed 4 `
  --lr 1e-4 --no-anneal-lr --critic-warmup 50 --ent-coef 0.003 --total-steps 4000000
