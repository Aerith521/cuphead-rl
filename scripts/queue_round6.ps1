# Waits until round 5 (salt_ppo_v5) has finished, then starts round 6 from its last network.
# Round 6 = round 5's rewards and heatmap shield, plus the danger features in the policy's input
# (--map-features) and imitation of the shield where it steps in (--shield-bc).
# The heatmap runs on the GPU from the separate .venv-gpu environment (CUDA PyTorch); if that
# environment cannot see the GPU, round 6 runs from the usual CPU environment instead.
# If round 5 ends without reaching its 3,000,000 steps (stopped by hand), round 6 is not started.
#
#   powershell -NoProfile -File scripts\queue_round6.ps1

Set-Location (Split-Path $PSScriptRoot -Parent)
Write-Host "waiting for round 5 (salt_ppo_v5) to finish; checking every minute"
while ($true) {
    $running = Get-CimInstance Win32_Process -Filter "Name = 'python.exe'" |
        Where-Object { $_.CommandLine -like "*train_ppo.py*salt_ppo_v5*" }
    if (-not $running) { break }
    Start-Sleep -Seconds 60
}
Write-Host ("round 5 is no longer running ({0})" -f (Get-Date -Format "MM-dd HH:mm"))

uv run python -c "import sys, torch; ck = torch.load('runs/salt_ppo_v5/latest.pt', map_location='cpu', weights_only=False); s = ck['state']['global_step']; print('round 5 stopped at step', s); sys.exit(0 if s >= 3000000 else 1)"
if ($LASTEXITCODE -ne 0) {
    Write-Host "round 5 did not reach 3,000,000 steps: round 6 not started"
    exit 1
}

$gpuPython = ".\.venv-gpu\Scripts\python.exe"
$useGpu = $false
if (Test-Path $gpuPython) {
    & $gpuPython -c "import sys, torch; sys.exit(0 if torch.cuda.is_available() else 1)"
    $useGpu = ($LASTEXITCODE -eq 0)
}

$common = @("scripts/train_ppo.py", "--env", "saltbaker", "--run-name", "salt_ppo_v6",
    "--init", "runs/salt_ppo_v5/latest.pt", "--critic-warmup", "5", "--stage-probs", "3,3,1,2",
    "--hp-adaptive", "--hp-init-from", "runs/salt_ppo_v5/curriculum.json",
    "--hit-penalty", "3", "--alive-bonus", "0.005", "--always-shoot", "--no-lock", "--parry-bonus", "1",
    "--total-steps", "3000000", "--shield", "runs/dmap_v1/danger_map.pt",
    "--shield-motion", "runs/motion_v1/motion.pt", "--shield-penalty", "0.1",
    "--map-features", "--shield-bc", "1.0")

if ($useGpu) {
    Write-Host "starting round 6 (salt_ppo_v6), heatmap on the GPU"
    & $gpuPython @common --shield-device cuda
} else {
    Write-Host "starting round 6 (salt_ppo_v6), heatmap on the CPU (GPU environment unavailable)"
    uv run python @common --shield-device cpu
}
