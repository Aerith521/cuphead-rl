# The night of 2026-12-13/14, unattended until the user's check at 10:00.
#   1. waits until no other script uses the game (no client on port 50555, no game script running) for 2 min
#   2. round 6 (salt_ppo_v6) from round 5's network until 08:30: heatmap shield on the GPU, the 92 danger
#      features as inputs, imitating the shield where it steps in (and those steps left out of the policy
#      gradient), imitating Dreamer's aim and EX (heads 1, 5; fading out by 1M steps), entropy 0.003,
#      stages 4:4:1:2. If it stops with an error before 08:20 it resumes (on the CPU) up to 3 times.
#   3. survival tests (scripts/eval_shield.py): stage 1 at 20 HP without / with the shield for round 6
#      (sampled and greedy) and round 5; the real fight at 4 HP with the shield (sampled and greedy);
#      the other window's planner too if its 15-step models exist by then
#   4. the report: runs/night_20261214_report.md
# Everything is also written to runs/night_20261214_chain.log.
#
#   powershell -NoProfile -File scripts\night_20261214.ps1

Set-Location (Split-Path $PSScriptRoot -Parent)
Start-Transcript -Path "runs\night_20261214_chain.log" -Append | Out-Null
$stopAt = "2026-12-14T08:30"
$lastRetry = Get-Date "2026-12-14 08:20"
$gameScripts = 'audit_scene|check_controls|check_fast_reset|check_lockstep|check_state_reader|collect_data|diag_dynamics|diag_speed|diag_transport|eval_shield|eval_report|play_policy|probe_level|record_demos|train_ppo'

function Test-GameBusy {   # busy, or not there: no game listening on the bridge port (closed / restarting)
    $listen = Get-NetTCPConnection -LocalPort 50555 -State Listen -ErrorAction SilentlyContinue
    if (-not $listen) { return $true }
    $client = Get-NetTCPConnection -LocalPort 50555 -State Established -ErrorAction SilentlyContinue
    $procs = Get-CimInstance Win32_Process -Filter "Name = 'python.exe'" |
        Where-Object { $_.CommandLine -match "($gameScripts)\.py" }
    return ([bool]$client -or [bool]$procs)
}
function Write-Step($msg) { Write-Host ("[{0}] {1}" -f (Get-Date -Format "MM-dd HH:mm"), $msg) }

# ---------------------------------------------------------------- 1. wait for the game
Write-Step "waiting until the game has been free for 2 minutes"
$free = 0
while ($free -lt 3) {
    if (Test-GameBusy) { $free = 0 } else { $free += 1 }
    if ($free -lt 3) { Start-Sleep -Seconds 60 }
}
Write-Step "the game is free"

# ---------------------------------------------------------------- 2. round 6
$gpuPython = ".\.venv-gpu\Scripts\python.exe"
$useGpu = $false
if (Test-Path $gpuPython) {
    & $gpuPython -c "import sys, torch; sys.exit(0 if torch.cuda.is_available() else 1)"
    $useGpu = ($LASTEXITCODE -eq 0)
}
$py = if ($useGpu) { $gpuPython } else { ".\.venv\Scripts\python.exe" }
$device = if ($useGpu) { "cuda" } else { "cpu" }

$train = @("scripts/train_ppo.py", "--env", "saltbaker", "--run-name", "salt_ppo_v6",
    "--critic-warmup", "5", "--stage-probs", "4,4,1,2", "--hp-adaptive",
    "--hit-penalty", "3", "--alive-bonus", "0.005", "--always-shoot", "--no-lock", "--parry-bonus", "1",
    "--total-steps", "3500000", "--stop-at", $stopAt, "--ent-coef", "0.003",
    "--shield", "runs/dmap_v1/danger_map.pt", "--shield-motion", "runs/motion_v1/motion.pt", "--shield-penalty", "0.1",
    "--map-features", "--pit-features", "--shield-bc", "1.0", "--shield-pg-skip",
    "--bc-arrays", "runs/teacher_dreamer_v1/bc_arrays_pit.npz", "--bc-heads", "1,5", "--bc-coef", "1",
    "--bc-decay-steps", "1000000")

if (Test-Path "runs\salt_ppo_v6\latest.pt") {
    $start = @("--resume", "runs/salt_ppo_v6/latest.pt")      # the chain was restarted
} else {
    $start = @("--init", "runs/salt_ppo_v5/latest.pt", "--hp-init-from", "runs/salt_ppo_v5/curriculum.json")
}
$attempt = 0
while ($true) {
    $attempt += 1
    Write-Step "round 6, attempt $attempt, heatmap on $device"
    & $py @train @start --shield-device $device
    $code = $LASTEXITCODE
    Write-Step "round 6 ended with exit code $code"
    if ($code -eq 0 -or (Get-Date) -ge $lastRetry -or $attempt -ge 4) { break }
    if (Test-Path "runs\salt_ppo_v6\latest.pt") {
        $start = @("--resume", "runs/salt_ppo_v6/latest.pt")
        $py, $device = ".\.venv\Scripts\python.exe", "cpu"    # an error on the GPU path: the CPU path is the tested one
    }
    Start-Sleep -Seconds 20
    while (Test-GameBusy) { Start-Sleep -Seconds 60 }          # e.g. the game was closed: wait until it is back
}

# ---------------------------------------------------------------- 3. survival tests
$evalPy = $py
$evals = @()
function Invoke-Eval($name, $policy, [string[]]$extra) {
    Write-Step "test $name"
    & $evalPy scripts/eval_shield.py --policy $policy --device $device --name $name @extra
    $script:evals += $name
}
$v6 = "runs/salt_ppo_v6/latest.pt"
$v5 = "runs/salt_ppo_v5/latest.pt"
if (Test-Path $v6) {
    Invoke-Eval "night_v6_stage1" $v6 @("--arms", "plain,map", "--episodes", "15", "--hp", "20")
    Invoke-Eval "night_v6_stage1_greedy" $v6 @("--arms", "plain,map", "--episodes", "15", "--hp", "20", "--greedy")
}
Invoke-Eval "night_v5_stage1" $v5 @("--arms", "plain,map", "--episodes", "15", "--hp", "20")
if (Test-Path $v6) {
    Invoke-Eval "night_v6_real" $v6 @("--arms", "map", "--episodes", "15", "--hp", "4", "--until", "end")
    Invoke-Eval "night_v6_real_greedy" $v6 @("--arms", "map", "--episodes", "15", "--hp", "4", "--until", "end", "--greedy")
}

# ---------------------------------------------------------------- 4. report
function Write-Report {
    & $evalPy scripts/night_report.py --run salt_ppo_v6 --base salt_ppo_v5 --evals $script:evals --out runs/night_20261214_report.md | Out-Null
    Write-Step "report written: runs\night_20261214_report.md"
}
Write-Report

# the other window's planner, if its models are there by now
if ((Test-Path $v6) -and (Test-Path "runs\dmap_v2\danger_map.pt") -and (Test-Path "runs\motion_v2\motion.pt")) {
    Invoke-Eval "night_v6_stage1_plan" $v6 @("--arms", "plan", "--episodes", "15", "--hp", "20")
    Invoke-Eval "night_v6_real_plan" $v6 @("--arms", "plan", "--episodes", "15", "--hp", "4", "--until", "end")
    Write-Report
}
Write-Step "night done"
Stop-Transcript | Out-Null
