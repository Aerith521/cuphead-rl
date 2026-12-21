# Stages 1, 3 and 4 trained at once on the 8 headless games until 2026-12-17 12:00 (the user's plan, 2026-12-16:
# stage 2 is done; stages 1 and 3 get 2 games each, stage 4 gets 4; at 08:00 scripts/at0800_switch.ps1 judges them and
# moves games to stage 4 or switches stage 4 to the hit cut). Steps:
#   1. refuse if any train_ppo / eval / recording uses the games, or a game not started by launch_games.ps1 runs;
#   2. stop the 8 games, install plugin 0.3.13 (Chaser in stage 4; the dll is locked while any game runs),
#      start the 8 games again headless and wait until every port listens;
#   3. start the three runs, each its own hidden process (scripts/run_bg.ps1), log runs/<run>.log:
#        stage 1  50556-50557  salt_stage1_v2  from salt_stage1_v1/latest.pt, fixed teacher (hurt pads, the roll)
#        stage 3  50558-50559  salt_stage3_v2  from salt_stage3_v1/latest.pt, the new stage-3 rule teacher
#        stage 4  50560-50563  salt_stage4_v2  from the expert v2_snap_1215_0330.pt, rule teacher + Chaser
#   4. start scripts/at0800_switch.ps1 hidden (log runs/at0800_decision.log).
# Each run saves latest.pt every 5 updates and a snapshot every hour; stop one early with scripts/stop_run.ps1.
# Schedules sized for ~88 env steps/s per game (8 games busy): by 08:00 ~8.4M steps on 2 games, ~17M on 4.
#
#   powershell -NoProfile -ExecutionPolicy Bypass -File scripts\train_stages_134.ps1 -DryRun
#   powershell -NoProfile -ExecutionPolicy Bypass -File scripts\train_stages_134.ps1
#   after a crash / reboot (2026-12-16 19:37, a bluescreen): ... -Resume   starts the games that are not running and
#   resumes each run from its own latest.pt with the same arguments; no plugin reinstall
param([string]$StopAt = "2026-12-17 12:00",
      [string]$SwitchAt = "2026-12-17 08:00",
      [switch]$DryRun,         # print what it would do, touch nothing
      [switch]$HitCut4,        # stage 4 with --hit-cut from the start (scripts/train_stage4_chaser.ps1 -HitCut)
      [switch]$SkipPlugin,     # games already run 0.3.13: do not stop / reinstall / restart them
      [switch]$NoSwitch,       # do not start the 08:00 switch
      [switch]$Resume)         # resume the three runs from runs/<run>/latest.pt (after a crash); implies -SkipPlugin
$ErrorActionPreference = "Continue"
Set-Location (Split-Path $PSScriptRoot -Parent)
. .\scripts\run_bg.ps1
function Write-Step($msg) { Write-Host ("[{0}] {1}" -f (Get-Date -Format "MM-dd HH:mm:ss"), $msg) }
$ports = "50556-50563"
$dll = "E:\SteamLibrary\steamapps\common\Cuphead\BepInEx\plugins\CupheadRLBridge\CupheadRLBridge.dll"
function Get-PluginVersion {
  & .\.venv\Scripts\python.exe -c "import sys; b = open(sys.argv[1], 'rb').read(); print(next((v for v in ('0.3.13', '0.3.12', '0.3.11') if v.encode() in b or v.encode('utf-16-le') in b), '?'))" $dll
}

# ---------------------------------------------------------------- the three runs
$runs = @(
  @{ name = "salt_stage1_v2"; cmd = "& .\scripts\train_per_stage.ps1 -Stage 1 -Ports 50556-50557 " +
       "-Ckpt runs/salt_stage1_v1/latest.pt -StopAt '$StopAt' -Extra @('--run-name','salt_stage1_v2'," +
       "'--s2-teacher-decay','3000000','--s2-fade-steps','1','--s2-fade-end','0.2','--anneal-steps','10000000')" },
  @{ name = "salt_stage3_v2"; cmd = "& .\scripts\train_stage3_rules.ps1 -Ports 50558-50559 -PinSlots 8:2 " +
       "-StopAt '$StopAt' -AnnealSteps 10000000" },
  @{ name = "salt_stage4_v2"; cmd = "& .\scripts\train_stage4_chaser.ps1 -Ports 50560-50563 -PinSlots 8:4 " +
       "-StopAt '$StopAt' -TeacherDecay 6000000 -FadeSteps 4000000 -AnnealSteps 16000000" +
       $(if ($HitCut4) { " -HitCut" } else { "" }) }
)
foreach ($r in $runs) {
  $has = Test-Path "runs\$($r.name)\latest.pt"
  if ($Resume -and -not $has) { Write-Step "-Resume: runs\$($r.name)\latest.pt is missing"; exit 1 }
  if (-not $Resume -and $has) { Write-Step "runs\$($r.name) already has a network: pick another run name (or -Resume)"; exit 1 }
  # -From / -Ckpt are params of all three launchers; with --resume the run's own latest.pt
  if ($Resume) { $r.cmd = ($r.cmd -replace "-Ckpt \S+ ", "") + " -From '--resume' -Ckpt runs/$($r.name)/latest.pt" }
}
if ($Resume) { $SkipPlugin = $true }

# ---------------------------------------------------------------- 1. nothing else on the games
$busy = @(Get-CimInstance Win32_Process -Filter "Name='python.exe'" |
  Where-Object { $_.CommandLine -match 'train_ppo|eval_shield|run_eval_queue|record_|collect_data|play_policy|kick_fight' })
if ($busy.Count) { Write-Step "python still uses the games ($($busy.Count) processes): not starting"; exit 1 }
$own = @(Get-CimInstance Win32_Process -Filter "Name='Cuphead.exe'" | Where-Object { $_.CommandLine -notmatch '-rlnosave' })
if ($own.Count -and -not $SkipPlugin) { Write-Step "a Cuphead not started by launch_games.ps1 runs (pid $($own.ProcessId -join ',')): it would lock the plugin; not starting"; exit 1 }
Write-Step "no train / eval / recording running; plugin installed: $(Get-PluginVersion)"

# ---------------------------------------------------------------- 2. plugin 0.3.13, games
if (-not $SkipPlugin) {
  if ($DryRun) {
    Write-Step "DRY: would stop games $ports, run plugin\build.ps1 (install 0.3.13), start them -Headless"
  } else {
    Write-Step "stopping games $ports"
    & .\scripts\launch_games.ps1 -Ports $ports -Stop
    $t = (Get-Date).AddSeconds(90)
    while (@(Get-Process Cuphead -ErrorAction SilentlyContinue).Count -and (Get-Date) -lt $t) { Start-Sleep -Seconds 3 }
    if (@(Get-Process Cuphead -ErrorAction SilentlyContinue).Count) { Write-Step "a Cuphead is still running after 90 s: stopping here"; exit 1 }
    Write-Step "installing plugin 0.3.13"
    & .\plugin\build.ps1
    $v = Get-PluginVersion
    if ($v -ne "0.3.13") { Write-Step "the installed plugin is $v, not 0.3.13: stopping here (games are closed)"; exit 1 }
    Write-Step "plugin $v installed; starting games $ports headless"
    & .\scripts\launch_games.ps1 -Ports $ports -Headless
  }
} elseif ($DryRun) {
  Write-Step "DRY: would start the games of $ports that are not running (-Headless)"
} else {
  & .\scripts\launch_games.ps1 -Ports $ports -Headless     # ports already listening are left as they are
}
if (-not $DryRun) {
  $deadline = (Get-Date).AddMinutes(8)
  foreach ($p in 50556..50563) {
    while (-not (Get-NetTCPConnection -LocalPort $p -State Listen -ErrorAction SilentlyContinue)) {
      if ((Get-Date) -gt $deadline) { Write-Step "game on port $p does not listen after 8 min: stopping here"; exit 1 }
      Start-Sleep -Seconds 5
    }
  }
  Write-Step "all 8 games listen"
}

# ---------------------------------------------------------------- 3. the runs, 4. the 08:00 switch
foreach ($r in $runs) {
  $log = "runs\$($r.name).log"
  if ($DryRun) { Write-Step "DRY: $($r.cmd)   (log $log)"; continue }
  $p = Start-Bg -Log $log -Cmd $r.cmd
  Write-Step "started $($r.name): pid $($p.Id), log $log"
  Start-Sleep -Seconds 40       # one at a time: each loads its models and enters the fight in its games
}
$sw = "& .\scripts\at0800_switch.ps1 -At '$SwitchAt' -Until '$StopAt'"
if ($NoSwitch) { Write-Step "no 08:00 switch (-NoSwitch)" }
elseif ($DryRun) { Write-Step "DRY: $sw   (log runs\at0800_switch.out)" }
else { $p = Start-Bg -Log "runs\at0800_switch.out" -Cmd $sw; Write-Step "08:00 switch waiting: pid $($p.Id), decisions in runs\at0800_decision.log" }
# 5. keep the PC from idle-sleeping until the runs end (the power plan sleeps after 5 h without input)
$ka = Get-CimInstance Win32_Process -Filter "Name='powershell.exe'" | Where-Object { $_.CommandLine -match 'keep_awake_until' }
$until = (Get-Date $StopAt).AddMinutes(5).ToString("yyyy-MM-dd HH:mm")
if ($ka) { Write-Step "keep-awake already held (pid $($ka.ProcessId -join ','))" }
elseif ($DryRun) { Write-Step "DRY: keep the PC awake until $until (scripts\keep_awake_until.ps1)" }
else { $p = Start-Bg -Log "runs\keep_awake.out" -Cmd "& .\scripts\keep_awake_until.ps1 -Until '$until'"; Write-Step "keep-awake until $until`: pid $($p.Id)" }
