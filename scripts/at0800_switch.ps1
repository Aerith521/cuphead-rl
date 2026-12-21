# The user's rule for 2026-12-17 08:00 (given 2026-12-16 18:30). Started hidden by scripts/train_stages_134.ps1; it
# waits until -At, then (log: runs/at0800_decision.log):
#   1. scripts/judge_0800.py: stages 1 / 3 at stage 2's level (last 1000 training episodes clear >= 90%)? stage 4
#      passed (HP down to 2 and the last 300 episodes at 2 HP win >= 70%)?
#   2. each of stages 1 / 3 at stage 2's level: its run stops, its 2 games go to stage 4 (all in on stage 4)
#   3. stage 4 passed: as it is ("就不管了"); with more games it resumes the same run on them
#      stage 4 not passed: its run stops and a new one starts from its latest network with the hit cut
#      (OC-STORM: a hit ends the value horizon; hit / death penalties 0), salt_stage4_v3cut. Everything else as
#      salt_stage4_v2 is by then: teacher 0 (decayed at 6M), shield chance 0.2, HP where its curriculum is; the
#      critic first relearns its values alone (--critic-warmup 50), lr 1e-4 annealed over the steps left.
#   If the judge fails, nothing changes. Everything stops at -Until (12:00).
#
#   powershell -NoProfile -ExecutionPolicy Bypass -File scripts\at0800_switch.ps1 -DryRun -Now   # decide now, do nothing
param([string]$At = "2026-12-17 08:00", [string]$Until = "2026-12-17 12:00",
      [switch]$DryRun,   # print what it would do
      [switch]$Now,      # do not wait for -At
      [string[]]$JudgeArgs = @())   # tests: other runs for judge_0800.py, e.g. @('--s1','salt_s2ab_ctrl')
$ErrorActionPreference = "Continue"   # stop_run.ps1's taskkill writes to stderr for children already gone
Set-Location (Split-Path $PSScriptRoot -Parent)
. .\scripts\run_bg.ps1
$log = "runs\at0800_decision.log"
function Write-Step($msg) {
  $line = "[{0}] {1}" -f (Get-Date -Format "MM-dd HH:mm:ss"), $msg
  Write-Host $line
  if (-not $DryRun) { Add-Content -Path $log -Value $line -Encoding utf8 }
}
function Start-Run($name, $cmd) {
  if ($DryRun) { Write-Step "DRY: start $name : $cmd"; return }
  $p = Start-Bg -Log "runs\$name.log" -Cmd $cmd
  Write-Step "started $name (pid $($p.Id), log runs\$name.log): $cmd"
}
function Stop-Run($name) {
  if ($DryRun) { Write-Step "DRY: stop $name"; return }
  $r = & .\scripts\stop_run.ps1 -Run $name 2>&1 | Out-String
  Write-Step "stop $name : $($r.Trim() -replace '\s+', ' ')"
  Start-Sleep -Seconds 15
}

if (-not $Now) {
  Write-Step "waiting until $At"
  while ((Get-Date) -lt (Get-Date $At)) { Start-Sleep -Seconds 60 }
}
$j = (& .\.venv\Scripts\python.exe scripts\judge_0800.py @JudgeArgs | Select-Object -Last 1)
Write-Step "judge: $j"
try { $v = $j | ConvertFrom-Json -ErrorAction Stop; if ($null -eq $v.s4) { throw "no s4" } }
catch { Write-Step "the judge gave no verdict ($_): nothing changed, every run goes on until $Until"; exit 1 }

# blocks of the 8-way CPU split, by port (as train_stages_134.ps1 pinned them)
$block = @{ 50556 = 0; 50557 = 1; 50558 = 2; 50559 = 3; 50560 = 4; 50561 = 5; 50562 = 6; 50563 = 7 }
$ports4 = @(50560, 50561, 50562, 50563)
if ($v.s1.reached) { Write-Step "stage 1 at stage 2's level ($($v.s1.clear_rate)): its games go to stage 4"; Stop-Run "salt_stage1_v2"; $ports4 = @(50556, 50557) + $ports4 }
else { Write-Step "stage 1 not yet ($($v.s1.clear_rate) over $($v.s1.episodes)): keeps training until $Until" }
if ($v.s3.reached) { Write-Step "stage 3 at stage 2's level ($($v.s3.clear_rate)): its games go to stage 4"; Stop-Run "salt_stage3_v2"; $ports4 = @(50558, 50559) + $ports4 }
else { Write-Step "stage 3 not yet ($($v.s3.clear_rate) over $($v.s3.episodes)): keeps training until $Until" }
$ports4 = @($ports4 | Sort-Object)
$portSpec = ($ports4 | ForEach-Object { "$_" }) -join ","
$pin = "8:" + (($ports4 | ForEach-Object { $block[$_] }) -join ",")
$more = $ports4.Count -gt 4

if ($v.s4.passed) {
  Write-Step "stage 4 passed ($($v.s4.win_rate) over $($v.s4.episodes_at_2hp) episodes at 2 HP): kept as it is"
  if ($more) {
    Stop-Run "salt_stage4_v2"
    Start-Run "salt_stage4_v2" ("& .\scripts\train_stage4_chaser.ps1 -From '--resume' -Ckpt runs/salt_stage4_v2/latest.pt " +
      "-Ports '$portSpec' -PinSlots '$pin' -StopAt '$Until' -TeacherDecay 6000000 -FadeSteps 4000000 -AnnealSteps 16000000")
  }
} else {
  Write-Step "stage 4 not passed ($($v.s4.win_rate) over $($v.s4.episodes_at_2hp) episodes at 2 HP): hit cut until $Until"
  Stop-Run "salt_stage4_v2"
  if (-not $DryRun -and -not (Test-Path "runs\salt_stage4_v2\latest.pt")) { Write-Step "no runs\salt_stage4_v2\latest.pt: nothing to start from, stopping"; exit 1 }
  $anneal = 1250000 * $ports4.Count   # ~4 h at ~88 steps/s per game
  Start-Run "salt_stage4_v3cut" ("& .\scripts\train_stage4_chaser.ps1 -HitCut -RunName salt_stage4_v3cut " +
    "-Ckpt runs/salt_stage4_v2/latest.pt -Ports '$portSpec' -PinSlots '$pin' -StopAt '$Until' " +
    "-FadeSteps 1 -AnnealSteps $anneal -Extra @('--s2-teacher','0','--hp-init-from','runs/salt_stage4_v2/curriculum.json')")
}
Write-Step "done; stage 4 on $portSpec (pin $pin) until $Until"
