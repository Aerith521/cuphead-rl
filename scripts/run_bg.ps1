# Start one PowerShell command (normally a training launcher) as its own hidden process that outlives this one, with
# its output and errors appended to -Log by cmd.exe. That is the redirect the bash launchers use (start_per_stage.sh,
# run_s2_ab.sh): inside PowerShell 5.1 a native program's stderr redirected with 2>&1 / *>> becomes error records,
# and under $ErrorActionPreference = "Stop" one warning line would end the launcher.
#   . .\scripts\run_bg.ps1; Start-Bg -Log runs\x.log -Cmd "& .\scripts\train_stage3_rules.ps1 -Ports ... -StopAt '...'"
function Start-Bg([Parameter(Mandatory=$true)][string]$Log, [Parameter(Mandatory=$true)][string]$Cmd) {
  if ($Cmd.Contains('"')) { throw "Start-Bg: use single quotes inside -Cmd (it goes inside double quotes)" }
  $root = Split-Path $PSScriptRoot -Parent
  Add-Content -Path (Join-Path $root $Log) -Encoding ascii -Value ("=== started {0}: {1}" -f (Get-Date -Format "yyyy-MM-dd HH:mm:ss"), $Cmd)
  $line = "/c set PYTHONUNBUFFERED=1&& powershell -NoProfile -ExecutionPolicy Bypass -Command `"$Cmd`" >> $Log 2>&1"
  Start-Process cmd.exe -WindowStyle Hidden -WorkingDirectory $root -ArgumentList $line -PassThru
}
