# Keep the PC from idle-sleeping until -Until, then exit (the training of 2026-12-16 runs until 12:00 the next day; the
# power plan sleeps after 5 h without input). It only holds a power request (SetThreadExecutionState, as video players
# do): no setting changes, and it ends with this process. `powercfg /requests` lists it; stop it early with
# Stop-Process on its pid (runs\keep_awake.pid).
#   powershell -NoProfile -ExecutionPolicy Bypass -File scripts\keep_awake_until.ps1 -Until "2026-12-17 12:05"
param([Parameter(Mandatory=$true)][string]$Until)
Set-Location (Split-Path $PSScriptRoot -Parent)
Add-Type -Namespace Win32 -Name Power -MemberDefinition '[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint esFlags);'
$ES_CONTINUOUS = [uint32]"0x80000000"; $ES_SYSTEM_REQUIRED = [uint32]"0x00000001"
$PID | Set-Content -Path runs\keep_awake.pid -Encoding ascii
[void][Win32.Power]::SetThreadExecutionState($ES_CONTINUOUS -bor $ES_SYSTEM_REQUIRED)
"[{0}] holding the PC awake until {1} (pid {2})" -f (Get-Date -Format "MM-dd HH:mm:ss"), $Until, $PID
while ((Get-Date) -lt (Get-Date $Until)) { Start-Sleep -Seconds 60 }
[void][Win32.Power]::SetThreadExecutionState($ES_CONTINUOUS)
"[{0}] released" -f (Get-Date -Format "MM-dd HH:mm:ss")
Remove-Item runs\keep_awake.pid -ErrorAction SilentlyContinue
