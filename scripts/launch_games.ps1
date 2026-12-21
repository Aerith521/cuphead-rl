# Starts Cuphead instances for parallel training / data collection, one bridge port each.
#
#   powershell -ExecutionPolicy Bypass -File scripts/launch_games.ps1 -Ports 50556-50558             # windows
#   powershell -ExecutionPolicy Bypass -File scripts/launch_games.ps1 -Ports 50556-50562 -Headless   # no windows
#   powershell -ExecutionPolicy Bypass -File scripts/launch_games.ps1 -Ports 50556-50562 -Stop       # stop them
#
# Every instance started here gets -rlnosave (plugin >= 0.3.10): it never writes the save files, so several
# games on the same save slot cannot corrupt it. A game you start from Steam has port 50555 and saves normally.
# Steam itself only lets the library start one copy; steam_appid.txt next to Cuphead.exe (created here if
# missing) lets Cuphead.exe start directly, still checked against the running Steam client.
#
# Steam must be running AND logged in before a game starts: Saltbaker is DLC, the game asks Steam once at
# start-up, and a game that started too early never sees the DLC. This script waits for the login.
#
# -Headless: -batchmode -nographics, no window, ~0.5 GB RAM instead of ~2.5 GB, same fight (tested
# 2026-12-15). Such a game cannot be closed by hand: use -Stop (or Task Manager). An idle one still uses
# ~30% of a core, so stop them when no run uses them.
#
# Each instance gets its own BepInEx folder, <Game>\BepInEx_instances\<port> (BepInEx 5 opens at most five
# LogOutput.log files and the sixth game hangs at start). core, plugins, patchers and config in it are
# junctions to the real BepInEx folder, so a newly installed plugin is used by all; the log
# (LogOutput.log) and cache are the instance's own. Delete a junction with `cmd /c rmdir <path>`, never
# with Remove-Item -Recurse (Windows PowerShell 5.1 may delete what the junction points to).
#
# Afterwards training / collection with --ports (e.g. --ports 50556-50562) enters the Saltbaker fight in
# every game itself (plugin >= 0.3.12, save slot --enter-slot, difficulty --enter-mode); you no longer
# have to walk there in each window. Check with: uv run python scripts/games_status.py --ports ...
param(
    [string]$Ports = "50556-50557",
    [string]$Game = "E:\SteamLibrary\steamapps\common\Cuphead",
    [switch]$Headless,  # no window (-batchmode -nographics)
    [switch]$Stop,      # stop the instances on these ports that were started here (-rlnosave), then exit
    [switch]$Saves      # let these instances write save files (not recommended with several games)
)
$ErrorActionPreference = "Stop"
$list = @()
foreach ($part in $Ports -split "[,\s]+") {
    if ($part -match "^(\d+)-(\d+)$") { $list += [int]$Matches[1]..[int]$Matches[2] }
    elseif ($part -match "^\d+$") { $list += [int]$part }
}

if ($Stop) {
    foreach ($proc in Get-CimInstance Win32_Process -Filter "Name='Cuphead.exe'") {
        $cl = "$($proc.CommandLine)"
        if ($cl -notmatch "-rlport\s+(\d+)") { continue }
        $port = [int]$Matches[1]
        if ($list -notcontains $port) { continue }
        if ($cl -notmatch "-rlnosave") { "port ${port}: pid $($proc.ProcessId) was not started here (it saves): left running"; continue }
        Stop-Process -Id $proc.ProcessId -ErrorAction SilentlyContinue
        "port ${port}: stopped pid $($proc.ProcessId)"
    }
    exit 0
}

$appid = Join-Path $Game "steam_appid.txt"
if (-not (Test-Path $appid)) { Set-Content -Path $appid -Value "268910" -Encoding ascii -NoNewline; "created $appid" }
$bep = Join-Path $Game "BepInEx"
$plugin = Join-Path $bep "plugins\CupheadRLBridge\CupheadRLBridge.dll"
if (-not $Saves) {
    $has = Select-String -Path $plugin -Pattern "rlnosave" -Encoding unicode -Quiet
    if (-not $has) { Write-Warning "the installed plugin has no -rlnosave (needs 0.3.10): these games WILL write the save file" }
}

# Steam running and logged in (HKCU\Software\Valve\Steam\ActiveProcess: pid = the running steam.exe, ActiveUser != 0)
function Test-SteamLoggedIn {
    $steam = Get-Process steam -ErrorAction SilentlyContinue | Select-Object -First 1
    if (-not $steam) { return $false }
    $k = Get-ItemProperty "HKCU:\Software\Valve\Steam\ActiveProcess" -ErrorAction SilentlyContinue
    return ($k -ne $null -and [int64]$k.pid -eq $steam.Id -and [int64]$k.ActiveUser -ne 0)
}
if (-not (Test-SteamLoggedIn)) {
    "waiting for Steam to run and log in (Saltbaker is DLC: a game started before that never sees it) ..."
    $deadline = (Get-Date).AddMinutes(5)
    while (-not (Test-SteamLoggedIn)) {
        if ((Get-Date) -gt $deadline) { throw "Steam is not running / not logged in after 5 minutes: start Steam, log in, run this again" }
        Start-Sleep -Seconds 2
    }
    Start-Sleep -Seconds 5   # let it settle after the login
    "Steam is logged in"
}

function New-InstanceRoot([int]$port) {
    $root = Join-Path $Game "BepInEx_instances\$port"
    New-Item -ItemType Directory -Force (Join-Path $root "cache") | Out-Null
    foreach ($d in "core", "plugins", "patchers", "config") {
        $link = Join-Path $root $d
        if (-not (Test-Path $link)) { New-Item -ItemType Junction -Path $link -Target (Join-Path $bep $d) | Out-Null }
    }
    $readme = Join-Path $Game "BepInEx_instances\README.txt"
    if (-not (Test-Path $readme)) {
        Set-Content -Path $readme -Encoding ascii -Value ("One BepInEx folder per game started by LLM-RL\scripts\launch_games.ps1 (named by its port).`r`n" +
            "core, plugins, patchers, config are JUNCTIONS to ..\BepInEx\*. Remove one with: cmd /c rmdir <path>`r`n" +
            "Never Remove-Item -Recurse this folder in Windows PowerShell 5.1: it can delete the real BepInEx files.")
    }
    return $root
}

$listening = @{}
foreach ($c in Get-NetTCPConnection -State Listen -ErrorAction SilentlyContinue) { $listening[[int]$c.LocalPort] = [int]$c.OwningProcess }
$started = 0
foreach ($port in $list) {
    if ($listening.ContainsKey($port)) { "port ${port}: already running (pid $($listening[$port]))"; continue }
    $root = New-InstanceRoot $port
    $argv = @("--doorstop-target-assembly", "`"$(Join-Path $root 'core\BepInEx.Preloader.dll')`"")
    if ($Headless) { $argv += @("-batchmode", "-nographics") }
    $argv += @("-rlport", "$port")
    if (-not $Saves) { $argv += "-rlnosave" }
    $p = Start-Process -FilePath (Join-Path $Game "Cuphead.exe") -ArgumentList $argv -WorkingDirectory $Game -PassThru
    "port ${port}: started pid $($p.Id)$(if ($Headless) {' headless'})$(if (-not $Saves) {' (no saving)'}), log $root\LogOutput.log"
    $started++
    Start-Sleep -Seconds 2
}
if ($started -gt 0) {
    "Training / collection with --ports $Ports enters the Saltbaker fight by itself (or enter it by hand in a window)."
    "Status: uv run python scripts/games_status.py --ports $Ports"
    if ($Headless) { "Stop them afterwards: powershell -ExecutionPolicy Bypass -File scripts/launch_games.ps1 -Ports $Ports -Stop" }
}
