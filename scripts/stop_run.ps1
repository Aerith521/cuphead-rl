# Stops the training run -Run (train_ppo.py --run-name <Run>): its venv launcher, the real interpreter and every worker below them.
param([Parameter(Mandatory=$true)][string]$Run)
$all = Get-CimInstance Win32_Process
$roots = @($all | Where-Object { $_.Name -eq "python.exe" -and $_.CommandLine -match "train_ppo\.py" -and $_.CommandLine -match ("--run-name " + [regex]::Escape($Run) + "(\s|$)") })
if ($roots.Count -eq 0) { "no training process found"; exit 1 }
$tree = @{}
foreach ($r in $roots) { $tree[[int]$r.ProcessId] = $true }
do {   # every descendant of those processes
    $added = 0
    foreach ($p in $all) { if ($tree.ContainsKey([int]$p.ParentProcessId) -and -not $tree.ContainsKey([int]$p.ProcessId)) { $tree[[int]$p.ProcessId] = $true; $added++ } }
} while ($added -gt 0)
$ids = @($tree.Keys)
"tree: " + (($all | Where-Object { $ids -contains [int]$_.ProcessId } | ForEach-Object { "$($_.ProcessId)<-$($_.ParentProcessId)" }) -join " ")
foreach ($r in $roots) { taskkill /T /F /PID $r.ProcessId 2>&1 | Out-Null }
Start-Sleep -Seconds 3
$left = @($ids | Where-Object { Get-Process -Id $_ -ErrorAction SilentlyContinue })
if ($left.Count -gt 0) { "STILL RUNNING: $($left -join ',')"; exit 1 }
"stopped all $($ids.Count) processes"
exit 0
