# Prints how many python.exe processes run train_ppo.py --run-name <Run> (launcher + interpreter = 2 when it runs)
param([Parameter(Mandatory=$true)][string]$Run)
@(Get-CimInstance Win32_Process -Filter "Name='python.exe'" | Where-Object { $_.CommandLine -match "train_ppo\.py" -and $_.CommandLine -match ("--run-name " + [regex]::Escape($Run) + "(\s|$)") }).Count
