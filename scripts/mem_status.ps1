# Prints "commit_limit_GB commit_free_GB free_RAM_GB"
$o = Get-CimInstance Win32_OperatingSystem
"{0:F1} {1:F1} {2:F1}" -f ($o.TotalVirtualMemorySize / 1MB), ($o.FreeVirtualMemory / 1MB), ($o.FreePhysicalMemory / 1MB)
