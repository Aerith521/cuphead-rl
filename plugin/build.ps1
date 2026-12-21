# Builds the BepInEx plugin with the csc.exe that ships with Windows and installs it into the game.
param(
    [string]$Game = "E:\SteamLibrary\steamapps\common\Cuphead",
    [switch]$NoInstall
)
$ErrorActionPreference = "Stop"
$csc = "C:\Windows\Microsoft.NET\Framework64\v4.0.30319\csc.exe"
$M = Join-Path $Game "Cuphead_Data\Managed"
$core = Join-Path $Game "BepInEx\core"
$src = Join-Path $PSScriptRoot "CupheadRLBridge"
$out = Join-Path $PSScriptRoot "bin"
New-Item -ItemType Directory -Force $out | Out-Null

# Compile against the game's own .NET 3.5-era mscorlib, not the system one.
$refs = @(
    "$M\mscorlib.dll", "$M\System.dll", "$M\System.Core.dll",
    "$M\UnityEngine.dll", "$M\UnityEngine.CoreModule.dll", "$M\UnityEngine.InputModule.dll",
    "$M\Assembly-CSharp.dll", "$M\Assembly-CSharp-firstpass.dll", "$M\Rewired_Core.dll",
    "$M\UnityEngine.Physics2DModule.dll", "$M\UnityEngine.AudioModule.dll", "$M\UnityEngine.UIModule.dll",
    "$M\UnityEngine.IMGUIModule.dll", "$M\UnityEngine.TextRenderingModule.dll",
    "$core\BepInEx.dll", "$core\0Harmony.dll"
) | ForEach-Object { "/r:$_" }

$dll = Join-Path $out "CupheadRLBridge.dll"
& $csc /nologo /target:library /nostdlib+ /noconfig /optimize+ /out:$dll @refs (Get-ChildItem $src -Filter *.cs | ForEach-Object FullName)
if ($LASTEXITCODE -ne 0) { throw "csc failed ($LASTEXITCODE)" }
"built $dll"

if (-not $NoInstall) {
    $dst = Join-Path $Game "BepInEx\plugins\CupheadRLBridge"
    New-Item -ItemType Directory -Force $dst | Out-Null
    Copy-Item $dll $dst -Force
    "installed -> $dst"
}
