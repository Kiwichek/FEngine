# Loads the portable .toolchain/ environment into the CURRENT PowerShell
# session only. Nothing is written to the user profile or system PATH.
# Usage (from the repository root):   . .\tools\env.ps1
# Recreate the toolchain first if needed:  .\tools\setup_toolchain.ps1
$Root = $PSScriptRoot
if ($Root) { $Root = Split-Path $Root -Parent }
if (-not $Root) { $Root = (Get-Location).Path }
$Toolchain = Join-Path $Root '.toolchain'

$javaExe = Get-ChildItem -Path $Toolchain -Filter 'java.exe' -Recurse -ErrorAction SilentlyContinue |
    Where-Object { $_.FullName -match '\\bin\\java\.exe$' } | Select-Object -First 1
if ($javaExe) {
    $env:JAVA_HOME = Split-Path (Split-Path $javaExe.FullName -Parent) -Parent
}

$env:ANDROID_HOME     = Join-Path $Toolchain 'sdk'
$env:ANDROID_SDK_ROOT = $env:ANDROID_HOME
$ndk = Join-Path $env:ANDROID_HOME 'ndk\26.3.11579264'
if (Test-Path $ndk) { $env:ANDROID_NDK_HOME = $ndk }

$env:RUSTUP_HOME = Join-Path $Toolchain 'rustup'
$env:CARGO_HOME  = Join-Path $Toolchain 'cargo'

$prepend = @(
    (Join-Path $Toolchain 'cargo\bin'),
    (Join-Path $Toolchain 'gradle-8.7\bin'),
    (Join-Path $Toolchain 'mingw\bin'),
    (Join-Path $env:ANDROID_HOME 'cmdline-tools\latest\bin'),
    (Join-Path $env:ANDROID_HOME 'platform-tools')
)
if ($env:JAVA_HOME) { $prepend = @((Join-Path $env:JAVA_HOME 'bin')) + $prepend }
$env:Path = (($prepend | Where-Object { Test-Path $_ }) -join ';') + ';' + $env:Path

Write-Host "Portable toolchain loaded from $Toolchain"
Write-Host "  JAVA_HOME=$env:JAVA_HOME"
Write-Host "  ANDROID_HOME=$env:ANDROID_HOME  ANDROID_NDK_HOME=$env:ANDROID_NDK_HOME"
Write-Host "  CARGO_HOME=$env:CARGO_HOME"
