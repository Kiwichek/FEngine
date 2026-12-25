# Downloads a complete portable toolchain into <repo>\.toolchain:
# Usage: powershell -ExecutionPolicy Bypass -File .\tools\setup_toolchain.ps1
# Rust (gnu host + android targets), JDK 17, Android SDK/NDK, Gradle 8.7,
# MinGW-w64. Safe to re-run: finished downloads/installs are skipped.
$ErrorActionPreference = 'Continue'
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
$ProgressPreference = 'SilentlyContinue'

$Root      = $PSScriptRoot
if ($Root) { $Root = Split-Path $Root -Parent }
if (-not $Root) { $Root = (Get-Location).Path }
$Toolchain = Join-Path $Root '.toolchain'
$Downloads = Join-Path $Toolchain 'downloads'
$SdkDir    = Join-Path $Toolchain 'sdk'
New-Item -ItemType Directory -Force -Path $Downloads, $SdkDir | Out-Null

function Get-Download {
    param([string]$Url, [string]$Destination)
    if ((Test-Path $Destination) -and ((Get-Item $Destination).Length -gt 0)) {
        Write-Host "  cached: $(Split-Path $Destination -Leaf)"
        return
    }
    Write-Host "  downloading: $Url"
    Invoke-WebRequest -Uri $Url -OutFile $Destination -UseBasicParsing
}

function Step-Done([string]$Name) { Write-Host "STEP_OK: $Name" }

Write-Host '== [1/6] Rust (rustup, GNU host) =='
$env:RUSTUP_HOME = Join-Path $Toolchain 'rustup'
$env:CARGO_HOME  = Join-Path $Toolchain 'cargo'
$rustupInit = Join-Path $Downloads 'rustup-init.exe'
Get-Download 'https://static.rust-lang.org/rustup/dist/x86_64-pc-windows-msvc/rustup-init.exe' $rustupInit
$rustc = Join-Path $env:CARGO_HOME 'bin\rustc.exe'
if (-not (Test-Path $rustc)) {
    & $rustupInit -y --no-modify-path --default-toolchain stable --default-host x86_64-pc-windows-gnu --profile minimal
    Write-Host "  rustup-init exit=$LASTEXITCODE"
}
& (Join-Path $env:CARGO_HOME 'bin\rustup.exe') target add aarch64-linux-android x86_64-linux-android
Write-Host "  rustup target add exit=$LASTEXITCODE"
& (Join-Path $env:CARGO_HOME 'bin\rustup.exe') toolchain install nightly-2025-10-14 --profile minimal
& (Join-Path $env:CARGO_HOME 'bin\rustup.exe') component add rustfmt --toolchain nightly-2025-10-14
& (Join-Path $env:CARGO_HOME 'bin\rustup.exe') target add x86_64-pc-windows-gnu --toolchain nightly-2025-10-14
Write-Host "  pinned nightly toolchain ready for ozz-animation-rs"
& $rustc --version
Step-Done 'rust'

Write-Host '== [2/6] JDK 17 (Temurin) =='
$jdkZip = Join-Path $Downloads 'temurin-jdk17-windows.zip'
Get-Download 'https://github.com/adoptium/temurin17-binaries/releases/download/jdk-17.0.11%2B9/OpenJDK17U-jdk_x64_windows_hotspot_17.0.11_9.zip' $jdkZip
$jdkExtract = Join-Path $Toolchain 'jdk-extract'
$javaExe = Get-ChildItem $jdkExtract -Filter 'java.exe' -Recurse -ErrorAction SilentlyContinue |
    Where-Object { $_.FullName -match '\\bin\\java\.exe$' } | Select-Object -First 1
if (-not $javaExe) {
    Expand-Archive -Path $jdkZip -DestinationPath $jdkExtract -Force
    $javaExe = Get-ChildItem $jdkExtract -Filter 'java.exe' -Recurse -ErrorAction SilentlyContinue |
        Where-Object { $_.FullName -match '\\bin\\java\.exe$' } | Select-Object -First 1
}
$env:JAVA_HOME = Split-Path (Split-Path $javaExe.FullName -Parent) -Parent
Write-Host "  JAVA_HOME=$env:JAVA_HOME"
& (Join-Path $env:JAVA_HOME 'bin\java.exe') -version 2>&1 | Select-Object -First 1
Step-Done 'jdk'

Write-Host '== [3/6] Android SDK command-line tools =='
$cmdlineZip = Join-Path $Downloads 'commandlinetools-win.zip'
Get-Download 'https://dl.google.com/android/repository/commandlinetools-win-11076708_latest.zip' $cmdlineZip
$cmdlineLatest = Join-Path $SdkDir 'cmdline-tools\latest'
$sdkmanager = Join-Path $cmdlineLatest 'bin\sdkmanager.bat'
if (-not (Test-Path $sdkmanager)) {
    $extractDir = Join-Path $Toolchain 'cmdline-tools-extract'
    Expand-Archive -Path $cmdlineZip -DestinationPath $extractDir -Force
    $inner = Join-Path $extractDir 'cmdline-tools'
    if (Test-Path $cmdlineLatest) { Remove-Item $cmdlineLatest -Recurse -Force }
    New-Item -ItemType Directory -Force -Path (Split-Path $cmdlineLatest -Parent) | Out-Null
    Move-Item $inner $cmdlineLatest
}
Write-Host "  sdkmanager: $sdkmanager"
Step-Done 'cmdline-tools'

Write-Host '== [4/6] SDK packages: platform-34, build-tools, platform-tools, NDK 26.3 =='
$env:ANDROID_HOME = $SdkDir
1..30 | ForEach-Object { 'y' } | & $sdkmanager --sdk_root=$SdkDir --licenses | Out-Null
& $sdkmanager --sdk_root=$SdkDir 'platform-tools' 'platforms;android-34' 'build-tools;34.0.0' 'ndk;26.3.11579264'
Write-Host "  sdkmanager install exit=$LASTEXITCODE"
$env:ANDROID_NDK_HOME = Join-Path $SdkDir 'ndk\26.3.11579264'
Write-Host "  ANDROID_NDK_HOME=$env:ANDROID_NDK_HOME (exists=$(Test-Path $env:ANDROID_NDK_HOME))"
Step-Done 'sdk-packages'

Write-Host '== [5/6] Gradle 8.7 =='
$gradleZip = Join-Path $Downloads 'gradle-8.7-bin.zip'
Get-Download 'https://services.gradle.org/distributions/gradle-8.7-bin.zip' $gradleZip
$gradleBat = Join-Path $Toolchain 'gradle-8.7\bin\gradle.bat'
if (-not (Test-Path $gradleBat)) {
    Expand-Archive -Path $gradleZip -DestinationPath $Toolchain -Force
}
Write-Host "  gradle: $gradleBat (exists=$(Test-Path $gradleBat))"
Step-Done 'gradle'

Write-Host '== [6/6] MinGW-w64 (move from temp if present, else download) =='
$mingwDest = Join-Path $Toolchain 'mingw'
$mingwGcc = Join-Path $mingwDest 'bin\gcc.exe'
if (-not (Test-Path $mingwGcc)) {
    $tempMingw = 'C:\Users\Sasha\AppData\Local\Temp\opencode\mingw\extracted\mingw64'
    if (Test-Path (Join-Path $tempMingw 'bin\gcc.exe')) {
        Move-Item $tempMingw $mingwDest -Force
        Write-Host '  moved MinGW from temp cache'
    } else {
        $archive = Join-Path $Downloads 'winlibs-x86_64-gcc-16.2.0-mingw-w64ucrt-14.0.0-r3.7z'
        Get-Download 'https://github.com/brechtsanders/winlibs_mingw/releases/download/16.2.0posix-23.1.3-14.0.0-ucrt-r3/winlibs-x86_64-posix-seh-gcc-16.2.0-mingw-w64ucrt-14.0.0-r3.7z' $archive
        $extractDir = Join-Path $Toolchain 'mingw-extract'
        New-Item -ItemType Directory -Force -Path $extractDir | Out-Null
        & tar.exe -xf $archive -C $extractDir
        Write-Host "  tar exit=$LASTEXITCODE"
        $found = Get-ChildItem $extractDir -Filter 'gcc.exe' -Recurse -ErrorAction SilentlyContinue | Select-Object -First 1
        if ($found) {
            $srcRoot = Split-Path (Split-Path $found.FullName -Parent) -Parent
            if (Test-Path $mingwDest) { Remove-Item $mingwDest -Recurse -Force }
            Move-Item $srcRoot $mingwDest -Force
        }
    }
}
Write-Host "  mingw gcc: $mingwGcc (exists=$(Test-Path $mingwGcc))"
if (Test-Path $mingwGcc) { & $mingwGcc --version 2>&1 | Select-Object -First 1 }
Step-Done 'mingw'

Write-Host ''
Write-Host '== SUMMARY =='
Write-Host "  rustc: $(& $rustc --version 2>&1)"
Write-Host "  java home: $env:JAVA_HOME"
Write-Host "  sdk: $SdkDir (ndk exists=$(Test-Path $env:ANDROID_NDK_HOME), platform34=$(Test-Path (Join-Path $SdkDir 'platforms\android-34')))"
Write-Host "  gradle: $(Test-Path $gradleBat)"
Write-Host "  mingw: $(Test-Path $mingwGcc)"
Write-Host 'TOOLCHAIN_SETUP_DONE'
