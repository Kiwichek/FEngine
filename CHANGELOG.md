# Changelog

All notable changes to FEngine are documented here.
Format based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

### Changed
- Switched to a proprietary license (`LICENSE`, FEngine Team); removed
  all sale and transfer-of-rights materials.

## [0.1.0-alpha] - 2026-12-13

First public early-access release preparation.

### Fixed — export was rewritten end-to-end
- **Android:** added the missing `android_main` entry point and the
  required winit `android-native-activity` feature (exported APKs crashed
  on launch); the player now extracts bundled APK assets to the app's
  private storage on startup; APK asset reads fixed (streaming assets).
  The editor now generates a complete Gradle project and builds a real,
  signed, installable `.apk` (arm64 + x86_64) via `build_apk.ps1`, which
  auto-detects or installs the SDK/NDK/JDK/Gradle/Rust targets.
- **Windows:** robust cargo discovery (PATH, `CARGO_HOME`, portable
  `.toolchain`); the scene currently open in the editor (including
  unsaved changes) is always exported; output folder is cleaned and the
  result verified (scene + exe must exist); a host C compiler is
  provisioned automatically (portable MinGW) when the machine has none;
  workaround for GNU ld failing to link the player cdylib; MinGW runtime
  DLLs are copied next to the exe.
- **Core:** Android event loop now receives the `AndroidApp` from
  `android_main`; window/RHI are dropped on suspend so Android/iOS
  resume recreates the surface instead of showing a dead black screen.
- **iOS generation:** complete `Info.plist` (version keys), static
  library copy step in `build_ios.sh`, `LIBRARY_SEARCH_PATHS`, LF line
  endings in generated shell scripts.
- Vendored crates: repaired `.cargo-checksum.json` drift (760 files)
  that broke `--offline` builds.

### Added
- `tools/setup_toolchain.ps1` — one-command portable toolchain
  recreation (Rust, JDK 17, Android SDK/NDK, Gradle, MinGW) into
  `.toolchain/`; `tools/env.ps1` loads it into a shell session.
- `THIRD_PARTY_LICENSES.md` — license list for all 515 vendored crates.
- `docs/QUICKSTART.md`.
- CI workflow (Windows test build; Android target checks).

### Known limitations
- iOS builds require macOS + Xcode and are not yet verified end-to-end.
- Android on-device runtime testing is ongoing (APK build is verified).
- Windows builds are unsigned (no code-signing certificate), so
  SmartScreen may warn on first launch.
- Version 0.1.0: APIs and project formats may change before 1.0.
