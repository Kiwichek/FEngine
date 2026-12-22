# FEngine
Mobile & Desktop 3D Game Engine in Rust with a built-in Scene Editor.

## Stack
- **Windowing / Input:** `winit`
- **Graphics (RHI):** `ash` (Vulkan for Windows/Android), `objc2-metal` (Metal for iOS/macOS), `naga` (WGSL -> SPIR-V / MSL)
- **Math:** `glam`
- **Physics:** `rapier3d`
- **Audio:** `kira`
- **Scripting:** Luau (`mlua`)
- **3D Assets:** `gltf`
- **Editor UI:** `egui`, `egui_dock`, `transform-gizmo-egui`, `egui-snarl`, `rfd`
- **VFS & Hot-Reload:** `vfs`, `walkdir`, `notify`, `directories`, `memmap2`, `ndk`

All crates are vendored offline in `libs/`.

## Run
```powershell
cargo run -p fengine-editor --offline
```

## Hot reload

The Editor watches the open project for file changes by default. Luau scripts
are reloaded automatically when they change. Use the `Hot Reload: On` button in
the top menu bar to disable or re-enable the watcher; if the watcher cannot be
started, the button changes to `Hot Reload: Retry` and shows the error on hover.

## Windows Editor release

Authorized users can download the Windows x64 Editor pre-release from
[GitHub Releases](https://github.com/Kiwichek/FEngine/releases). Extract the ZIP
and run `FEngineEditor.exe`; the package contains the README, license texts and
build metadata. The release is unsigned, so Windows SmartScreen may show a warning.
The Editor requires a Vulkan-capable graphics driver. FEngine source and binaries
are proprietary; redistribution requires prior written permission (see `LICENSE`).

The `.toolchain/` folder (Rust + Android SDK/NDK + JDK + Gradle +
MinGW, ~5.5 GB) is intentionally not committed to git. Recreate it
with one command, then load it into your shell:

```powershell
powershell -ExecutionPolicy Bypass -File .\tools\setup_toolchain.ps1
. .\tools\env.ps1
```

Export auto-detects `.toolchain/` in the workspace, so after running
the setup script both Windows and Android exports work with no
machine-wide installs.

## Exporting a game (editor menu: File > Export Game)

The scene currently open in the editor is always exported as-is,
including unsaved changes — no need to save first (saving is still
recommended). Output goes to `<output>/windows|android|ios/<ProjectName>`.

### Windows (.exe)
Builds `fengine-player` with cargo (`--release` when the checkbox is set)
and places `<ProjectName>.exe` next to `project.fproj`, `scenes/`,
`assets/` and `scripts/`. Keep the whole folder together and run the
.exe from inside it — copying the .exe alone leaves the game without
its data. `cargo` is located via `$CARGO`, `$CARGO_HOME`, `~/.cargo/bin`,
a portable `.toolchain` folder, or PATH, so launching the editor by
double-click works too. Building the player also needs a host C/C++
compiler for the Luau script engine: `$CC/$CXX`, `gcc`/`clang` on PATH
and portable MinGW are used when present; otherwise portable
MinGW-w64 (~112 MB) is downloaded once into
`%LOCALAPPDATA%\FEngine\mingw` and used instead of a Visual
Studio / MinGW install.

### Android (.apk)
Generates a complete Gradle project and builds an installable
`<ProjectName>.apk` in the project folder (arm64 for phones + x86_64
for emulators, debug-signed so it installs without extra setup;
release builds use the debug signing config — swap in your own keystore
for store releases).

Toolchain auto-detection, in order: env vars (`ANDROID_HOME`,
`ANDROID_NDK_HOME`, `JAVA_HOME`, `CARGO`), standard install locations
(Android Studio SDK/JBR, `%LOCALAPPDATA%\Android\Sdk`), and portable
`.toolchain` folders (in the workspace or in sibling Desktop projects —
the `setup_env.ps1` layout with Rust, SDK, JDK and Gradle side by side).
Missing pieces are fetched automatically where possible: the NDK
(`ndk;26.3.11579264`) and SDK platform packages via `sdkmanager`, Rust
Android targets via `rustup`, and Gradle 8.7 (downloaded once into
`%LOCALAPPDATA%\FEngine\gradle-8.7`). No `cargo-ndk` needed — the
native library is built directly with the NDK clang.

To rebuild by hand later, double-click `build_apk.bat` in the generated
folder. Install with `adb install -r <ProjectName>.apk` (or copy the
APK to the phone and open it).

### iOS / iPhone
Generates an XcodeGen project (`project.yml`, `Info.plist`,
`ExportOptions.plist`, `main.m`, `Resources/`) plus `build_ios.sh`.
iOS cannot be built on Windows: copy the folder to a Mac with Xcode,
run `brew install xcodegen` and `rustup target add aarch64-apple-ios`,
then `./build_ios.sh` (optionally with `DEVELOPMENT_TEAM=XXXXXXXXXX`).

## License

FEngine is proprietary software, copyright (c) 2026 FEngine Team.
All rights reserved. Use, modification and redistribution require prior
written permission — see `LICENSE`.

Third-party dependencies in `libs/` remain under their own licenses
(see `THIRD_PARTY_LICENSES.md`).
