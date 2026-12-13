# FEngine Quickstart

From download to a running exported game in about 15 minutes
(plus one-time toolchain downloads).

## 1. Get the toolchain (once)

FEngine is a Rust workspace with all dependencies vendored offline in
`libs/`, so after the toolchain is in place, builds need no network.

**Recommended (portable, no system installs):**

```powershell
powershell -ExecutionPolicy Bypass -File .\tools\setup_toolchain.ps1
. .\tools\env.ps1
```

This downloads Rust, JDK 17, the Android SDK + NDK, Gradle and MinGW
into `.toolchain/` (~5.5 GB disk) and puts them on your session PATH.

**Or bring your own:** Rust (rustup), and for Android export an Android
SDK + NDK + JDK 17 (Android Studio works). Export auto-detects standard
install locations and `ANDROID_HOME` / `ANDROID_NDK_HOME` / `JAVA_HOME`.

System requirements: Windows 10/11 64-bit, a Vulkan-capable GPU,
~6 GB free disk for the toolchain, internet for the first setup.

## 2. Run the editor

```powershell
cargo run -p fengine-editor --offline
```

In the project hub, create a project (name + parent folder), or open an
existing `.fproj`. You land in the editor with a starter scene
(ground, hero cube, sphere, sunlight).

## 3. Make something small

- Right-click in the Scene Preview viewport to add objects
  (Cube / Sphere / Point Light / Empty Node).
- Drag objects with the gizmo (Move `W`, Rotate `E`, Scale `R`), or edit
  them in the **Inspector**.
- Press **▶ Play** to simulate physics and Luau scripts. **⏹ Stop**
  restores the edited scene.
- Save with **Ctrl+S** (or File → Save Project & Scene).

## 4. Export a game

Open **File → Export Game**, pick a platform, and press **Export Now**.
The log at the bottom streams the full build; the button
**📂 Open Folder** appears on success.

### Windows (.exe)
Builds the player and places `<Project>.exe` next to `project.fproj`,
`scenes/`, `assets/`, `scripts/` in `<output>/windows/<Project>/`.
Keep the whole folder together and run the exe from there.
(First export on a machine without a C compiler downloads portable
MinGW once — that is expected.)

### Android (.apk)
Generates a Gradle project in `<output>/android/<Project>/` and builds
a signed, installable `<Project>.apk` next to the generated
`build_apk.bat`. The APK contains both arm64 (phones) and x86_64
(emulators) native libraries. Install it with:

```powershell
adb install -r <output>\android\<Project>\<Project>.apk
```

First Android export is slow: it compiles the whole engine for Android
and, if pieces are missing, installs the NDK/Gradle automatically.
Release APKs are signed with the debug key so they install without
extra setup — configure your own signing for store releases.

### iOS
The editor generates an XcodeGen project. Copy that folder to a Mac
with Xcode, install `xcodegen` (`brew install xcodegen`) and the Rust
target (`rustup target add aarch64-apple-ios`), then run:

```bash
./build_ios.sh            # or: DEVELOPMENT_TEAM=XXXXXXXXXX ./build_ios.sh
```

## Troubleshooting

| Symptom | Fix |
|---|---|
| Exported Windows game opens black/empty | You copied only the `.exe`. Run it from inside the exported folder (exe + `project.fproj` + `scenes/`). |
| `cargo not found` in export log | Run `. .\tools\env.ps1` first, or launch the editor from a shell that has cargo on PATH. |
| Android export says SDK/NDK not found | Run `tools\setup_toolchain.ps1` (installs them into `.toolchain/`), or set `ANDROID_HOME`. |
| APK "failed to install" | Use the `<Project>.apk` produced by the export (signed). Old unsigned builds from other tools won't install as updates — uninstall the old app first. |
| First export takes very long | Normal: full engine compile + possible one-time NDK/Gradle downloads. Subsequent exports are incremental. |
| Luau/C++ build errors | A host C compiler is required for the Windows build; the exporter provisions MinGW automatically, or set `CC`/`CXX`. |
