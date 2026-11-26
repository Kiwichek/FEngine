use std::path::{Path, PathBuf};
use std::process::Command;

use egui::{Color32, RichText};
use fengine_vfs::project::PROJECT_FILE_NAME;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExportTarget {
    Windows,
    AndroidApk,
    IosIphone,
}

pub struct ExportDialogState {
    pub open: bool,
    pub target: ExportTarget,
    pub output_dir: PathBuf,
    pub release_build: bool,
    pub bundle_id: String,
    pub status_log: Vec<String>,
}

impl Default for ExportDialogState {
    fn default() -> Self {
        Self {
            open: false,
            target: ExportTarget::Windows,
            output_dir: std::env::current_dir()
                .unwrap_or_else(|_| PathBuf::from("."))
                .join("exports"),
            release_build: true,
            bundle_id: "com.fengine.game".to_string(),
            status_log: Vec::new(),
        }
    }
}

pub fn show_export_dialog(
    ctx: &egui::Context,
    state: &mut ExportDialogState,
    project_name: &str,
    project_root: &Path,
) {
    if !state.open {
        return;
    }

    let mut keep_open = state.open;
    egui::Window::new("Export Game")
        .open(&mut keep_open)
        .collapsible(false)
        .resizable(true)
        .anchor(egui::Align2::CENTER_CENTER, [0.0, 0.0])
        .default_width(520.0)
        .show(ctx, |ui| {
            ui.heading(format!("Project: {project_name}"));
            ui.label(
                RichText::new(format!("Source: {}", project_root.display()))
                    .small()
                    .color(Color32::GRAY),
            );
            ui.separator();

            ui.horizontal(|ui| {
                ui.label("Platform:");
                ui.selectable_value(&mut state.target, ExportTarget::Windows, "🪟 Windows (.exe)");
                ui.selectable_value(&mut state.target, ExportTarget::AndroidApk, "🤖 Android (.apk)");
                ui.selectable_value(&mut state.target, ExportTarget::IosIphone, "🍎 iPhone / iOS");
            });

            ui.horizontal(|ui| {
                ui.label("Output Folder:");
                ui.monospace(state.output_dir.display().to_string());
                if ui.button("Browse...").clicked() {
                    if let Some(dir) = rfd::FileDialog::new().pick_folder() {
                        state.output_dir = dir;
                    }
                }
            });

            if state.target != ExportTarget::Windows {
                ui.horizontal(|ui| {
                    ui.label("Bundle / App ID:");
                    ui.text_edit_singleline(&mut state.bundle_id);
                });
            }

            ui.checkbox(&mut state.release_build, "Release Build (--release)");
            ui.separator();

            match state.target {
                ExportTarget::Windows => {
                    ui.label("Builds `fengine-player.exe` offline and bundles scenes, assets, and scripts.");
                }
                ExportTarget::AndroidApk => {
                    ui.label("Generates an Android Gradle + NDK (`ash` Vulkan) project and builds `.apk` if `cargo-ndk` & Android SDK are installed.");
                }
                ExportTarget::IosIphone => {
                    ui.label("Generates a complete Xcode + `objc2-metal` iOS project (`aarch64-apple-ios`) + `build_ios.sh` ready to archive on macOS.");
                }
            }

            ui.separator();
            if ui.button("🚀 Export Now").clicked() {
                state.status_log.clear();
                match state.target {
                    ExportTarget::Windows => {
                        run_export_windows(state, project_name, project_root);
                    }
                    ExportTarget::AndroidApk => {
                        run_export_android(state, project_name, project_root);
                    }
                    ExportTarget::IosIphone => {
                        run_export_ios(state, project_name, project_root);
                    }
                }
            }

            if !state.status_log.is_empty() {
                ui.separator();
                egui::ScrollArea::vertical().max_height(150.0).show(ui, |ui| {
                    for line in &state.status_log {
                        ui.monospace(line);
                    }
                });
            }
        });
    state.open = keep_open;
}

fn copy_project_content(src_root: &Path, dst_root: &Path, log_out: &mut Vec<String>) -> bool {
    if let Err(err) = std::fs::create_dir_all(dst_root) {
        log_out.push(format!("ERROR create_dir_all {}: {err}", dst_root.display()));
        return false;
    }
    let fproj_src = src_root.join(PROJECT_FILE_NAME);
    if fproj_src.exists() {
        if let Err(err) = std::fs::copy(&fproj_src, dst_root.join(PROJECT_FILE_NAME)) {
            log_out.push(format!("ERROR copy project.fproj: {err}"));
            return false;
        }
    }
    for sub in ["scenes", "assets", "scripts"] {
        let src_sub = src_root.join(sub);
        if src_sub.exists() {
            if let Err(err) = copy_dir_recursive(&src_sub, &dst_root.join(sub)) {
                log_out.push(format!("ERROR copy {sub}/: {err}"));
                return false;
            }
        }
    }
    true
}

fn copy_dir_recursive(src: &Path, dst: &Path) -> std::io::Result<()> {
    std::fs::create_dir_all(dst)?;
    for entry in std::fs::read_dir(src)? {
        let entry = entry?;
        let ty = entry.file_type()?;
        let dst_path = dst.join(entry.file_name());
        if ty.is_dir() {
            copy_dir_recursive(&entry.path(), &dst_path)?;
        } else {
            std::fs::copy(entry.path(), dst_path)?;
        }
    }
    Ok(())
}

fn run_export_windows(state: &mut ExportDialogState, project_name: &str, project_root: &Path) {
    let out_dir = state.output_dir.join("windows").join(project_name);
    state.status_log.push(format!("Building fengine-player (release={})...", state.release_build));

    let mut cmd = Command::new("cargo");
    cmd.args(["build", "-p", "fengine-player", "--offline"]);
    if state.release_build {
        cmd.arg("--release");
    }

    match cmd.output() {
        Ok(output) if output.status.success() => {
            let profile = if state.release_build { "release" } else { "debug" };
            let exe_src = PathBuf::from("target").join(profile).join("fengine-player.exe");
            if !copy_project_content(project_root, &out_dir, &mut state.status_log) {
                return;
            }
            let exe_dst = out_dir.join(format!("{project_name}.exe"));
            match std::fs::copy(&exe_src, &exe_dst) {
                Ok(_) => {
                    state.status_log.push(format!("SUCCESS: Exported Windows game to {}", out_dir.display()));
                    log::info!("Exported Windows build to {}", out_dir.display());
                }
                Err(err) => {
                    state.status_log.push(format!("ERROR copying {}: {err}", exe_src.display()));
                }
            }
        }
        Ok(output) => {
            let stderr = String::from_utf8_lossy(&output.stderr);
            state.status_log.push(format!("BUILD FAILED:\n{stderr}"));
        }
        Err(err) => {
            state.status_log.push(format!("Failed to invoke cargo: {err}"));
        }
    }
}

fn run_export_android(state: &mut ExportDialogState, project_name: &str, project_root: &Path) {
    let android_dir = state.output_dir.join("android").join(project_name);
    let app_dir = android_dir.join("app");
    let main_dir = app_dir.join("src/main");
    let assets_dir = main_dir.join("assets");

    if !copy_project_content(project_root, &assets_dir, &mut state.status_log) {
        return;
    }

    let manifest_xml = format!(
        r#"<?xml version="1.0" encoding="utf-8"?>
<manifest xmlns:android="http://schemas.android.com/apk/res/android"
    package="{pkg}">
    <uses-feature android:name="android.hardware.vulkan.version" android:required="true" />
    <application android:label="{name}" android:hasCode="false">
        <activity android:name="android.app.NativeActivity"
            android:configChanges="orientation|keyboardHidden|screenSize"
            android:exported="true">
            <meta-data android:name="android.app.lib_name" android:value="fengine_player" />
            <intent-filter>
                <action android:name="android.intent.action.MAIN" />
                <category android:name="android.intent.category.LAUNCHER" />
            </intent-filter>
        </activity>
    </application>
</manifest>
"#,
        pkg = state.bundle_id,
        name = project_name
    );

    let root_gradle = r#"plugins {
    id("com.android.application") version "8.5.0" apply false
}
"#;
    let settings_gradle = format!("rootProject.name = \"{project_name}\"\ninclude(\":app\")\n");
    let app_gradle = format!(
        r#"plugins {{
    id("com.android.application")
}}
android {{
    namespace = "{pkg}"
    compileSdk = 34
    defaultConfig {{
        applicationId = "{pkg}"
        minSdk = 26
        targetSdk = 34
        versionCode = 1
        versionName = "1.0"
        ndk {{
            abiFilters += listOf("arm64-v8a")
        }}
    }}
}}
"#,
        pkg = state.bundle_id
    );

    let engine_root = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
    let build_ps1 = format!(
        r#"$ErrorActionPreference = "Stop"
cargo ndk -t arm64-v8a -o "{jni}" build --manifest-path "{manifest}" -p fengine-player --lib --release --offline
Write-Host "Native .so built! Run 'gradle assembleRelease' in {android_dir} to package APK."
"#,
        jni = main_dir.join("jniLibs").display(),
        manifest = engine_root.join("Cargo.toml").display(),
        android_dir = android_dir.display()
    );

    let _ = std::fs::write(main_dir.join("AndroidManifest.xml"), manifest_xml);
    let _ = std::fs::write(android_dir.join("build.gradle.kts"), root_gradle);
    let _ = std::fs::write(android_dir.join("settings.gradle.kts"), settings_gradle);
    let _ = std::fs::write(app_dir.join("build.gradle.kts"), app_gradle);
    let _ = std::fs::write(android_dir.join("build_apk.ps1"), build_ps1);

    state.status_log.push(format!("Generated Android project at {}", android_dir.display()));

    let has_ndk = std::env::var_os("ANDROID_NDK_HOME").is_some()
        || std::env::var_os("ANDROID_HOME").is_some();
    if has_ndk {
        let res = Command::new("cargo")
            .args([
                "ndk",
                "-t",
                "arm64-v8a",
                "-o",
                &main_dir.join("jniLibs").to_string_lossy(),
                "build",
                "-p",
                "fengine-player",
                "--lib",
                "--release",
                "--offline",
            ])
            .output();
        match res {
            Ok(o) if o.status.success() => {
                state.status_log.push("SUCCESS: Compiled libfengine_player.so for arm64-v8a!".to_string());
            }
            Ok(o) => {
                state.status_log.push(format!(
                    "cargo-ndk output:\n{}",
                    String::from_utf8_lossy(&o.stderr)
                ));
            }
            Err(e) => {
                state.status_log.push(format!("cargo-ndk not found ({e}). Run build_apk.ps1 after installing cargo-ndk."));
            }
        }
    } else {
        state.status_log.push("NOTE: ANDROID_HOME / ANDROID_NDK_HOME not set on this PC. Install Android NDK + `cargo install cargo-ndk` and run build_apk.ps1.".to_string());
    }
}

fn run_export_ios(state: &mut ExportDialogState, project_name: &str, project_root: &Path) {
    let ios_dir = state.output_dir.join("ios").join(project_name);
    let res_dir = ios_dir.join("Resources");
    let src_dir = ios_dir.join("Sources");

    if !copy_project_content(project_root, &res_dir, &mut state.status_log) {
        return;
    }
    let _ = std::fs::create_dir_all(&src_dir);

    let main_m = r#"#import <Foundation/Foundation.h>
extern void fengine_ios_main(void);

int main(int argc, char * argv[]) {
    @autoreleasepool {
        fengine_ios_main();
        return 0;
    }
}
"#;
    let info_plist = format!(
        r#"<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>CFBundleIdentifier</key>
    <string>{pkg}</string>
    <key>CFBundleName</key>
    <string>{name}</string>
    <key>CFBundleExecutable</key>
    <string>{name}</string>
    <key>CFBundlePackageType</key>
    <string>APPL</string>
    <key>LSRequiresIPhoneOS</key>
    <true/>
</dict>
</plist>
"#,
        pkg = state.bundle_id,
        name = project_name
    );

    let project_yml = format!(
        r#"name: {name}
options:
  bundleIdPrefix: {pkg}
targets:
  {name}:
    type: application
    platform: iOS
    deploymentTarget: "15.0"
    sources: [Sources]
    resources: [Resources]
    settings:
      OTHER_LDFLAGS: ["-lfengine_player"]
"#,
        name = project_name,
        pkg = state.bundle_id
    );

    let build_sh = format!(
        r#"#!/usr/bin/env bash
set -euo pipefail
# Run on macOS with Xcode & `rustup target add aarch64-apple-ios`
cargo build -p fengine-player --lib --target aarch64-apple-ios --release --offline
xcodegen generate
xcodebuild -project "{name}.xcodeproj" -scheme "{name}" -configuration Release -archivePath "build/{name}.xcarchive" archive
"#,
        name = project_name
    );

    let _ = std::fs::write(src_dir.join("main.m"), main_m);
    let _ = std::fs::write(ios_dir.join("Info.plist"), info_plist);
    let _ = std::fs::write(ios_dir.join("project.yml"), project_yml);
    let _ = std::fs::write(ios_dir.join("build_ios.sh"), build_sh);

    state.status_log.push(format!(
        "SUCCESS: Generated iOS Xcode project bundle at {}",
        ios_dir.display()
    ));
    state.status_log.push(
        "Copy this folder to macOS (or GitHub Actions macOS runner) and run `./build_ios.sh` to build the .ipa (requires Xcode + Apple signing)."
            .to_string(),
    );
}
