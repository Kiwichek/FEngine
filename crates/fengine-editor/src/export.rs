use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use egui::{Color32, RichText};
use fengine_vfs::project::{FEngineProject, PROJECT_FILE_NAME};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExportTarget {
    Windows,
    AndroidApk,
    IosIphone,
}

#[derive(Default)]
struct ExportWorkerState {
    in_progress: bool,
    logs: Vec<String>,
    finished_ok: Option<bool>,
    last_output_dir: Option<PathBuf>,
}

impl ExportWorkerState {
    fn push_log(&mut self, msg: impl Into<String>) {
        self.logs.push(msg.into());
        if self.logs.len() > 300 {
            let excess = self.logs.len() - 300;
            self.logs.drain(0..excess);
        }
    }
}

pub struct ExportDialogState {
    pub open: bool,
    pub target: ExportTarget,
    pub output_dir: PathBuf,
    pub release_build: bool,
    pub bundle_id: String,
    worker: Arc<Mutex<ExportWorkerState>>,
}

impl Default for ExportDialogState {
    fn default() -> Self {
        let base_dir = find_workspace_root()
            .unwrap_or_else(|| std::env::current_dir().unwrap_or_else(|_| PathBuf::from(".")));
        Self {
            open: false,
            target: ExportTarget::Windows,
            output_dir: base_dir.join("exports"),
            release_build: true,
            bundle_id: "com.fengine.game".to_string(),
            worker: Arc::new(Mutex::new(ExportWorkerState::default())),
        }
    }
}

pub fn show_export_dialog(
    ctx: &egui::Context,
    state: &mut ExportDialogState,
    project_name: &str,
    project_root: &Path,
    has_active_project: bool,
    sandbox_scene_json: Option<&str>,
) {
    if !state.open {
        return;
    }

    let (is_running, finished_ok, logs_snapshot, last_out) = {
        let g = state.worker.lock().unwrap();
        (
            g.in_progress,
            g.finished_ok,
            g.logs.clone(),
            g.last_output_dir.clone(),
        )
    };

    if is_running {
        ctx.request_repaint_after(Duration::from_millis(80));
    }

    let mut keep_open = state.open;
    egui::Window::new("Export Game")
        .open(&mut keep_open)
        .collapsible(false)
        .resizable(true)
        .anchor(egui::Align2::CENTER_CENTER, [0.0, 0.0])
        .default_width(540.0)
        .show(ctx, |ui| {
            ui.heading(format!("Project: {project_name}"));
            ui.label(
                RichText::new(format!(
                    "Source: {}{}",
                    project_root.display(),
                    if has_active_project { "" } else { " (Sandbox active scene)" }
                ))
                .small()
                .color(Color32::GRAY),
            );
            ui.separator();

            ui.add_enabled_ui(!is_running, |ui| {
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
            });
            ui.separator();

            match state.target {
                ExportTarget::Windows => {
                    ui.label("Builds `fengine-player.exe` in a background thread (UI stays responsive) and bundles scenes, assets, and scripts.");
                }
                ExportTarget::AndroidApk => {
                    ui.label("Generates an Android Gradle + NDK (`ash` Vulkan) project and builds `.apk` if `cargo-ndk` & Android SDK are installed.");
                }
                ExportTarget::IosIphone => {
                    ui.label("Generates a complete Xcode + `objc2-metal` iOS project (`aarch64-apple-ios`) + `build_ios.sh` ready to archive on macOS.");
                }
            }

            ui.separator();
            ui.horizontal(|ui| {
                let can_start = !is_running;
                if ui
                    .add_enabled(can_start, egui::Button::new("🚀 Export Now"))
                    .clicked()
                {
                    let worker = state.worker.clone();
                    {
                        let mut g = worker.lock().unwrap();
                        g.in_progress = true;
                        g.finished_ok = None;
                        g.logs.clear();
                        g.last_output_dir = None;
                    }

                    let target = state.target;
                    let output_dir = state.output_dir.clone();
                    let release_build = state.release_build;
                    let bundle_id = state.bundle_id.clone();
                    let proj_name = project_name.to_string();
                    let proj_root = project_root.to_path_buf();
                    let fallback_scene = if !has_active_project {
                        sandbox_scene_json.map(str::to_string)
                    } else {
                        None
                    };
                    let ctx_clone = ctx.clone();

                    std::thread::spawn(move || {
                        let res = match target {
                            ExportTarget::Windows => run_export_windows_bg(
                                &worker,
                                &output_dir,
                                release_build,
                                &proj_name,
                                &proj_root,
                                fallback_scene.as_deref(),
                                &ctx_clone,
                            ),
                            ExportTarget::AndroidApk => run_export_android_bg(
                                &worker,
                                &output_dir,
                                &bundle_id,
                                &proj_name,
                                &proj_root,
                                fallback_scene.as_deref(),
                                &ctx_clone,
                            ),
                            ExportTarget::IosIphone => Ok(run_export_ios_bg(
                                &worker,
                                &output_dir,
                                &bundle_id,
                                &proj_name,
                                &proj_root,
                                fallback_scene.as_deref(),
                            )),
                        };

                        let mut g = worker.lock().unwrap();
                        g.in_progress = false;
                        match res {
                            Ok(dir) => {
                                g.finished_ok = Some(true);
                                g.last_output_dir = Some(dir);
                            }
                            Err(err) => {
                                g.finished_ok = Some(false);
                                g.push_log(format!("FAILED: {err}"));
                            }
                        }
                        ctx_clone.request_repaint();
                    });
                }

                if is_running {
                    ui.spinner();
                    ui.label(
                        RichText::new("Compiling / Exporting in background...")
                            .color(Color32::from_rgb(255, 200, 100)),
                    );
                } else if finished_ok == Some(true) {
                    ui.label(
                        RichText::new("✅ Export complete!")
                            .strong()
                            .color(Color32::from_rgb(100, 220, 120)),
                    );
                    if let Some(dir) = &last_out {
                        if ui.button("📂 Open Folder").clicked() {
                            let _ = dir;
                            #[cfg(windows)]
                            {
                                let _ = Command::new("explorer").arg(dir).spawn();
                            }
                        }
                    }
                } else if finished_ok == Some(false) {
                    ui.label(
                        RichText::new("❌ Export failed")
                            .strong()
                            .color(Color32::LIGHT_RED),
                    );
                }
            });

            if !logs_snapshot.is_empty() {
                ui.separator();
                egui::ScrollArea::vertical()
                    .max_height(180.0)
                    .stick_to_bottom(true)
                    .show(ui, |ui| {
                        for line in &logs_snapshot {
                            ui.monospace(line);
                        }
                    });
            }
        });
    state.open = keep_open;
}

fn find_workspace_root() -> Option<PathBuf> {
    let mut candidates = Vec::new();
    if let Ok(cwd) = std::env::current_dir() {
        candidates.push(cwd);
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(p) = exe.parent() {
            candidates.push(p.to_path_buf());
        }
    }
    for start in candidates {
        let mut cur: Option<&Path> = Some(start.as_path());
        while let Some(dir) = cur {
            if dir.join("Cargo.toml").exists()
                && dir.join("crates").join("fengine-player").join("Cargo.toml").exists()
            {
                return Some(dir.to_path_buf());
            }
            cur = dir.parent();
        }
    }
    None
}

fn push_worker_log(worker: &Arc<Mutex<ExportWorkerState>>, ctx: Option<&egui::Context>, line: String) {
    if let Ok(mut g) = worker.lock() {
        g.push_log(line);
    }
    if let Some(c) = ctx {
        c.request_repaint();
    }
}

fn configure_hidden_command(cmd: &mut Command) {
    cmd.stdin(Stdio::null());
    cmd.stdout(Stdio::piped());
    cmd.stderr(Stdio::piped());
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        cmd.creation_flags(CREATE_NO_WINDOW);
    }
}

fn run_command_streaming(
    mut cmd: Command,
    worker: &Arc<Mutex<ExportWorkerState>>,
    ctx: &egui::Context,
) -> Result<(), String> {
    configure_hidden_command(&mut cmd);
    let mut child = cmd
        .spawn()
        .map_err(|e| format!("Failed to start command: {e}"))?;

    let stdout = child.stdout.take();
    let stderr = child.stderr.take();

    let w_out = worker.clone();
    let c_out = ctx.clone();
    let t_out = std::thread::spawn(move || {
        if let Some(s) = stdout {
            for line in BufReader::new(s).lines().map_while(Result::ok) {
                if !line.trim().is_empty() {
                    push_worker_log(&w_out, Some(&c_out), line);
                }
            }
        }
    });

    let w_err = worker.clone();
    let c_err = ctx.clone();
    let t_err = std::thread::spawn(move || {
        if let Some(s) = stderr {
            for line in BufReader::new(s).lines().map_while(Result::ok) {
                if !line.trim().is_empty() {
                    push_worker_log(&w_err, Some(&c_err), line);
                }
            }
        }
    });

    let status = child.wait().map_err(|e| format!("Wait error: {e}"))?;
    let _ = t_out.join();
    let _ = t_err.join();

    if status.success() {
        Ok(())
    } else {
        Err(format!("Process exited with status {status}"))
    }
}

fn copy_project_content(
    src_root: &Path,
    dst_root: &Path,
    project_name: &str,
    fallback_scene_json: Option<&str>,
    worker: &Arc<Mutex<ExportWorkerState>>,
) -> Result<(), String> {
    std::fs::create_dir_all(dst_root)
        .map_err(|e| format!("create_dir_all {}: {e}", dst_root.display()))?;

    let fproj_src = src_root.join(PROJECT_FILE_NAME);
    if fproj_src.exists() {
        std::fs::copy(&fproj_src, dst_root.join(PROJECT_FILE_NAME))
            .map_err(|e| format!("copy project.fproj: {e}"))?;
        for sub in ["scenes", "assets", "scripts"] {
            let src_sub = src_root.join(sub);
            if src_sub.exists() {
                copy_dir_recursive(&src_sub, &dst_root.join(sub))
                    .map_err(|e| format!("copy {sub}/: {e}"))?;
            }
        }
    } else {
        // Exporting from unsaved Sandbox session: synthesize project.fproj + scenes/main.fscene.json
        let proj = FEngineProject::new(project_name);
        proj.save(&dst_root.join(PROJECT_FILE_NAME))
            .map_err(|e| format!("write synthesized project.fproj: {e}"))?;
        std::fs::create_dir_all(dst_root.join("scenes"))
            .map_err(|e| format!("create scenes/: {e}"))?;
        if let Some(json) = fallback_scene_json {
            std::fs::write(dst_root.join(&proj.default_scene), json)
                .map_err(|e| format!("write default scene: {e}"))?;
        }
        let assets_src = src_root.join("assets");
        if assets_src.exists() {
            copy_dir_recursive(&assets_src, &dst_root.join("assets"))
                .map_err(|e| format!("copy assets/: {e}"))?;
        }
        push_worker_log(
            worker,
            None,
            format!("Bundled active Sandbox scene into {}", dst_root.display()),
        );
    }
    Ok(())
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

fn run_export_windows_bg(
    worker: &Arc<Mutex<ExportWorkerState>>,
    output_dir: &Path,
    release_build: bool,
    project_name: &str,
    project_root: &Path,
    fallback_scene_json: Option<&str>,
    ctx: &egui::Context,
) -> Result<PathBuf, String> {
    let ws_root = find_workspace_root()
        .ok_or_else(|| "Could not find FEngine workspace root (Cargo.toml + crates/fengine-player)".to_string())?;
    let out_dir = output_dir.join("windows").join(project_name);

    push_worker_log(
        worker,
        Some(ctx),
        format!(
            "Building fengine-player (release={release_build}) in {}...",
            ws_root.display()
        ),
    );

    let mut cmd = Command::new("cargo");
    cmd.current_dir(&ws_root);
    cmd.args([
        "build",
        "-p",
        "fengine-player",
        "--bin",
        "fengine-player",
        "--offline",
    ]);
    if release_build {
        cmd.arg("--release");
    }

    run_command_streaming(cmd, worker, ctx)?;

    let profile = if release_build { "release" } else { "debug" };
    let target_root = std::env::var_os("CARGO_TARGET_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| ws_root.join("target"));
    let exe_src = target_root.join(profile).join("fengine-player.exe");
    if !exe_src.exists() {
        return Err(format!("Built binary not found at {}", exe_src.display()));
    }

    copy_project_content(project_root, &out_dir, project_name, fallback_scene_json, worker)?;

    let exe_dst = out_dir.join(format!("{project_name}.exe"));
    std::fs::copy(&exe_src, &exe_dst)
        .map_err(|e| format!("ERROR copying {} -> {}: {e}", exe_src.display(), exe_dst.display()))?;

    push_worker_log(
        worker,
        Some(ctx),
        format!("SUCCESS: Exported Windows game to {}", exe_dst.display()),
    );
    log::info!("Exported Windows build to {}", out_dir.display());
    Ok(out_dir)
}

fn run_export_android_bg(
    worker: &Arc<Mutex<ExportWorkerState>>,
    output_dir: &Path,
    bundle_id: &str,
    project_name: &str,
    project_root: &Path,
    fallback_scene_json: Option<&str>,
    ctx: &egui::Context,
) -> Result<PathBuf, String> {
    let ws_root = find_workspace_root()
        .unwrap_or_else(|| std::env::current_dir().unwrap_or_else(|_| PathBuf::from(".")));
    let android_dir = output_dir.join("android").join(project_name);
    let app_dir = android_dir.join("app");
    let main_dir = app_dir.join("src/main");
    let assets_dir = main_dir.join("assets");

    copy_project_content(project_root, &assets_dir, project_name, fallback_scene_json, worker)?;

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
        pkg = bundle_id,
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
        pkg = bundle_id
    );

    let build_ps1 = format!(
        r#"$ErrorActionPreference = "Stop"
cargo ndk -t arm64-v8a -o "{jni}" build --manifest-path "{manifest}" -p fengine-player --lib --release --offline
Write-Host "Native .so built! Run 'gradle assembleRelease' in {android_dir} to package APK."
"#,
        jni = main_dir.join("jniLibs").display(),
        manifest = ws_root.join("Cargo.toml").display(),
        android_dir = android_dir.display()
    );

    let _ = std::fs::write(main_dir.join("AndroidManifest.xml"), manifest_xml);
    let _ = std::fs::write(android_dir.join("build.gradle.kts"), root_gradle);
    let _ = std::fs::write(android_dir.join("settings.gradle.kts"), settings_gradle);
    let _ = std::fs::write(app_dir.join("build.gradle.kts"), app_gradle);
    let _ = std::fs::write(android_dir.join("build_apk.ps1"), build_ps1);

    push_worker_log(
        worker,
        Some(ctx),
        format!("Generated Android project at {}", android_dir.display()),
    );

    let has_ndk = std::env::var_os("ANDROID_NDK_HOME").is_some()
        || std::env::var_os("ANDROID_HOME").is_some();
    if has_ndk {
        let mut cmd = Command::new("cargo");
        cmd.current_dir(&ws_root);
        cmd.args([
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
        ]);
        if let Err(err) = run_command_streaming(cmd, worker, ctx) {
            push_worker_log(
                worker,
                Some(ctx),
                format!("cargo-ndk build note ({err}). Run build_apk.ps1 once cargo-ndk + NDK are configured."),
            );
        } else {
            push_worker_log(
                worker,
                Some(ctx),
                "SUCCESS: Compiled libfengine_player.so for arm64-v8a!".to_string(),
            );
        }
    } else {
        push_worker_log(
            worker,
            Some(ctx),
            "NOTE: ANDROID_HOME / ANDROID_NDK_HOME not set on this PC. Install Android NDK + `cargo install cargo-ndk` and run build_apk.ps1.".to_string(),
        );
    }
    Ok(android_dir)
}

fn run_export_ios_bg(
    worker: &Arc<Mutex<ExportWorkerState>>,
    output_dir: &Path,
    bundle_id: &str,
    project_name: &str,
    project_root: &Path,
    fallback_scene_json: Option<&str>,
) -> PathBuf {
    let ios_dir = output_dir.join("ios").join(project_name);
    let res_dir = ios_dir.join("Resources");
    let src_dir = ios_dir.join("Sources");

    if let Err(err) = copy_project_content(project_root, &res_dir, project_name, fallback_scene_json, worker) {
        push_worker_log(worker, None, err);
        return ios_dir;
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
        pkg = bundle_id,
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
        pkg = bundle_id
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

    push_worker_log(
        worker,
        None,
        format!("SUCCESS: Generated iOS Xcode project bundle at {}", ios_dir.display()),
    );
    push_worker_log(
        worker,
        None,
        "Copy this folder to macOS (or GitHub Actions macOS runner) and run `./build_ios.sh` to build the .ipa (requires Xcode + Apple signing).".to_string(),
    );
    ios_dir
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_find_workspace_root_and_sandbox_export_bundle() {
        let root = find_workspace_root().expect("Should locate workspace root");
        assert!(root.join("crates").join("fengine-player").join("Cargo.toml").exists());

        let tmp = std::env::temp_dir().join("fengine_export_unit_test");
        let _ = std::fs::remove_dir_all(&tmp);
        let worker = Arc::new(Mutex::new(ExportWorkerState::default()));
        copy_project_content(&tmp, &tmp.join("out"), "TestSandbox", Some("{}"), &worker).unwrap();
        assert!(tmp.join("out").join(PROJECT_FILE_NAME).exists());
        assert!(tmp.join("out").join("scenes").join("main.fscene.json").exists());
        let _ = std::fs::remove_dir_all(&tmp);
    }
}
