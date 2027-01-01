use std::ffi::OsString;
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use egui::{Color32, RichText};
use fengine_scene::{MeshKind, SceneSnapshot};
use fengine_vfs::project::{FEngineProject, PROJECT_FILE_NAME};

use crate::path_safety;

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
    // JSON snapshot of the scene currently open in the editor (including
    // unsaved changes). When provided it always wins over the scene file
    // on disk, so exporting right after editing ships what you see.
    live_scene_json: Option<Result<&str, &str>>,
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
        .default_width(560.0)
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
                    ui.label(
                        RichText::new("Reverse-domain id, e.g. com.fengine.game (auto-corrected if invalid).")
                            .small()
                            .color(Color32::GRAY),
                    );
                }

                ui.checkbox(&mut state.release_build, "Release Build (--release)");
            });
            ui.separator();

            match state.target {
                ExportTarget::Windows => {
                    ui.label("Builds fengine-player.exe on this PC and bundles the current editor scene, assets and scripts next to it. Keep the whole output folder together.");
                }
                ExportTarget::AndroidApk => {
                    ui.label("Builds an installable .apk (arm64 phone + x86_64 emulator). First run may download the NDK/Gradle if they are missing; Android SDK + JDK 17 are auto-detected (incl. portable .toolchain folders).");
                }
                ExportTarget::IosIphone => {
                    ui.label("Generates an XcodeGen project (aarch64-apple-ios, Metal). iOS builds must run on macOS with Xcode: copy the folder there and run ./build_ios.sh.");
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
                    let live_scene = live_scene_json.map(|result| {
                        result.map(str::to_string).map_err(str::to_string)
                    });
                    let ctx_clone = ctx.clone();

                    std::thread::spawn(move || {
                        let res = match target {
                            ExportTarget::Windows => run_export_windows_bg(
                                &worker,
                                &output_dir,
                                release_build,
                                &proj_name,
                                &proj_root,
                                live_scene.as_ref().map(|result| {
                                    result.as_ref().map(String::as_str).map_err(String::as_str)
                                }),
                                &ctx_clone,
                            ),
                            ExportTarget::AndroidApk => run_export_android_bg(
                                &worker,
                                &output_dir,
                                &bundle_id,
                                release_build,
                                &proj_name,
                                &proj_root,
                                live_scene.as_ref().map(|result| {
                                    result.as_ref().map(String::as_str).map_err(String::as_str)
                                }),
                                &ctx_clone,
                            ),
                            ExportTarget::IosIphone => run_export_ios_bg(
                                &worker,
                                &output_dir,
                                &bundle_id,
                                &proj_name,
                                &proj_root,
                                live_scene.as_ref().map(|result| {
                                    result.as_ref().map(String::as_str).map_err(String::as_str)
                                }),
                            ),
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
                            #[cfg(windows)]
                            {
                                let _ = Command::new(explorer_exe()).arg(dir).spawn();
                            }
                        }
                    }
                } else if finished_ok == Some(false) {
                    ui.label(
                        RichText::new("❌ Export failed — see log below")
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

// ---------------------------------------------------------------------------
// Path / toolchain discovery
// ---------------------------------------------------------------------------

fn is_workspace_root(dir: &Path) -> bool {
    dir.join("Cargo.toml").exists()
        && dir
            .join("crates")
            .join("fengine-player")
            .join("Cargo.toml")
            .exists()
}

fn find_workspace_root() -> Option<PathBuf> {
    // Explicit override wins (useful when the editor is launched from a
    // shortcut/explorer with an unrelated working directory).
    if let Ok(root) = std::env::var("FENGINE_WORKSPACE_ROOT") {
        let p = PathBuf::from(root);
        if is_workspace_root(&p) {
            return Some(p);
        }
    }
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
            if is_workspace_root(dir) {
                return Some(dir.to_path_buf());
            }
            cur = dir.parent();
        }
    }
    None
}

/// Finds a portable `.toolchain` folder (the layout used by
/// `setup_env.ps1`-style projects: `cargo/`, `rustup/`, `sdk/`, JDK and
/// Gradle side by side). Looks in the workspace itself first, then in
/// sibling project folders on the Desktop. This lets export "just work"
/// on machines whose Rust/Android tools live in such a portable folder
/// instead of a global install.
fn find_portable_toolchain(ws_root: &Path) -> Option<PathBuf> {
    let mut candidates: Vec<PathBuf> = vec![ws_root.join(".toolchain")];
    if let Some(user) = std::env::var_os("USERPROFILE") {
        let desktop = PathBuf::from(user).join("Desktop");
        if let Ok(rd) = std::fs::read_dir(&desktop) {
            for entry in rd.flatten() {
                candidates.push(entry.path().join(".toolchain"));
            }
        }
    }
    candidates
        .into_iter()
        .find(|c| c.join("cargo").join("bin").join("cargo.exe").exists() || c.join("sdk").is_dir())
}

struct CargoCmd {
    exe: PathBuf,
    /// Extra env vars the child cargo needs (portable rustup proxies
    /// fail with "no default toolchain" unless RUSTUP_HOME/CARGO_HOME
    /// point at their portable homes).
    envs: Vec<(OsString, OsString)>,
}

fn cargo_from_portable(toolchain_dir: &Path) -> Option<CargoCmd> {
    let exe = toolchain_dir.join("cargo").join("bin").join("cargo.exe");
    if !exe.exists() {
        return None;
    }
    let mut envs = vec![(
        OsString::from("CARGO_HOME"),
        toolchain_dir.join("cargo").into_os_string(),
    )];
    let rustup_home = toolchain_dir.join("rustup");
    if rustup_home.is_dir() {
        envs.push((OsString::from("RUSTUP_HOME"), rustup_home.into_os_string()));
    }
    Some(CargoCmd { exe, envs })
}

/// Resolves a usable `cargo` even when the editor was launched without
/// cargo on PATH (double-clicked .exe, shortcut, ...): $CARGO,
/// $CARGO_HOME/bin, ~/.cargo/bin, portable .toolchain folders, finally
/// plain "cargo" (PATH lookup by the OS).
fn resolve_cargo(ws_root: &Path) -> CargoCmd {
    let plain = |exe: PathBuf| CargoCmd {
        exe,
        envs: Vec::new(),
    };

    if let Some(cargo) = std::env::var_os("CARGO") {
        if !cargo.is_empty() {
            return plain(PathBuf::from(cargo));
        }
    }
    if let Some(home) = std::env::var_os("CARGO_HOME") {
        let p = PathBuf::from(&home).join("bin").join("cargo.exe");
        if p.exists() {
            return plain(p);
        }
    }
    if let Some(user) = std::env::var_os("USERPROFILE") {
        let p = PathBuf::from(&user)
            .join(".cargo")
            .join("bin")
            .join("cargo.exe");
        if p.exists() {
            return plain(p);
        }
    }
    if let Some(tc) = find_portable_toolchain(ws_root) {
        if let Some(cmd) = cargo_from_portable(&tc) {
            return cmd;
        }
    }
    plain(PathBuf::from("cargo"))
}

fn detect_android_sdk(ws_root: &Path) -> Option<PathBuf> {
    let mut candidates: Vec<PathBuf> = Vec::new();
    for var in ["ANDROID_HOME", "ANDROID_SDK_ROOT"] {
        if let Some(v) = std::env::var_os(var) {
            if !v.is_empty() {
                candidates.push(PathBuf::from(v));
            }
        }
    }
    if let Some(local) = std::env::var_os("LOCALAPPDATA") {
        candidates.push(PathBuf::from(&local).join("Android").join("Sdk"));
    }
    if let Some(user) = std::env::var_os("USERPROFILE") {
        candidates.push(
            PathBuf::from(&user)
                .join("AppData")
                .join("Local")
                .join("Android")
                .join("Sdk"),
        );
    }
    if let Some(tc) = find_portable_toolchain(ws_root) {
        candidates.push(tc.join("sdk"));
    }
    candidates.into_iter().find(|c| c.is_dir())
}

// ---------------------------------------------------------------------------
// Host C compiler provisioning (Windows export)
// ---------------------------------------------------------------------------
// Building fengine-player for Windows compiles Luau (C++) through the
// cc crate, which needs a working host C/C++ compiler. On a machine
// with only Rust installed (no Visual Studio, no MinGW) that fails deep
// inside the mlua-sys build script with an error that never mentions
// the real cause. So the Windows export makes sure a compiler exists:
//   1. trust $CC/$CXX from the environment,
//   2. use gcc/clang from PATH (or cl.exe inside a VS dev shell),
//   3. use a portable MinGW from a `.toolchain` folder,
//   4. otherwise download portable MinGW-w64 (winlibs UCRT, .7z via
//      tar.exe) once into %LOCALAPPDATA%\FEngine\mingw and use it,
//      including its dlltool/as on PATH for rustc's windows-gnu linking.
// (Zig was tried here first: `zig c++` compiles against its bundled
// libc++ headers, and the resulting objects then fail to link with the
// mingw/ld final link -- undefined libc++ symbols. A real MinGW gcc
// avoids that whole class of problems.)

/// Pinned winlibs MinGW-w64 UCRT build (x86_64, SEH, POSIX threads).
/// The .7z is ~112 MB; Windows' bundled tar.exe extracts it.
const MINGW_URL: &str = "https://github.com/brechtsanders/winlibs_mingw/releases/download/16.2.0posix-23.1.3-14.0.0-ucrt-r3/winlibs-x86_64-posix-seh-gcc-16.2.0-mingw-w64ucrt-14.0.0-r3.7z";
const MINGW_ARCHIVE: &str = "winlibs-x86_64-posix-seh-gcc-16.2.0-mingw-w64ucrt-14.0.0-r3.7z";

const DOWNLOAD_MINGW_PS1: &str = r#"$ProgressPreference = 'SilentlyContinue'
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
Invoke-WebRequest -UseBasicParsing -Uri '__MINGW_URL__' -OutFile '__ARCHIVE_PS__'
if (Test-Path '__DEST_PS__') { Remove-Item '__DEST_PS__' -Recurse -Force }
New-Item -ItemType Directory -Force -Path '__DEST_PS__' | Out-Null
& tar.exe -xf '__ARCHIVE_PS__' -C '__DEST_PS__'
if ($LASTEXITCODE -ne 0) { throw 'tar.exe failed to extract the MinGW archive' }
"#;

fn fengine_cache_dir() -> PathBuf {
    if let Some(local) = std::env::var_os("LOCALAPPDATA") {
        return PathBuf::from(local).join("FEngine");
    }
    if let Some(user) = std::env::var_os("USERPROFILE") {
        return PathBuf::from(user)
            .join("AppData")
            .join("Local")
            .join("FEngine");
    }
    PathBuf::from(".fengine-cache")
}

fn find_on_path(names: &[&str]) -> Option<PathBuf> {
    let path_var = std::env::var_os("PATH")?;
    for name in names {
        for dir in std::env::split_paths(&path_var) {
            let cand = dir.join(name);
            if cand.exists() {
                return Some(cand);
            }
        }
    }
    None
}

fn compiler_envs(cc: &Path, cxx: &Path, ar: &Path, ranlib: &Path) -> Vec<(OsString, OsString)> {
    let mut envs = Vec::new();
    let mut push = |k: &str, v: &Path| {
        envs.push((OsString::from(k), v.as_os_str().to_os_string()));
    };
    push("CC", cc);
    push("CC_x86_64_pc_windows_gnu", cc);
    push("CXX", cxx);
    push("CXX_x86_64_pc_windows_gnu", cxx);
    push("AR", ar);
    push("AR_x86_64_pc_windows_gnu", ar);
    push("RANLIB", ranlib);
    push("RANLIB_x86_64_pc_windows_gnu", ranlib);
    envs
}

/// Prepends a MinGW bin dir to PATH in the returned envs: rustc's
/// windows-gnu linking shells out to `dlltool` (which itself calls
/// `as`) and needs the real MinGW binutils reachable.
fn with_bin_on_path(
    mut envs: Vec<(OsString, OsString)>,
    bin_dir: &Path,
) -> Vec<(OsString, OsString)> {
    let existing = std::env::var_os("PATH").unwrap_or_default();
    let mut value = bin_dir.as_os_str().to_os_string();
    if !existing.is_empty() {
        value.push(";");
        value.push(existing);
    }
    envs.push((OsString::from("PATH"), value));
    envs
}

/// Finds `name` anywhere under `root` (bounded walk; the MinGW archive
/// layout has varied between releases, so do not hard-code it).
fn find_file_under(root: &Path, name: &str) -> Option<PathBuf> {
    let mut stack = vec![root.to_path_buf()];
    let mut visited = 0usize;
    while let Some(dir) = stack.pop() {
        visited += 1;
        if visited > 2000 {
            break;
        }
        let Ok(rd) = std::fs::read_dir(&dir) else {
            continue;
        };
        for entry in rd.flatten() {
            let p = entry.path();
            if entry.file_type().map(|t| t.is_dir()).unwrap_or(false) {
                stack.push(p);
            } else if entry.file_name().to_string_lossy() == name {
                return Some(p);
            }
        }
    }
    None
}

/// Returns the bin dir of a cached MinGW install, downloading and
/// extracting it on first use.
fn download_mingw(
    worker: &Arc<Mutex<ExportWorkerState>>,
    ctx: &egui::Context,
) -> Result<PathBuf, String> {
    let cache_root = fengine_cache_dir().join("mingw");
    if let Some(gcc) = find_file_under(&cache_root, "gcc.exe") {
        if let Some(bin) = gcc.parent() {
            return Ok(bin.to_path_buf());
        }
    }
    std::fs::create_dir_all(&cache_root)
        .map_err(|e| format!("create_dir_all {}: {e}", cache_root.display()))?;
    let archive = cache_root.join(MINGW_ARCHIVE);
    let dest = cache_root.join("extracted");
    let script = DOWNLOAD_MINGW_PS1
        .replace("__MINGW_URL__", MINGW_URL)
        .replace(
            "__ARCHIVE_PS__",
            &ps_single_quote(&archive.to_string_lossy()),
        )
        .replace("__DEST_PS__", &ps_single_quote(&dest.to_string_lossy()));
    let script_path = cache_root.join("download_mingw.ps1");
    write_text_file(&script_path, &script)?;
    let mut cmd = Command::new(powershell_exe());
    cmd.args(["-NoProfile", "-ExecutionPolicy", "Bypass", "-File"])
        .arg(&script_path);
    run_command_streaming(cmd, worker, ctx).map_err(|e| {
        format!(
            "{e}\nCould not download MinGW-w64 to use as the host C compiler. \
             Install the Visual Studio C++ Build Tools or MinGW-w64 manually, then export again."
        )
    })?;
    find_file_under(&cache_root, "gcc.exe")
        .and_then(|g| g.parent().map(PathBuf::from))
        .ok_or_else(|| {
            format!(
                "MinGW download finished but gcc.exe was not found under {}. \
                 Install the Visual Studio C++ Build Tools or MinGW-w64 manually and retry.",
                cache_root.display()
            )
        })
}

fn ensure_host_c_compiler(
    worker: &Arc<Mutex<ExportWorkerState>>,
    ctx: &egui::Context,
    ws_root: &Path,
) -> Result<Vec<(OsString, OsString)>, String> {
    #[cfg(not(windows))]
    {
        let _ = (worker, ctx, ws_root);
        return Ok(Vec::new());
    }
    #[cfg(windows)]
    {
        // 1) Explicit environment wins (editor launched from a VS/MinGW shell).
        for var in ["CC_x86_64_pc_windows_gnu", "CC"] {
            if std::env::var_os(var).is_some_and(|v| !v.is_empty()) {
                push_worker_log(
                    worker,
                    Some(ctx),
                    format!("Using host C compiler from ${var}."),
                );
                return Ok(Vec::new());
            }
        }
        // 2) gcc/clang already on PATH (cc/rustc find them by themselves).
        if let Some(cc) = find_on_path(&["gcc.exe", "x86_64-w64-mingw32-gcc.exe", "clang.exe"]) {
            push_worker_log(
                worker,
                Some(ctx),
                format!("Using host C compiler: {}", cc.display()),
            );
            return Ok(Vec::new());
        }
        // cl.exe is only usable inside a VS developer shell (INCLUDE/LIB set).
        if std::env::var_os("INCLUDE").is_some_and(|v| !v.is_empty())
            && find_on_path(&["cl.exe"]).is_some()
        {
            push_worker_log(
                worker,
                Some(ctx),
                "Using MSVC (cl.exe) from the VS environment.".to_string(),
            );
            return Ok(Vec::new());
        }
        // 3) Portable MinGW inside a .toolchain folder.
        if let Some(tc) = find_portable_toolchain(ws_root) {
            let mingw_bin = tc.join("mingw").join("bin");
            if mingw_bin.join("gcc.exe").exists() {
                push_worker_log(
                    worker,
                    Some(ctx),
                    format!("Using portable MinGW C compiler: {}", mingw_bin.display()),
                );
                return Ok(with_bin_on_path(
                    compiler_envs(
                        &mingw_bin.join("gcc.exe"),
                        &mingw_bin.join("g++.exe"),
                        &mingw_bin.join("ar.exe"),
                        &mingw_bin.join("ranlib.exe"),
                    ),
                    &mingw_bin,
                ));
            }
        }
        // 4) Download portable MinGW-w64 once into the per-user cache.
        push_worker_log(
            worker,
            Some(ctx),
            "No host C compiler found (needed to build the Luau script engine). \
             Downloading portable MinGW-w64 once (~112 MB) into %LOCALAPPDATA%\\FEngine\\mingw..."
                .to_string(),
        );
        let bin = download_mingw(worker, ctx)?;
        push_worker_log(
            worker,
            Some(ctx),
            format!("Using downloaded MinGW C compiler: {}", bin.display()),
        );
        Ok(with_bin_on_path(
            compiler_envs(
                &bin.join("gcc.exe"),
                &bin.join("g++.exe"),
                &bin.join("ar.exe"),
                &bin.join("ranlib.exe"),
            ),
            &bin,
        ))
    }
    #[cfg(not(windows))]
    Ok(Vec::new())
}

// ---------------------------------------------------------------------------
// Small utilities
// ---------------------------------------------------------------------------

fn push_worker_log(
    worker: &Arc<Mutex<ExportWorkerState>>,
    ctx: Option<&egui::Context>,
    line: String,
) {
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

#[cfg(windows)]
fn powershell_exe() -> PathBuf {
    if let Some(system_root) = std::env::var_os("WINDIR").or_else(|| std::env::var_os("SystemRoot"))
    {
        let system_exe = PathBuf::from(system_root)
            .join("System32")
            .join("WindowsPowerShell")
            .join("v1.0")
            .join("powershell.exe");
        if system_exe.is_file() {
            return system_exe;
        }
    }
    PathBuf::from(r"C:\Windows\System32\WindowsPowerShell\v1.0\powershell.exe")
}

#[cfg(not(windows))]
fn powershell_exe() -> PathBuf {
    PathBuf::from("powershell")
}

#[cfg(windows)]
fn explorer_exe() -> PathBuf {
    std::env::var_os("WINDIR")
        .or_else(|| std::env::var_os("SystemRoot"))
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(r"C:\Windows"))
        .join("explorer.exe")
}

fn run_command_streaming(
    mut cmd: Command,
    worker: &Arc<Mutex<ExportWorkerState>>,
    ctx: &egui::Context,
) -> Result<(), String> {
    let program = cmd.get_program().to_string_lossy().into_owned();
    configure_hidden_command(&mut cmd);
    let mut child = cmd.spawn().map_err(|e| {
        format!(
            "Could not start `{program}`: {e}. Is the toolchain installed \
             (Rust: https://rustup.rs) and reachable? An editor launched by \
             double-click may not inherit your shell PATH -- set the CARGO \
             env var or put cargo's bin folder on PATH."
        )
    })?;

    let stdout = child.stdout.take();
    let stderr = child.stderr.take();

    // Keep a tail of the output so failures can be summarised even after
    // the 300-line UI log has scrolled past the interesting part.
    let tail: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
    // ChildStdout/ChildStderr are distinct types; handle both explicitly.
    let t_out = {
        let w = worker.clone();
        let c = ctx.clone();
        let t = tail.clone();
        std::thread::spawn(move || {
            if let Some(s) = stdout {
                for line in BufReader::new(s).lines().map_while(Result::ok) {
                    if !line.trim().is_empty() {
                        push_worker_log(&w, Some(&c), line.clone());
                        if let Ok(mut g) = t.lock() {
                            g.push(line);
                            if g.len() > 30 {
                                let excess = g.len() - 30;
                                g.drain(0..excess);
                            }
                        }
                    }
                }
            }
        })
    };
    let t_err = {
        let w = worker.clone();
        let c = ctx.clone();
        let t = tail.clone();
        std::thread::spawn(move || {
            if let Some(s) = stderr {
                for line in BufReader::new(s).lines().map_while(Result::ok) {
                    if !line.trim().is_empty() {
                        push_worker_log(&w, Some(&c), line.clone());
                        if let Ok(mut g) = t.lock() {
                            g.push(line);
                            if g.len() > 30 {
                                let excess = g.len() - 30;
                                g.drain(0..excess);
                            }
                        }
                    }
                }
            }
        })
    };

    let status = child
        .wait()
        .map_err(|e| format!("Waiting for `{program}` failed: {e}"))?;
    let _ = t_out.join();
    let _ = t_err.join();

    if status.success() {
        Ok(())
    } else {
        let tail_text = tail.lock().map(|g| g.join("\n")).unwrap_or_default();
        Err(format!(
            "`{program}` exited with status {status}. Last output:\n{tail_text}"
        ))
    }
}

/// Filesystem-safe version of a project name (folder/exe/apk file name).
/// Keeps it non-empty and free of Windows-illegal characters, path
/// separators and characters that would break Gradle/Xcode generation.
fn sanitize_file_name(name: &str) -> String {
    let mut out = String::new();
    for ch in name.trim().chars() {
        match ch {
            c if c.is_alphanumeric() || c == '-' || c == '.' || c == '_' => out.push(c),
            ' ' | '\t' => out.push('_'),
            _ => out.push('_'),
        }
    }
    let out = out
        .trim_matches(|c| c == '.' || c == '_' || c == ' ')
        .to_string();
    if out.is_empty() {
        "FEngineGame".to_string()
    } else {
        if crate::path_safety::safe_file_name_component(&out) {
            out
        } else {
            // Windows device names such as CON and NUL remain reserved even
            // with extensions. Prefix all such edge cases with a stable name.
            format!("FEngine_{out}")
        }
    }
}

fn xml_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        if !(ch == '\t'
            || ch == '\n'
            || ch == '\r'
            || (' '..='\u{d7ff}').contains(&ch)
            || ('\u{e000}'..='\u{fffd}').contains(&ch)
            || ('\u{10000}'..='\u{10ffff}').contains(&ch))
        {
            continue;
        }
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&apos;"),
            _ => out.push(ch),
        }
    }
    out
}

/// Escapes a value for embedding in a PowerShell single-quoted string.
fn ps_single_quote(s: &str) -> String {
    s.replace(['\r', '\n'], " ").replace('\'', "''")
}

/// Escapes a value for embedding in a POSIX shell single-quoted string.
fn sh_single_quote(s: &str) -> String {
    s.replace(['\r', '\n'], " ").replace('\'', "'\\''")
}

/// Android applicationId / iOS bundle id rules: at least two dot-separated
/// segments, each starting with a letter and containing only
/// [a-zA-Z0-9_]. Invalid input is corrected instead of producing a
/// project that fails deep inside Gradle/Xcode with a cryptic error.
/// Returns (fixed_id, Some(note)) when a correction was applied.
fn validate_bundle_id(raw: &str) -> (String, Option<String>) {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return (
            "com.fengine.game".to_string(),
            Some("Bundle ID was empty; using com.fengine.game".to_string()),
        );
    }
    let mut segs: Vec<String> = trimmed
        .split('.')
        .map(|seg| {
            let mut fixed: String = seg
                .chars()
                .map(|c| {
                    if c.is_ascii_alphanumeric() || c == '_' {
                        c.to_ascii_lowercase()
                    } else {
                        '_'
                    }
                })
                .collect();
            // Trim leading/trailing underscores introduced by cleanup.
            fixed = fixed.trim_matches('_').to_string();
            if fixed.is_empty() {
                fixed.push_str("app");
            }
            if !fixed
                .chars()
                .next()
                .is_some_and(|c| c.is_ascii_alphabetic())
            {
                fixed = format!("app{fixed}");
            }
            fixed
        })
        .collect();
    if segs.len() < 2 {
        segs.push("game".to_string());
    }
    let fixed = segs.join(".");
    if fixed == trimmed {
        (fixed, None)
    } else {
        (
            fixed.clone(),
            Some(format!("Bundle ID corrected: '{trimmed}' -> '{fixed}'")),
        )
    }
}

/// Joins a manifest-relative path onto `base`, refusing absolute paths
/// and `..` traversal (manifests are user files; exports must never
/// write outside the destination folder).
fn safe_join(base: &Path, rel: &str) -> Option<PathBuf> {
    path_safety::safe_join(base, rel)
}

fn remove_dir_if_exists(path: &Path) -> Result<(), String> {
    if !path.is_absolute() {
        return Err(format!(
            "Refusing to delete non-absolute path {}",
            path.display()
        ));
    }
    match std::fs::symlink_metadata(path) {
        Ok(metadata) if metadata.file_type().is_symlink() => {
            #[cfg(windows)]
            let result = std::fs::remove_dir(path).or_else(|_| std::fs::remove_file(path));
            #[cfg(not(windows))]
            let result = std::fs::remove_file(path);
            result.map_err(|e| format!("Could not remove symlink at {}: {e}", path.display()))?;
        }
        Ok(metadata) if metadata.is_dir() => {
            std::fs::remove_dir_all(path).map_err(|e| {
                format!(
                    "Could not clear previous export at {}: {e}. \
                 Is the exported game still running from that folder? Close it and retry.",
                    path.display()
                )
            })?;
        }
        Ok(_) => {
            return Err(format!(
                "Refusing to remove non-directory export path {}",
                path.display()
            ));
        }
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
        Err(error) => return Err(format!("Could not inspect {}: {error}", path.display())),
    }
    Ok(())
}

fn write_text_file(path: &Path, content: &str) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)
            .map_err(|e| format!("create_dir_all {}: {e}", parent.display()))?;
    }
    let mut options = std::fs::OpenOptions::new();
    options.write(true).create(true).truncate(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.custom_flags(libc::O_NOFOLLOW);
    }
    #[cfg(windows)]
    {
        use std::os::windows::fs::OpenOptionsExt;
        const FILE_FLAG_OPEN_REPARSE_POINT: u32 = 0x0020_0000;
        options.custom_flags(FILE_FLAG_OPEN_REPARSE_POINT);
    }
    let mut file = options
        .open(path)
        .map_err(|e| format!("write {}: {e}", path.display()))?;
    use std::io::Write;
    file.write_all(content.as_bytes())
        .map_err(|e| format!("write {}: {e}", path.display()))
}

fn copy_dir_recursive(src: &Path, dst: &Path) -> std::io::Result<usize> {
    let mut count = 0usize;
    match std::fs::symlink_metadata(dst) {
        Ok(metadata) if metadata.file_type().is_symlink() || !metadata.is_dir() => {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                format!("unsafe export directory {}", dst.display()),
            ));
        }
        Ok(_) => {}
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => std::fs::create_dir(dst)?,
        Err(error) => return Err(error),
    }
    for entry in std::fs::read_dir(src)? {
        let entry = entry?;
        let ty = entry.file_type()?;
        let dst_path = dst.join(entry.file_name());
        if ty.is_dir() {
            count += copy_dir_recursive(&entry.path(), &dst_path)?;
        } else if ty.is_file() {
            match std::fs::symlink_metadata(&dst_path) {
                Ok(metadata) if metadata.file_type().is_symlink() || !metadata.is_file() => {
                    return Err(std::io::Error::new(
                        std::io::ErrorKind::InvalidData,
                        format!("unsafe export file {}", dst_path.display()),
                    ));
                }
                Ok(_) => {}
                Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
                Err(error) => return Err(error),
            }
            std::fs::copy(entry.path(), dst_path)?;
            count += 1;
        } else {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                format!(
                    "refusing to export symlink or special file {}",
                    entry.path().display()
                ),
            ));
        }
    }
    Ok(count)
}

/// All files under `root`, as '/'-separated paths relative to `root`.
fn collect_rel_files(root: &Path) -> Vec<String> {
    let mut out = Vec::new();
    let mut stack = vec![root.to_path_buf()];
    while let Some(dir) = stack.pop() {
        let Ok(rd) = std::fs::read_dir(&dir) else {
            continue;
        };
        for entry in rd.flatten() {
            let p = entry.path();
            if entry.file_type().map(|t| t.is_dir()).unwrap_or(false) {
                stack.push(p);
            } else if let Ok(rel) = p.strip_prefix(root) {
                out.push(rel.to_string_lossy().replace('\\', "/"));
            }
        }
    }
    out.sort();
    out
}

const ENTRY_SCRIPT_STUB: &str = "-- main.luau (generated by FEngine export: no entry script was found in the project)\n\nfunction on_init()\nend\n\nfunction on_update(dt: number)\nend\n";

fn project_relative_model_path(project_root: &Path, model_path: &str) -> Result<String, String> {
    let canonical_root = path_safety::canonical_project_root(project_root)
        .ok_or_else(|| format!("unsafe project root {}", project_root.display()))?;
    let input = Path::new(model_path);
    let candidate = if input.is_absolute() {
        input.to_path_buf()
    } else {
        let rel = path_safety::relative_path(model_path)
            .ok_or_else(|| format!("unsafe glTF path in scene: '{model_path}'"))?;
        canonical_root.join(rel)
    };
    let canonical_model = std::fs::canonicalize(&candidate)
        .map_err(|e| format!("resolve glTF model {}: {e}", candidate.display()))?;
    if !canonical_model.starts_with(&canonical_root) || !canonical_model.is_file() {
        return Err(format!(
            "glTF model must be a regular file inside project root: {}",
            candidate.display()
        ));
    }
    let relative = canonical_model.strip_prefix(&canonical_root).map_err(|_| {
        format!(
            "glTF model is outside project root: {}",
            candidate.display()
        )
    })?;
    let normalized = relative.to_string_lossy().replace('\\', "/");
    if path_safety::relative_path(&normalized).is_none() {
        return Err(format!("unsafe glTF model path: '{normalized}'"));
    }
    Ok(normalized)
}

fn normalize_export_scene(
    json: &str,
    project_root: &Path,
    assets_dir: &str,
) -> Result<(String, Vec<String>), String> {
    let mut snapshot: SceneSnapshot = crate::scene_io::parse_scene_json(json)
        .map_err(|e| format!("invalid scene for export: {e}"))?;
    let assets_rel = path_safety::relative_path(assets_dir)
        .ok_or_else(|| format!("unsafe assets directory in project manifest: '{assets_dir}'"))?;
    let mut model_paths = Vec::new();
    for (_, node) in snapshot.nodes.iter_mut() {
        let Some(renderer) = node.mesh_renderer.as_mut() else {
            continue;
        };
        let MeshKind::Gltf { path, .. } = &mut renderer.mesh else {
            continue;
        };
        let relative = project_relative_model_path(project_root, path)?;
        let relative_path = path_safety::relative_path(&relative)
            .ok_or_else(|| format!("unsafe normalized glTF path: '{relative}'"))?;
        if !relative_path.starts_with(&assets_rel) {
            return Err(format!(
                "glTF model '{relative}' must be under the project's assets directory '{assets_dir}'"
            ));
        }
        *path = relative.clone();
        model_paths.push(relative);
    }
    model_paths.sort();
    model_paths.dedup();
    let json = serde_json::to_string_pretty(&snapshot)
        .map_err(|e| format!("serialize normalized export scene: {e}"))?;
    Ok((json, model_paths))
}

/// Copies the playable project content (manifest + scenes/assets/scripts)
/// from `src_root` into `dst_root`, then overlays the editor's live scene
/// when available. Returns the manifest that describes the export.
/// Fails loudly when there is nothing playable to export instead of
/// shipping an empty game that starts black.
fn copy_project_content(
    src_root: &Path,
    dst_root: &Path,
    project_name: &str,
    live_scene_json: Option<Result<&str, &str>>,
    worker: &Arc<Mutex<ExportWorkerState>>,
) -> Result<FEngineProject, String> {
    path_safety::canonical_project_root(src_root)
        .ok_or_else(|| format!("Unsafe or missing project root: {}", src_root.display()))?;
    std::fs::create_dir_all(dst_root)
        .map_err(|e| format!("create_dir_all {}: {e}", dst_root.display()))?;
    path_safety::canonical_project_root(dst_root)
        .ok_or_else(|| format!("Unsafe or missing export root: {}", dst_root.display()))?;

    let src_manifest_path = safe_join(src_root, PROJECT_FILE_NAME).ok_or_else(|| {
        format!(
            "Unsafe or symlinked project manifest in {}",
            src_root.display()
        )
    })?;
    let has_manifest = match std::fs::symlink_metadata(&src_manifest_path) {
        Ok(metadata) if metadata.is_file() && !metadata.file_type().is_symlink() => true,
        Ok(_) => {
            return Err(format!(
                "Project manifest is not a regular file: {}",
                src_manifest_path.display()
            ))
        }
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => false,
        Err(error) => {
            return Err(format!(
                "inspect project manifest {}: {error}",
                src_manifest_path.display()
            ))
        }
    };
    let manifest = if has_manifest {
        let (_, text) = path_safety::read_project_regular_file(src_root, &src_manifest_path)
            .map_err(|e| format!("read {}: {e}", src_manifest_path.display()))?;
        let manifest: FEngineProject = serde_json::from_str(&text)
            .map_err(|e| format!("parse {}: {e}", src_manifest_path.display()))?;
        for (field, value) in [
            ("default scene", manifest.default_scene.as_str()),
            ("entry script", manifest.entry_script.as_str()),
            ("assets directory", manifest.assets_dir.as_str()),
        ] {
            if path_safety::relative_path(value).is_none() {
                return Err(format!(
                    "Unsafe {field} path in project manifest: '{value}'"
                ));
            }
        }
        manifest
    } else {
        FEngineProject::new(project_name)
    };

    let live_scene_json = match live_scene_json {
        Some(Ok(json)) => Some(json),
        Some(Err(error)) => return Err(format!("Could not serialize the current scene: {error}")),
        None => None,
    };

    if !has_manifest && live_scene_json.is_none() {
        return Err(format!(
            "Nothing to export: no {} in {} and no scene in the editor. \
             Open a project (or create a scene), save it, then export again.",
            PROJECT_FILE_NAME,
            src_root.display()
        ));
    }

    for (field, value) in [
        ("default scene", manifest.default_scene.as_str()),
        ("entry script", manifest.entry_script.as_str()),
        ("assets directory", manifest.assets_dir.as_str()),
    ] {
        if path_safety::relative_path(value).is_none() {
            return Err(format!(
                "Unsafe {field} path in project manifest: '{value}'"
            ));
        }
    }

    let source_scene = if let Some(json) = live_scene_json {
        Some(json.to_string())
    } else {
        let source_scene_path = safe_join(src_root, &manifest.default_scene).ok_or_else(|| {
            format!(
                "Unsafe default scene path in manifest: '{}'",
                manifest.default_scene
            )
        })?;
        if source_scene_path.is_file() {
            let snapshot = crate::scene_io::load_scene(&source_scene_path)
                .map_err(|error| format!("read scene {}: {error}", source_scene_path.display()))?;
            Some(serde_json::to_string_pretty(&snapshot).map_err(|error| {
                format!("serialize scene {}: {error}", source_scene_path.display())
            })?)
        } else {
            None
        }
    };
    let normalized_scene = source_scene
        .as_deref()
        .map(|json| normalize_export_scene(json, src_root, &manifest.assets_dir))
        .transpose()?;

    // Directories to bundle: derived from the manifest (scene dir,
    // script dir, assets dir) plus the conventional layout, de-duplicated.
    let mut dirs: Vec<String> = Vec::new();
    let mut push_dir = |rel: &str| {
        if let Some(path) = path_safety::relative_path(rel) {
            let rel = path.to_string_lossy().replace('\\', "/");
            if !dirs.iter().any(|d| d == &rel) {
                dirs.push(rel);
            }
        }
    };
    for p in [
        path_safety::relative_path(&manifest.default_scene)
            .expect("manifest paths validated")
            .parent()
            .map(|p| p.to_string_lossy().into_owned())
            .unwrap_or_default(),
        path_safety::relative_path(&manifest.entry_script)
            .expect("manifest paths validated")
            .parent()
            .map(|p| p.to_string_lossy().into_owned())
            .unwrap_or_default(),
    ] {
        push_dir(&p);
    }
    push_dir(&manifest.assets_dir.clone());
    for model_path in normalized_scene
        .as_ref()
        .into_iter()
        .flat_map(|(_, paths)| paths)
    {
        let model = path_safety::relative_path(model_path)
            .ok_or_else(|| format!("Unsafe glTF model path: '{model_path}'"))?;
        let src_model = safe_join(src_root, model_path)
            .ok_or_else(|| format!("Unsafe or symlinked glTF model path: '{model_path}'"))?;
        if !src_model.is_file() {
            return Err(format!("glTF model is missing: {}", src_model.display()));
        }
        if let Some(model_dir) = model
            .parent()
            .filter(|parent| !parent.as_os_str().is_empty())
        {
            push_dir(&model_dir.to_string_lossy());
        }
    }
    for legacy in ["scenes", "assets", "scripts"] {
        push_dir(legacy);
    }

    let mut copied = 0usize;
    for rel in &dirs {
        let src_sub = safe_join(src_root, rel).ok_or_else(|| {
            format!("Unsafe or symlinked source path in project manifest: '{rel}'")
        })?;
        if src_sub.is_dir() {
            let dst_sub = safe_join(dst_root, rel).ok_or_else(|| {
                format!("Unsafe or symlinked destination path in project manifest: '{rel}'")
            })?;
            copied +=
                copy_dir_recursive(&src_sub, &dst_sub).map_err(|e| format!("copy {rel}/: {e}"))?;
        }
    }

    // A model at the project root has no directory that can be copied by the
    // directory pass. Copy every referenced model explicitly as well; this is
    // also a final check that the normalized scene cannot point outside the
    // source project or through a symlink.
    if let Some((_, model_paths)) = &normalized_scene {
        for model_path in model_paths {
            let src_model = safe_join(src_root, model_path)
                .ok_or_else(|| format!("Unsafe or symlinked glTF model path: '{model_path}'"))?;
            if !src_model.is_file() {
                return Err(format!("glTF model is missing: {}", src_model.display()));
            }
            let dst_model = safe_join(dst_root, model_path)
                .ok_or_else(|| format!("Unsafe destination glTF model path: '{model_path}'"))?;
            if let Some(parent) = dst_model.parent() {
                std::fs::create_dir_all(parent)
                    .map_err(|e| format!("create_dir_all {}: {e}", parent.display()))?;
            }
            if !dst_model.exists() {
                std::fs::copy(&src_model, &dst_model)
                    .map_err(|e| format!("copy glTF model {}: {e}", src_model.display()))?;
                copied += 1;
            }
        }
    }

    // Always (re)write the manifest in the export so the bundled game
    // describes exactly what was copied.
    let manifest_dst = safe_join(dst_root, PROJECT_FILE_NAME)
        .ok_or_else(|| "Unsafe or symlinked destination manifest".to_string())?;
    let manifest_json = serde_json::to_string_pretty(&manifest)
        .map_err(|e| format!("serialize export manifest: {e}"))?;
    write_text_file(&manifest_dst, &manifest_json)?;

    // The editor's current scene (with unsaved edits) wins over disk.
    let scene_rel = manifest.default_scene.clone();
    let scene_dst = safe_join(dst_root, &scene_rel)
        .ok_or_else(|| format!("Unsafe default scene path in manifest: '{scene_rel}'"))?;
    if let Some((json, _)) = normalized_scene {
        if let Some(parent) = scene_dst.parent() {
            std::fs::create_dir_all(parent)
                .map_err(|e| format!("create_dir_all {}: {e}", parent.display()))?;
        }
        write_text_file(&scene_dst, &json)?;
        push_worker_log(
            worker,
            None,
            "Exporting the scene currently open in the editor (unsaved changes included)."
                .to_string(),
        );
    }

    if !scene_dst.exists() {
        return Err(format!(
            "Export aborted: default scene '{scene_rel}' is missing (looked for {}). \
             Save the scene in the editor (Ctrl+S) so it exists in the project, then export again.",
            scene_dst.display()
        ));
    }

    // Make sure the entry script exists so the player does not log a
    // missing script on every start.
    let script_rel = manifest.entry_script.clone();
    let script_dst = safe_join(dst_root, &script_rel)
        .ok_or_else(|| format!("Unsafe or symlinked entry script path: '{script_rel}'"))?;
    if !script_dst.exists() {
        if let Some(parent) = script_dst.parent() {
            std::fs::create_dir_all(parent)
                .map_err(|e| format!("create_dir_all {}: {e}", parent.display()))?;
        }
        write_text_file(&script_dst, ENTRY_SCRIPT_STUB)?;
        push_worker_log(
            worker,
            None,
            format!("No entry script found; wrote a stub at {script_rel}."),
        );
    }

    push_worker_log(
        worker,
        None,
        format!("Bundled {copied} project files into {}", dst_root.display()),
    );
    Ok(manifest)
}

fn export_subdir(output_dir: &Path, platform: &str, file_name: &str) -> Result<PathBuf, String> {
    std::fs::create_dir_all(output_dir)
        .map_err(|e| format!("create export folder {}: {e}", output_dir.display()))?;
    path_safety::canonical_project_root(output_dir)
        .ok_or_else(|| format!("Unsafe or missing export folder: {}", output_dir.display()))?;
    let rel = format!("{platform}/{file_name}");
    safe_join(output_dir, &rel).ok_or_else(|| {
        format!(
            "Export path contains a symlink or unsafe component: {}",
            rel
        )
    })
}

// ---------------------------------------------------------------------------
// Windows export
// ---------------------------------------------------------------------------

/// GNU ld cannot link fengine-player's cdylib on windows-gnu
/// (`error: export ordinal too large` from --export-all-symbols over
/// ~100k symbols). The desktop build only needs the .exe (the cdylib
/// artifact is for Android/iOS, which use clang/lld anyway), so for
/// windows-gnu hosts we add `-Wl,--exclude-all-symbols` via RUSTFLAGS:
/// the cdylib then links with no auto-exported symbols and ld is happy,
/// while the .exe is unaffected.
fn windows_gnu_link_flags_env(
    cargo: &CargoCmd,
    worker: &Arc<Mutex<ExportWorkerState>>,
    ctx: &egui::Context,
) -> Vec<(OsString, OsString)> {
    let mut out: Vec<(OsString, OsString)> = Vec::new();
    #[cfg(windows)]
    {
        let rustc_exe = cargo.exe.with_file_name("rustc.exe");
        if rustc_exe.exists() {
            let mut cmd = Command::new(&rustc_exe);
            cmd.arg("-vV");
            for (k, v) in &cargo.envs {
                cmd.env(k, v);
            }
            if let Ok(output) = cmd.output() {
                let text = String::from_utf8_lossy(&output.stdout);
                let host = text
                    .lines()
                    .find_map(|l| l.strip_prefix("host: "))
                    .unwrap_or("")
                    .trim()
                    .to_string();
                if host.contains("windows-gnu") {
                    let existing = std::env::var("RUSTFLAGS").unwrap_or_default();
                    let merged = if existing.contains("--exclude-all-symbols") {
                        existing
                    } else if existing.trim().is_empty() {
                        "-C link-arg=-Wl,--exclude-all-symbols".to_string()
                    } else {
                        format!("{} -C link-arg=-Wl,--exclude-all-symbols", existing.trim())
                    };
                    push_worker_log(
                        worker,
                        Some(ctx),
                        "windows-gnu host: adding -Wl,--exclude-all-symbols (GNU ld cannot link the player cdylib otherwise).".to_string(),
                    );
                    out.push((OsString::from("RUSTFLAGS"), OsString::from(merged)));
                }
            }
        }
    }
    out
}

/// A MinGW-built player exe imports libstdc++-6.dll (and transitively
/// libwinpthread). Without those next to the exe the game exits
/// instantly with no error on machines without MinGW — copy every
/// runtime DLL found next to the compiler we built with.
fn copy_mingw_runtime_dlls(
    out_dir: &Path,
    cc_envs: &[(OsString, OsString)],
    worker: &Arc<Mutex<ExportWorkerState>>,
    ctx: &egui::Context,
) {
    let mut bin_dirs: Vec<PathBuf> = Vec::new();
    for (k, v) in cc_envs {
        if k == "CC" {
            if let Some(parent) = Path::new(v).parent() {
                bin_dirs.push(parent.to_path_buf());
            }
        }
    }
    if let Some(gcc) = find_on_path(&["gcc.exe", "g++.exe"]) {
        if let Some(parent) = gcc.parent() {
            bin_dirs.push(parent.to_path_buf());
        }
    }
    let mut copied = Vec::new();
    for dir in &bin_dirs {
        for name in [
            "libstdc++-6.dll",
            "libgcc_s_seh-1.dll",
            "libwinpthread-1.dll",
            "libssp-0.dll",
        ] {
            let src = dir.join(name);
            let dst = out_dir.join(name);
            if src.exists() && !dst.exists() && std::fs::copy(&src, &dst).is_ok() {
                copied.push(name.to_string());
            }
        }
    }
    if !copied.is_empty() {
        push_worker_log(
            worker,
            Some(ctx),
            format!(
                "Copied MinGW runtime DLLs next to the exe: {}",
                copied.join(", ")
            ),
        );
    }
}

fn run_export_windows_bg(
    worker: &Arc<Mutex<ExportWorkerState>>,
    output_dir: &Path,
    release_build: bool,
    project_name: &str,
    project_root: &Path,
    live_scene_json: Option<Result<&str, &str>>,
    ctx: &egui::Context,
) -> Result<PathBuf, String> {
    let ws_root = find_workspace_root().ok_or_else(|| {
        "Could not find the FEngine workspace root (folder with Cargo.toml + crates/fengine-player). \
         Launch the editor from the workspace folder, or set FENGINE_WORKSPACE_ROOT to it."
            .to_string()
    })?;
    let file_name = sanitize_file_name(project_name);
    let out_dir = export_subdir(output_dir, "windows", &file_name)?;

    let cargo = resolve_cargo(&ws_root);
    push_worker_log(
        worker,
        Some(ctx),
        format!(
            "Windows export: workspace={}, cargo={}, release={}",
            ws_root.display(),
            cargo.exe.display(),
            release_build
        ),
    );
    push_worker_log(
        worker,
        Some(ctx),
        format!("Building fengine-player (this can take a few minutes on first run)..."),
    );

    // Luau (C++) needs a host C compiler; provision one if the machine
    // has none (see ensure_host_c_compiler) instead of failing obscurely.
    let cc_envs = ensure_host_c_compiler(worker, ctx, &ws_root)?;
    // GNU ld cannot link the player cdylib on windows-gnu; work around it.
    let lld_envs = windows_gnu_link_flags_env(&cargo, worker, ctx);

    let mut cmd = Command::new(&cargo.exe);
    cmd.current_dir(&ws_root);
    for (k, v) in &cargo.envs {
        cmd.env(k, v);
    }
    for (k, v) in &cc_envs {
        cmd.env(k, v);
    }
    for (k, v) in &lld_envs {
        cmd.env(k, v);
    }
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
    run_command_streaming(cmd, worker, ctx)
        .map_err(|e| format!("{e}\nWindows build failed. The exported folder was NOT updated."))?;

    let profile = if release_build { "release" } else { "debug" };
    let target_root = match std::env::var_os("CARGO_TARGET_DIR") {
        Some(v) if !v.is_empty() => {
            let p = PathBuf::from(&v);
            if p.is_absolute() {
                p
            } else {
                ws_root.join(p)
            }
        }
        _ => ws_root.join("target"),
    };
    let exe_src = target_root.join(profile).join("fengine-player.exe");
    if !exe_src.exists() {
        return Err(format!(
            "Build reported success but the binary is missing at {}. \
             Check CARGO_TARGET_DIR / target directory settings.",
            exe_src.display()
        ));
    }

    // Start from a clean folder so stale assets/exes from previous
    // exports can never leak into (or be mistaken for) this build.
    remove_dir_if_exists(&out_dir)?;
    copy_project_content(
        project_root,
        &out_dir,
        project_name,
        live_scene_json,
        worker,
    )?;

    let exe_dst = out_dir.join(format!("{file_name}.exe"));
    std::fs::copy(&exe_src, &exe_dst).map_err(|e| {
        format!(
            "Could not copy {} -> {}: {e}. Is a previously exported game still running from that folder?",
            exe_src.display(),
            exe_dst.display()
        )
    })?;

    copy_mingw_runtime_dlls(&out_dir, &cc_envs, worker, ctx);

    let exe_size_mb =
        std::fs::metadata(&exe_dst).map(|m| m.len()).unwrap_or(0) as f64 / 1_000_000.0;
    let _ = std::fs::write(
        out_dir.join("export_info.txt"),
        format!(
            "FEngine Windows export\nProject: {project_name}\nExecutable: {file_name}.exe ({exe_size_mb:.1} MB)\nProfile: {profile}\nSource project: {}\n\nRun {file_name}.exe from this folder. Keep the whole folder together -- the game loads its scene/assets from here and will not find them if you copy the .exe alone.\n",
            project_root.display()
        ),
    );

    push_worker_log(
        worker,
        Some(ctx),
        format!(
            "SUCCESS: Exported Windows game ({exe_size_mb:.1} MB): {}",
            exe_dst.display()
        ),
    );
    Ok(out_dir)
}

// ---------------------------------------------------------------------------
// Android export
// ---------------------------------------------------------------------------

/// PowerShell builder shipped inside every generated Android project.
/// It finds (or installs/downloads) everything needed, builds the Rust
/// cdylib for both ABIs with the NDK clang directly (no cargo-ndk
/// dependency), then packages a signed, installable APK with Gradle.
/// Tokens __WS_ROOT_PS__ / __APK_NAME_PS__ are replaced at generation.
const BUILD_APK_PS1: &str = r##"# FEngine Android APK builder (generated by the FEngine editor).
# Safe to re-run manually:  .\build_apk.bat   (or: .\build_apk.ps1 -Release)
param([switch]$Release)

$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12

$ProjectName = '__APK_NAME_PS__'
$WsRoot      = '__WS_ROOT_PS__'
$AndroidDir  = $PSScriptRoot
$AppDir      = Join-Path $AndroidDir 'app'
$Profile     = if ($Release) { 'release' } else { 'debug' }

function Log([string]$Msg) { Write-Host "[export] $Msg" }
function Fail([string]$Msg) { throw "FEngine Android export FAILED: $Msg" }

function Invoke-Step {
    param([string]$File, [string[]]$StepArgs, [string]$What)
    Log $What
    & $File @StepArgs
    if ($LASTEXITCODE -ne 0) { Fail "$What exited with code $LASTEXITCODE" }
}

function Test-Java17([string]$HomeDir) {
    if ([string]::IsNullOrWhiteSpace($HomeDir)) { return $false }
    $java = Join-Path $HomeDir 'bin\java.exe'
    if (-not (Test-Path $java)) { $java = Join-Path $HomeDir 'bin\java' }
    if (-not (Test-Path $java)) { return $false }
    # `java -version` writes to stderr; under $ErrorActionPreference='Stop'
    # PowerShell 5.1 turns that redirected stderr into a terminating
    # NativeCommandError and kills the whole build. Relax it locally.
    $oldEap = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'
    try {
        $ver = (& $java -version 2>&1 | ForEach-Object { "$_" } | Select-Object -First 1)
    } finally {
        $ErrorActionPreference = $oldEap
    }
    if ($ver -match '"(\d+)') { return [int]$Matches[1] -ge 17 }
    return $false
}

function Find-PortableToolchain {
    # A project folder may carry a portable .toolchain (Rust + Android
    # SDK + JDK + Gradle side by side). Reuse it when present instead of
    # requiring a machine-wide install.
    $candidates = @()
    $candidates += (Join-Path $WsRoot '.toolchain')
    $desktop = Join-Path $env:USERPROFILE 'Desktop'
    if (Test-Path $desktop) {
        foreach ($d in (Get-ChildItem $desktop -Directory -ErrorAction SilentlyContinue)) {
            $candidates += (Join-Path $d.FullName '.toolchain')
        }
    }
    foreach ($c in $candidates) {
        if ((Test-Path (Join-Path $c 'sdk')) -or (Test-Path (Join-Path $c 'cargo\bin\cargo.exe'))) { return $c }
    }
    return $null
}
$Portable = Find-PortableToolchain
if ($Portable) { Log "Portable toolchain found: $Portable" }

function Find-Sdk {
    $cands = @($env:ANDROID_HOME, $env:ANDROID_SDK_ROOT)
    $cands += (Join-Path $env:LOCALAPPDATA 'Android\Sdk')
    $cands += (Join-Path $env:USERPROFILE 'AppData\Local\Android\Sdk')
    if ($Portable) { $cands += (Join-Path $Portable 'sdk') }
    foreach ($c in $cands) {
        if ($c -and (Test-Path $c)) { return (Resolve-Path $c).Path }
    }
    return $null
}

function Find-JavaHome {
    $cands = @($env:JAVA_HOME)
    $cands += (Join-Path $env:ProgramFiles 'Android\Android Studio\jbr')
    if (${env:ProgramFiles(x86)}) { $cands += (Join-Path ${env:ProgramFiles(x86)} 'Android\Android Studio\jbr') }
    $cands += (Join-Path $env:LOCALAPPDATA 'Programs\Android Studio\jbr')
    if ($Portable) {
        $jdkRoot = Join-Path $Portable 'jdk-extract'
        if (Test-Path $jdkRoot) {
            $javaExe = Get-ChildItem $jdkRoot -Filter 'java.exe' -Recurse -ErrorAction SilentlyContinue |
                Where-Object { $_.FullName -match '\\bin\\java\.exe$' } | Select-Object -First 1
            if ($javaExe) { $cands += (Split-Path (Split-Path $javaExe.FullName -Parent) -Parent) }
        }
        $cands += (Join-Path $Portable 'jdk')
    }
    foreach ($c in $cands) { if (Test-Java17 $c) { return $c } }
    $cmd = Get-Command java -ErrorAction SilentlyContinue
    if ($cmd) {
        $homeFromPath = Split-Path (Split-Path $cmd.Source -Parent) -Parent
        if (Test-Java17 $homeFromPath) { return $homeFromPath }
    }
    return $null
}

function Find-Cargo {
    $cands = @()
    if ($env:CARGO) { $cands += $env:CARGO }
    if ($env:CARGO_HOME) { $cands += (Join-Path $env:CARGO_HOME 'bin\cargo.exe') }
    $cands += (Join-Path $env:USERPROFILE '.cargo\bin\cargo.exe')
    if ($Portable) { $cands += (Join-Path $Portable 'cargo\bin\cargo.exe') }
    foreach ($c in $cands) { if ($c -and (Test-Path $c)) { return $c } }
    $cmd = Get-Command cargo -ErrorAction SilentlyContinue
    if ($cmd) { return $cmd.Source }
    return $null
}

function Apply-PortableRustEnv([string]$CargoExe) {
    # rustup proxies need RUSTUP_HOME/CARGO_HOME pointing at their homes.
    if ($Portable) {
        $tcCargo = Join-Path $Portable 'cargo'
        $cargoHome = Split-Path (Split-Path $CargoExe -Parent) -Parent
        if ($cargoHome -eq $tcCargo) {
            $env:CARGO_HOME = $tcCargo
            $rustupHome = Join-Path $Portable 'rustup'
            if (Test-Path $rustupHome) { $env:RUSTUP_HOME = $rustupHome }
        }
    }
}

function Find-Ndk([string]$SdkDir) {
    $cands = @($env:ANDROID_NDK_HOME, $env:ANDROID_NDK_ROOT)
    $ndkRoot = Join-Path $SdkDir 'ndk'
    if (Test-Path $ndkRoot) {
        $dirs = Get-ChildItem $ndkRoot -Directory -ErrorAction SilentlyContinue |
            Where-Object { Test-Path (Join-Path $_.FullName 'toolchains\llvm') } |
            Sort-Object { try { [Version]$_.Name } catch { [Version]'0.0' } } -Descending
        foreach ($d in $dirs) { $cands += $d.FullName }
    }
    $cands += (Join-Path $SdkDir 'ndk-bundle')
    foreach ($c in $cands) {
        if ($c -and (Test-Path (Join-Path $c 'toolchains\llvm'))) { return $c }
    }
    return $null
}

function Find-SdkManager([string]$SdkDir) {
    $root = Join-Path $SdkDir 'cmdline-tools'
    if (-not (Test-Path $root)) { return $null }
    $dirs = Get-ChildItem $root -Directory -ErrorAction SilentlyContinue | Sort-Object Name -Descending
    foreach ($d in $dirs) {
        $m = Join-Path $d.FullName 'bin\sdkmanager.bat'
        if (Test-Path $m) { return $m }
    }
    return $null
}

# --- Locate everything ------------------------------------------------------
if (-not (Test-Path (Join-Path $WsRoot 'Cargo.toml'))) {
    Fail "FEngine workspace not found at '$WsRoot' (no Cargo.toml there). If you moved the exported folder, edit `$WsRoot at the top of this script."
}

$Sdk = Find-Sdk
if (-not $Sdk) { Fail "Android SDK not found. Install Android Studio (it includes the SDK) or set ANDROID_HOME to an existing SDK folder, then re-run." }
Log "Android SDK: $Sdk"

$JavaHome = Find-JavaHome
if (-not $JavaHome) { Fail "No JDK 17+ found. Install Android Studio (bundled JBR counts) or JDK 17, then re-run." }
$env:JAVA_HOME = $JavaHome
$env:Path = (Join-Path $JavaHome 'bin') + ';' + $env:Path
Log "JDK: $JavaHome"

$Cargo = Find-Cargo
if (-not $Cargo) { Fail "cargo not found. Install Rust from https://rustup.rs (or a portable .toolchain), then re-run." }
Apply-PortableRustEnv $Cargo
Log "cargo: $Cargo"

# Host build scripts are linked with the windows-gnu linker on this host;
# rustc shells out to `dlltool` (which itself calls `as`) to create import
# libraries, and a bare rustup install has neither on PATH (release builds
# hit this reliably). Put a MinGW binutils dir on PATH when available.
$mingwBin = $null
if ($Portable -and (Test-Path (Join-Path $Portable 'mingw\bin\dlltool.exe'))) {
    $mingwBin = Join-Path $Portable 'mingw\bin'
} elseif (Get-Command dlltool -ErrorAction SilentlyContinue) {
    $mingwBin = Split-Path (Get-Command dlltool).Source -Parent
}
if ($mingwBin) {
    $env:Path = "$mingwBin;$env:Path"
    Log "MinGW binutils on PATH (dlltool/as for host linking): $mingwBin"
} else {
    Log "WARNING: dlltool not found; if host build-script linking fails, install MinGW-w64 or run tools\setup_toolchain.ps1 (from the FEngine repo)."
}

$Ndk = Find-Ndk $Sdk
if (-not $Ndk) {
    $sm = Find-SdkManager $Sdk
    if ($sm) {
        Log "Android NDK not found -- installing 'ndk;26.3.11579264' via sdkmanager (one-time download; accepting licenses automatically)..."
        try {
            1..30 | ForEach-Object { 'y' } | & $sm --sdk_root=$Sdk --licenses | Out-Null
            Invoke-Step $sm @("--sdk_root=$Sdk", 'ndk;26.3.11579264') "Installing Android NDK"
        } catch {
            Log "WARNING: NDK install via sdkmanager did not complete ($($_.Exception.Message))"
        }
        $Ndk = Find-Ndk $Sdk
    }
    if (-not $Ndk) {
        $hint = "Install it with Android Studio (SDK Manager > NDK) or: sdkmanager `"ndk;26.3.11579264`", then re-run."
        if ($sm) { $hint = "Install it with: `"$sm`" --sdk_root=`"$Sdk`" `"ndk;26.3.11579264`" (or via Android Studio > SDK Manager > NDK), then re-run." }
        Fail "Android NDK not found under $Sdk. $hint"
    }
}
Log "Android NDK: $Ndk"

$needPkgs = @()
if (-not (Test-Path (Join-Path $Sdk 'platforms\android-34'))) { $needPkgs += 'platforms;android-34' }
if (-not (Test-Path (Join-Path $Sdk 'build-tools\34.0.0'))) { $needPkgs += 'build-tools;34.0.0' }
if ($needPkgs.Count -gt 0) {
    $sm = Find-SdkManager $Sdk
    if ($sm) {
        Log "Installing missing SDK packages: $($needPkgs -join ', ')"
        try { 1..30 | ForEach-Object { 'y' } | & $sm --sdk_root=$Sdk --licenses | Out-Null } catch {}
        Invoke-Step $sm (@("--sdk_root=$Sdk") + $needPkgs) "Installing SDK packages"
    } else {
        Log "WARNING: sdkmanager not found; Gradle will try to auto-download: $($needPkgs -join ', ')"
    }
}

# Rust Android targets (best effort via rustup; cargo will explain clearly if missing).
$RustupExe = $null
if ($Portable -and (Test-Path (Join-Path $Portable 'cargo\bin\rustup.exe'))) {
    $RustupExe = Join-Path $Portable 'cargo\bin\rustup.exe'
} elseif (Get-Command rustup -ErrorAction SilentlyContinue) {
    $RustupExe = (Get-Command rustup).Source
}
if ($RustupExe) {
    Log "Ensuring Rust targets aarch64-linux-android + x86_64-linux-android (rustup)..."
    & $RustupExe target add aarch64-linux-android x86_64-linux-android
    if ($LASTEXITCODE -ne 0) { Log "WARNING: rustup target add exited $LASTEXITCODE (offline?); the cargo build below will say if a target is missing." }
}

# --- Build the native library for each ABI ----------------------------------
# cargo-ndk is intentionally NOT required: we set the same linker/CC env
# vars it would, pointing at the NDK's clang wrappers for API 26 (= minSdk).
$LlvmBin = Join-Path $Ndk 'toolchains\llvm\prebuilt\windows-x86_64\bin'
if (-not (Test-Path $LlvmBin)) { Fail "NDK clang toolchain not found at $LlvmBin (incomplete NDK install?)." }
$Api = '26'
$TargetBase = if ($env:CARGO_TARGET_DIR) { $env:CARGO_TARGET_DIR } else { Join-Path $WsRoot 'target' }

$abis = @(
    @{ Abi = 'arm64-v8a'; Triple = 'aarch64-linux-android' },
    @{ Abi = 'x86_64';    Triple = 'x86_64-linux-android' }
)

# Run cargo from the workspace root so Cargo discovers .cargo/config.toml
# (vendored offline sources) even when this script is launched by hand
# from the exported Android folder somewhere else on disk.
Push-Location $WsRoot
try {
    foreach ($a in $abis) {
        $triple = $a.Triple
        $abi = $a.Abi
        $clang = Join-Path $LlvmBin "$triple$Api-clang.cmd"
        $clangxx = Join-Path $LlvmBin "$triple$Api-clang++.cmd"
        $llvmAr = Join-Path $LlvmBin 'llvm-ar.exe'
        $llvmRanlib = Join-Path $LlvmBin 'llvm-ranlib.exe'
        if (-not (Test-Path $clang)) { Fail "NDK linker wrapper not found: $clang" }
        $envName = ($triple -replace '-', '_').ToUpper()
        $tripleUs = ($triple -replace '-', '_')
        Set-Item -Path "env:CARGO_TARGET_${envName}_LINKER" -Value $clang
        Set-Item -Path "env:CC_${tripleUs}" -Value $clang
        Set-Item -Path "env:CXX_${tripleUs}" -Value $clangxx
        Set-Item -Path "env:AR_${tripleUs}" -Value $llvmAr
        Set-Item -Path "env:RANLIB_${tripleUs}" -Value $llvmRanlib

        $cargoArgs = @('build', '--manifest-path', (Join-Path $WsRoot 'Cargo.toml'), '-p', 'fengine-player', '--lib', '--target', $triple, '--offline')
        if ($Release) { $cargoArgs += '--release' }
        Invoke-Step $Cargo $cargoArgs "Building native library for $abi ($triple, $Profile)..."

        $srcSo = Join-Path $TargetBase "$triple\$Profile\libfengine_player.so"
        if (-not (Test-Path $srcSo)) { Fail "Built library not found at $srcSo" }
        $jniDir = Join-Path $AppDir "src\main\jniLibs\$abi"
        New-Item -ItemType Directory -Force -Path $jniDir | Out-Null
        Copy-Item -Path $srcSo -Destination (Join-Path $jniDir 'libfengine_player.so') -Force
        Log "Placed libfengine_player.so for $abi"
    }
} finally {
    Pop-Location
}

# --- Gradle: wrapper, PATH, portable .toolchain, or one-time download -------
$GradleBat = $null
$wrapperBat = Join-Path $AndroidDir 'gradlew.bat'
if (Test-Path $wrapperBat) {
    $GradleBat = $wrapperBat
} elseif ($Portable -and (Test-Path (Join-Path $Portable 'gradle-8.7\bin\gradle.bat'))) {
    $GradleBat = Join-Path $Portable 'gradle-8.7\bin\gradle.bat'
} elseif (Get-Command gradle -ErrorAction SilentlyContinue) {
    $GradleBat = (Get-Command gradle).Source
} else {
    $cache = Join-Path $env:LOCALAPPDATA 'FEngine\gradle-8.7'
    $GradleBat = Join-Path $cache 'gradle-8.7\bin\gradle.bat'
    if (-not (Test-Path $GradleBat)) {
        $zip = Join-Path $cache 'gradle-8.7-bin.zip'
        New-Item -ItemType Directory -Force -Path $cache | Out-Null
        Log "Gradle not found -- downloading Gradle 8.7 (one-time, ~120 MB)..."
        try {
            Invoke-WebRequest -Uri 'https://services.gradle.org/distributions/gradle-8.7-bin.zip' -OutFile $zip -UseBasicParsing
        } catch {
            Fail "Gradle download failed ($($_.Exception.Message)). Install Gradle 8.7+ or Android Studio, then re-run."
        }
        Expand-Archive -Path $zip -DestinationPath $cache -Force
    }
}
Log "Gradle: $GradleBat"

$sdkEscaped = $Sdk.Replace('\', '\\').Replace(':', '\:')
Set-Content -Path (Join-Path $AndroidDir 'local.properties') -Value "sdk.dir=$sdkEscaped" -Encoding ASCII

$task = if ($Release) { 'assembleRelease' } else { 'assembleDebug' }
Push-Location $AndroidDir
try {
    Invoke-Step $GradleBat @($task, '--console=plain') "Running gradle $task..."
} finally {
    Pop-Location
}

$apkSrc = if ($Release) {
    Join-Path $AppDir 'build\outputs\apk\release\app-release.apk'
} else {
    Join-Path $AppDir 'build\outputs\apk\debug\app-debug.apk'
}
if (-not (Test-Path $apkSrc)) { Fail "APK was not produced at $apkSrc" }
$apkDst = Join-Path $AndroidDir "$ProjectName.apk"
Copy-Item -Path $apkSrc -Destination $apkDst -Force
Log "SUCCESS: APK ready: $apkDst"
$adb = Join-Path $Sdk 'platform-tools\adb.exe'
if (Test-Path $adb) {
    Log "Install on a connected phone with:"
    Log "  `"$adb`" install -r `"$apkDst`""
}
"##;

fn run_export_android_bg(
    worker: &Arc<Mutex<ExportWorkerState>>,
    output_dir: &Path,
    bundle_id_raw: &str,
    release_build: bool,
    project_name: &str,
    project_root: &Path,
    live_scene_json: Option<Result<&str, &str>>,
    ctx: &egui::Context,
) -> Result<PathBuf, String> {
    let ws_root = find_workspace_root().ok_or_else(|| {
        "Could not find the FEngine workspace root (folder with Cargo.toml + crates/fengine-player). \
         Launch the editor from the workspace folder, or set FENGINE_WORKSPACE_ROOT to it."
            .to_string()
    })?;
    let (bundle_id, bundle_note) = validate_bundle_id(bundle_id_raw);
    if let Some(note) = bundle_note {
        push_worker_log(worker, Some(ctx), note);
    }
    let file_name = sanitize_file_name(project_name);
    let label = xml_escape(project_name);
    let android_dir = export_subdir(output_dir, "android", &file_name)?;
    let app_dir = android_dir.join("app");
    let main_dir = app_dir.join("src").join("main");
    let assets_dir = main_dir.join("assets");

    // Fresh assets + native libs + build outputs; generated Gradle files
    // are overwritten below. (app/build removal forces Gradle to re-link
    // the new .so/assets instead of reusing stale incremental state.)
    remove_dir_if_exists(&assets_dir)?;
    remove_dir_if_exists(&main_dir.join("jniLibs"))?;
    remove_dir_if_exists(&app_dir.join("build"))?;

    copy_project_content(
        project_root,
        &assets_dir,
        project_name,
        live_scene_json,
        worker,
    )?;

    // File list the player uses on-device to extract the APK assets.
    let asset_files = collect_rel_files(&assets_dir);
    let list_path = assets_dir.join("fengine_assets.txt");
    write_text_file(&list_path, &asset_files.join("\n"))?;
    push_worker_log(
        worker,
        Some(ctx),
        format!(
            "Bundled {} asset files into the APK assets.",
            asset_files.len()
        ),
    );

    let manifest_xml = format!(
        r#"<?xml version="1.0" encoding="utf-8"?>
<manifest xmlns:android="http://schemas.android.com/apk/res/android">
    <uses-feature android:name="android.hardware.vulkan.version" android:required="true" />
    <application android:label="{label}" android:extractNativeLibs="true" android:hasCode="false">
        <activity
            android:name="android.app.NativeActivity"
            android:label="{label}"
            android:theme="@android:style/Theme.NoTitleBar.Fullscreen"
            android:configChanges="orientation|keyboardHidden|screenSize|screenLayout|smallestScreenSize|density|uiMode|navigation"
            android:exported="true">
            <meta-data android:name="android.app.lib_name" android:value="fengine_player" />
            <intent-filter>
                <action android:name="android.intent.action.MAIN" />
                <category android:name="android.intent.category.LAUNCHER" />
            </intent-filter>
        </activity>
    </application>
</manifest>
"#
    );

    let root_gradle = r#"plugins {
    id("com.android.application") version "8.5.0" apply false
}
"#;
    let settings_gradle = format!(
        r#"pluginManagement {{
    repositories {{
        google()
        mavenCentral()
        gradlePluginPortal()
    }}
}}
dependencyResolutionManagement {{
    repositoriesMode.set(RepositoriesMode.FAIL_ON_PROJECT_REPOS)
    repositories {{
        google()
        mavenCentral()
    }}
}}
rootProject.name = "{file_name}"
include(":app")
"#
    );
    // Release APKs are signed with the debug key here on purpose: an
    // unsigned release APK cannot be installed on a phone at all, which
    // is exactly the dead end hand-made exports usually hit. Replace
    // with your own signingConfig for store releases.
    let app_gradle = format!(
        r#"plugins {{
    id("com.android.application")
}}

android {{
    namespace = "{bundle_id}"
    compileSdk = 34

    defaultConfig {{
        applicationId = "{bundle_id}"
        minSdk = 26
        targetSdk = 34
        versionCode = 1
        versionName = "1.0"
        ndk {{
            // arm64 for phones, x86_64 for emulators -- an arm64-only APK
            // shows up as "native lib missing" on x86_64 emulators.
            abiFilters += listOf("arm64-v8a", "x86_64")
        }}
    }}

    buildTypes {{
        release {{
            isMinifyEnabled = false
            signingConfig = signingConfigs.getByName("debug")
            proguardFiles(
                getDefaultProguardFile("proguard-android-optimize.txt"),
                "proguard-rules.pro"
            )
        }}
    }}

    packaging {{
        jniLibs {{
            // Extracted (not loaded straight from the APK zip) so
            // NativeActivity can always dlopen libfengine_player.so.
            useLegacyPackaging = true
        }}
    }}
}}
"#
    );

    let gradle_properties = r#"org.gradle.jvmargs=-Xmx2048m -Dfile.encoding=UTF-8
android.nonTransitiveRClass=true
"#;

    let build_ps1 = BUILD_APK_PS1
        .replace(
            "__WS_ROOT_PS__",
            &ps_single_quote(&ws_root.to_string_lossy()),
        )
        .replace("__APK_NAME_PS__", &ps_single_quote(&file_name));

    write_text_file(&main_dir.join("AndroidManifest.xml"), &manifest_xml)?;
    write_text_file(&android_dir.join("build.gradle.kts"), root_gradle)?;
    write_text_file(&android_dir.join("settings.gradle.kts"), &settings_gradle)?;
    write_text_file(&android_dir.join("gradle.properties"), gradle_properties)?;
    write_text_file(&app_dir.join("build.gradle.kts"), &app_gradle)?;
    write_text_file(&app_dir.join("proguard-rules.pro"), "")?;
    write_text_file(&android_dir.join("build_apk.ps1"), &build_ps1)?;
    write_text_file(
        &android_dir.join("build_apk.bat"),
        "@echo off\r\npowershell -NoProfile -ExecutionPolicy Bypass -File \"%~dp0build_apk.ps1\" %*\r\npause\r\n",
    )?;

    // Point Gradle at the SDK right away when we can find one (the
    // build script rewrites this too). Java-properties escaping:
    // backslashes doubled, drive colon escaped.
    if let Some(sdk) = detect_android_sdk(&ws_root) {
        let escaped = sdk
            .to_string_lossy()
            .replace('\\', "\\\\")
            .replace(':', "\\:");
        let _ = write_text_file(
            &android_dir.join("local.properties"),
            &format!("sdk.dir={escaped}\n"),
        );
        push_worker_log(
            worker,
            Some(ctx),
            format!("Android SDK detected: {}", sdk.display()),
        );
    } else {
        push_worker_log(
            worker,
            Some(ctx),
            "Android SDK not found in env/standard/portable locations yet -- build_apk.ps1 will search again (set ANDROID_HOME if needed).".to_string(),
        );
    }

    push_worker_log(
        worker,
        Some(ctx),
        format!("Generated Android project at {}", android_dir.display()),
    );
    push_worker_log(
        worker,
        Some(ctx),
        "Building APK now (first build compiles the engine for Android and may download NDK/Gradle -- this is the long step)...".to_string(),
    );

    let script = android_dir.join("build_apk.ps1");
    let mut cmd = Command::new(powershell_exe());
    cmd.current_dir(&ws_root);
    cmd.args(["-NoProfile", "-ExecutionPolicy", "Bypass", "-File"]);
    cmd.arg(&script);
    if release_build {
        cmd.arg("-Release");
    }
    run_command_streaming(cmd, worker, ctx).map_err(|e| {
        format!(
            "{e}\nAndroid build failed. The Gradle project is generated at {} -- \
             fix the problem above (or run build_apk.bat there) and export again.",
            android_dir.display()
        )
    })?;

    let apk_path = android_dir.join(format!("{file_name}.apk"));
    if !apk_path.exists() {
        return Err(format!(
            "Build script finished but the APK is missing at {}. See the log above.",
            apk_path.display()
        ));
    }
    let apk_mb = std::fs::metadata(&apk_path).map(|m| m.len()).unwrap_or(0) as f64 / 1_000_000.0;
    push_worker_log(
        worker,
        Some(ctx),
        format!(
            "SUCCESS: APK ready ({apk_mb:.1} MB): {}",
            apk_path.display()
        ),
    );
    push_worker_log(
        worker,
        Some(ctx),
        format!(
            "Install on your phone: adb install -r \"{}\"",
            apk_path.display()
        ),
    );
    Ok(android_dir)
}

// ---------------------------------------------------------------------------
// iOS export (project generation; the actual build runs on macOS)
// ---------------------------------------------------------------------------

fn run_export_ios_bg(
    worker: &Arc<Mutex<ExportWorkerState>>,
    output_dir: &Path,
    bundle_id_raw: &str,
    project_name: &str,
    project_root: &Path,
    live_scene_json: Option<Result<&str, &str>>,
) -> Result<PathBuf, String> {
    let ws_root = find_workspace_root().ok_or_else(|| {
        "Could not find the FEngine workspace root (folder with Cargo.toml + crates/fengine-player).".to_string()
    })?;
    let (bundle_id, bundle_note) = validate_bundle_id(bundle_id_raw);
    if let Some(note) = bundle_note {
        push_worker_log(worker, None, note);
    }
    let file_name = sanitize_file_name(project_name);
    let label = xml_escape(project_name);
    let ios_dir = export_subdir(output_dir, "ios", &file_name)?;
    let res_dir = ios_dir.join("Resources");
    let src_dir = ios_dir.join("Sources");

    remove_dir_if_exists(&res_dir)?;
    copy_project_content(
        project_root,
        &res_dir,
        project_name,
        live_scene_json,
        worker,
    )?;
    std::fs::create_dir_all(&src_dir)
        .map_err(|e| format!("create_dir_all {}: {e}", src_dir.display()))?;

    let main_m = r#"#import <Foundation/Foundation.h>

// Implemented in the fengine-player crate (cfg(target_os = "ios")).
// Called on the main thread from main(); it builds the winit event loop.
extern void fengine_ios_main(void);

int main(int argc, char * argv[]) {
    @autoreleasepool {
        fengine_ios_main();
        return 0;
    }
}
"#;

    // Complete, App-Store-shaped Info.plist. Missing
    // CFBundleShortVersionString/CFBundleVersion makes xcodebuild
    // archive fail, which used to be one of the silent iOS dead ends.
    let info_plist = format!(
        r#"<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>CFBundleDevelopmentRegion</key>
    <string>en</string>
    <key>CFBundleExecutable</key>
    <string>{file_name}</string>
    <key>CFBundleIdentifier</key>
    <string>{bundle_id}</string>
    <key>CFBundleInfoDictionaryVersion</key>
    <string>6.0</string>
    <key>CFBundleName</key>
    <string>{label}</string>
    <key>CFBundlePackageType</key>
    <string>APPL</string>
    <key>CFBundleShortVersionString</key>
    <string>1.0</string>
    <key>CFBundleVersion</key>
    <string>1</string>
    <key>LSRequiresIPhoneOS</key>
    <true/>
    <key>UILaunchScreen</key>
    <dict/>
    <key>UIRequiresFullScreen</key>
    <true/>
    <key>UISupportedInterfaceOrientations</key>
    <array>
        <string>UIInterfaceOrientationPortrait</string>
        <string>UIInterfaceOrientationLandscapeLeft</string>
        <string>UIInterfaceOrientationLandscapeRight</string>
    </array>
    <key>ITSAppUsesNonExemptEncryption</key>
    <false/>
</dict>
</plist>
"#
    );

    let export_options = format!(
        r#"<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>method</key>
    <string>development</string>
    <key>teamID</key>
    <string></string>
    <key>stripSwiftSymbols</key>
    <true/>
    <key>signingStyle</key>
    <string>automatic</string>
</dict>
</plist>
"#
    );

    let project_yml = format!(
        r#"name: "{file_name}"
options:
  bundleIdPrefix: {bundle_id}
  deploymentTarget:
    iOS: "15.0"
targets:
  "{file_name}":
    type: application
    platform: iOS
    deploymentTarget: "15.0"
    sources:
      - path: Sources
    resources:
      - path: Resources
    info:
      path: Info.plist
    settings:
      base:
        LIBRARY_SEARCH_PATHS: ["$(inherited)", "$(SRCROOT)/Sources/lib"]
        OTHER_LDFLAGS: ["$(inherited)", "-lfengine_player"]
        TARGETED_DEVICE_FAMILY: "1,2"
        CODE_SIGN_STYLE: Automatic
"#
    );

    let build_sh = r#"#!/usr/bin/env bash
# FEngine iOS builder -- run on macOS with Xcode installed:
#   ./build_ios.sh
# Optional: DEVELOPMENT_TEAM=XXXXXXXXXX ./build_ios.sh
set -euo pipefail
cd "$(dirname "$0")"

WS_ROOT='__WS_ROOT_SH__'
PROJECT_NAME='__NAME_SH__'

if [ ! -f "$WS_ROOT/Cargo.toml" ]; then
  echo "FEngine workspace not found at $WS_ROOT -- edit WS_ROOT in this script." >&2
  exit 1
fi

rustup target add aarch64-apple-ios || true
cargo build --manifest-path "$WS_ROOT/Cargo.toml" -p fengine-player --lib --target aarch64-apple-ios --release --offline

# The static library must be copied next to the sources BEFORE xcodegen:
# the Xcode project links it via LIBRARY_SEARCH_PATHS=$(SRCROOT)/Sources/lib.
mkdir -p Sources/lib
cp "$WS_ROOT/target/aarch64-apple-ios/release/libfengine_player.a" Sources/lib/

if ! command -v xcodegen >/dev/null 2>&1; then
  echo "XcodeGen not found. Install it with: brew install xcodegen" >&2
  exit 1
fi
xcodegen generate

SIGN_ARGS=()
if [ -n "${DEVELOPMENT_TEAM:-}" ]; then
  SIGN_ARGS+=(DEVELOPMENT_TEAM="$DEVELOPMENT_TEAM")
fi
xcodebuild -project "$PROJECT_NAME.xcodeproj" -scheme "$PROJECT_NAME" \
  -destination 'generic/platform=iOS' -configuration Release \
  CODE_SIGN_STYLE=Automatic ${SIGN_ARGS[@]+"${SIGN_ARGS[@]}"} \
  archive -archivePath "build/$PROJECT_NAME.xcarchive"

echo "SUCCESS: archived to build/$PROJECT_NAME.xcarchive"
echo "Open it with Xcode (Window > Organizer) to export/run the .ipa on a device,"
echo "or export an .ipa with: xcodebuild -exportArchive -archivePath build/$PROJECT_NAME.xcarchive -exportPath build/ipa -exportOptionsPlist ExportOptions.plist"
"#;
    let build_sh = build_sh
        .replace(
            "__WS_ROOT_SH__",
            &sh_single_quote(&ws_root.to_string_lossy()),
        )
        .replace("__NAME_SH__", &sh_single_quote(&file_name));

    write_text_file(&src_dir.join("main.m"), main_m)?;
    write_text_file(&ios_dir.join("Info.plist"), &info_plist)?;
    write_text_file(&ios_dir.join("ExportOptions.plist"), &export_options)?;
    write_text_file(&ios_dir.join("project.yml"), &project_yml)?;
    // Normalize to LF: if this source file itself was checked out with
    // CRLF endings, the raw template above contains \r\n too, and a
    // CRLF bash script fails on macOS with cryptic syntax errors.
    write_text_file(
        &ios_dir.join("build_ios.sh"),
        &build_sh.replace("\r\n", "\n"),
    )?;

    push_worker_log(
        worker,
        None,
        format!(
            "SUCCESS: Generated iOS Xcode project at {}",
            ios_dir.display()
        ),
    );
    push_worker_log(
        worker,
        None,
        "Copy this folder to a Mac (Xcode + `brew install xcodegen` + `rustup target add aarch64-apple-ios`) and run ./build_ios.sh there. iOS apps cannot be built on Windows.".to_string(),
    );
    Ok(ios_dir)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_find_workspace_root_and_sandbox_export_bundle() {
        let root = find_workspace_root().expect("Should locate workspace root");
        assert!(root
            .join("crates")
            .join("fengine-player")
            .join("Cargo.toml")
            .exists());

        let tmp = std::env::temp_dir().join("fengine_export_unit_test");
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();
        let worker = Arc::new(Mutex::new(ExportWorkerState::default()));
        // No project.fproj in src + a live editor scene => synthesized bundle.
        let scene_json =
            crate::scene_io::serialize_scene(&fengine_scene::SceneWorld::new()).unwrap();
        let manifest = copy_project_content(
            &tmp,
            &tmp.join("out"),
            "TestSandbox",
            Some(Ok(&scene_json)),
            &worker,
        )
        .unwrap();
        assert!(tmp.join("out").join(PROJECT_FILE_NAME).exists());
        assert!(tmp.join("out").join(&manifest.default_scene).exists());
        let _ = std::fs::remove_dir_all(&tmp);

        // Nothing to export must be a loud error, not an empty game.
        let worker2 = Arc::new(Mutex::new(ExportWorkerState::default()));
        let err = copy_project_content(&tmp, &tmp.join("out2"), "Empty", None, &worker2);
        assert!(err.is_err(), "export without project/scene must fail");
    }

    #[test]
    fn test_sanitize_file_name() {
        assert_eq!(sanitize_file_name("My Game"), "My_Game");
        assert_eq!(sanitize_file_name("a/b\\c:d*e?f"), "a_b_c_d_e_f");
        assert_eq!(sanitize_file_name("   "), "FEngineGame");
        assert_eq!(sanitize_file_name("Игра 2"), "Игра_2");
        assert_eq!(sanitize_file_name("CON"), "FEngine_CON");
    }

    #[test]
    fn test_validate_bundle_id() {
        let (id, note) = validate_bundle_id("com.fengine.game");
        assert_eq!(id, "com.fengine.game");
        assert!(note.is_none());

        let (id, note) = validate_bundle_id("");
        assert_eq!(id, "com.fengine.game");
        assert!(note.is_some());

        let (id, _) = validate_bundle_id("9bad id!");
        assert_eq!(id, "app9bad_id.game");
        // at least two segments, letters/digits/underscore/dot only
        assert!(id.split('.').count() >= 2);
        assert!(id
            .chars()
            .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '_' || c == '.'));
        assert!(id
            .split('.')
            .all(|s| s.chars().next().is_some_and(|c| c.is_ascii_alphabetic())));

        let (id, _) = validate_bundle_id("MyApp");
        assert_eq!(id.split('.').count(), 2);
    }

    #[test]
    fn test_safe_join_rejects_traversal() {
        let base =
            std::env::temp_dir().join(format!("fengine-export-safe-join-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        std::fs::create_dir_all(&base).unwrap();
        assert!(safe_join(&base, "scenes/main.json").is_some());
        assert!(safe_join(&base, "../escape").is_none());
        assert!(safe_join(&base, "/abs").is_none());
        assert!(safe_join(&base, "").is_none());
        let _ = std::fs::remove_dir_all(base);
    }

    #[test]
    fn export_rejects_unsafe_manifest_fields_before_copying() {
        let tmp =
            std::env::temp_dir().join(format!("fengine-export-path-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();
        let json = serde_json::json!({
            "name": "Unsafe",
            "engine_version": "0.1.0",
            "default_scene": "scenes/main.fscene.json",
            "entry_script": "../outside.luau",
            "assets_dir": "assets"
        });
        std::fs::write(tmp.join(PROJECT_FILE_NAME), json.to_string()).unwrap();
        let worker = Arc::new(Mutex::new(ExportWorkerState::default()));
        let result =
            copy_project_content(&tmp, &tmp.join("out"), "Unsafe", Some(Ok("{}")), &worker);
        assert!(result.is_err());
        assert!(!tmp.join("outside.luau").exists());
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn export_rejects_live_scene_serialization_failure() {
        let tmp = std::env::temp_dir().join(format!(
            "fengine-export-serialization-test-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();
        let worker = Arc::new(Mutex::new(ExportWorkerState::default()));
        let result = copy_project_content(
            &tmp,
            &tmp.join("out"),
            "Test",
            Some(Err("bad snapshot")),
            &worker,
        );
        assert!(result.unwrap_err().contains("bad snapshot"));
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn copy_rejects_symlinked_project_content() {
        let tmp = std::env::temp_dir().join(format!(
            "fengine-export-symlink-test-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&tmp);
        let src = tmp.join("src");
        let outside = tmp.join("outside");
        std::fs::create_dir_all(src.join("scenes")).unwrap();
        std::fs::create_dir_all(&outside).unwrap();
        std::fs::write(outside.join("secret.json"), "secret").unwrap();
        let manifest = FEngineProject::new("Test");
        manifest.save(&src.join(PROJECT_FILE_NAME)).unwrap();
        std::fs::remove_dir(src.join("scenes")).unwrap();

        #[cfg(unix)]
        let linked = std::os::unix::fs::symlink(&outside, src.join("scenes")).is_ok();
        #[cfg(windows)]
        let linked = std::os::windows::fs::symlink_dir(&outside, src.join("scenes")).is_ok();
        #[cfg(not(any(unix, windows)))]
        let linked = false;

        if linked {
            let worker = Arc::new(Mutex::new(ExportWorkerState::default()));
            let scene_json =
                crate::scene_io::serialize_scene(&fengine_scene::SceneWorld::new()).unwrap();
            let result = copy_project_content(
                &src,
                &tmp.join("out"),
                "Test",
                Some(Ok(&scene_json)),
                &worker,
            );
            assert!(result.is_err());
            assert!(!tmp.join("out").join("scenes/secret.json").exists());
        }
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn export_rewrites_absolute_gltf_paths_to_project_relative_forward_slashes() {
        let tmp =
            std::env::temp_dir().join(format!("fengine-export-gltf-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        let root = tmp.join("project");
        let model = root.join("assets").join("models").join("ship.gltf");
        std::fs::create_dir_all(model.parent().unwrap()).unwrap();
        std::fs::create_dir_all(&tmp).unwrap();
        std::fs::create_dir_all(&root).unwrap();
        std::fs::write(&model, "{}\n").unwrap();

        let mut world = fengine_scene::SceneWorld::new();
        let id = world.spawn_node("ship", None);
        world.nodes[id].mesh_renderer = Some(fengine_scene::MeshRendererComponent {
            mesh: MeshKind::Gltf {
                path: model.to_string_lossy().into_owned(),
                mesh_index: 0,
            },
            material: fengine_scene::MaterialData::default(),
            morph_weights: Vec::new(),
        });
        let source_json = crate::scene_io::serialize_scene(&world).unwrap();
        let (export_json, models) = normalize_export_scene(&source_json, &root, "assets").unwrap();
        assert_eq!(models, vec!["assets/models/ship.gltf"]);
        assert!(!export_json.contains("\\\\"));
        assert!(export_json.contains("assets/models/ship.gltf"));

        let exported_snapshot = crate::scene_io::parse_scene_json(&export_json).unwrap();
        let exported_model = exported_snapshot
            .nodes
            .iter()
            .find_map(|(_, node)| node.mesh_renderer.as_ref())
            .and_then(|mesh| match &mesh.mesh {
                MeshKind::Gltf { path, .. } => Some(path.as_str()),
                _ => None,
            })
            .unwrap();
        assert_eq!(exported_model, "assets/models/ship.gltf");

        let worker = Arc::new(Mutex::new(ExportWorkerState::default()));
        let manifest = copy_project_content(
            &root,
            &tmp.join("export"),
            "Ship",
            Some(Ok(&source_json)),
            &worker,
        )
        .unwrap();
        let exported_root = tmp.join("export");
        let manifest_scene = safe_join(&exported_root, &manifest.default_scene).unwrap();
        let copied_model = safe_join(&exported_root, exported_model).unwrap();
        assert!(copied_model.is_file());
        let copied_snapshot =
            crate::scene_io::parse_scene_json(&std::fs::read_to_string(manifest_scene).unwrap())
                .unwrap();
        let copied_model_path = copied_snapshot
            .nodes
            .iter()
            .find_map(|(_, node)| node.mesh_renderer.as_ref())
            .and_then(|mesh| match &mesh.mesh {
                MeshKind::Gltf { path, .. } => Some(path.as_str()),
                _ => None,
            })
            .unwrap();
        assert_eq!(copied_model_path, "assets/models/ship.gltf");

        let outside = tmp.join("outside.gltf");
        std::fs::write(&outside, "{}\n").unwrap();
        assert!(project_relative_model_path(&root, &outside.to_string_lossy()).is_err());
        let _ = std::fs::remove_dir_all(&tmp);
    }

    /// Exercises the whole "no C compiler on this machine" path: clears
    /// CC/CXX/AR and any compiler-bearing PATH entries, then asserts
    /// provisioning yields existing compiler paths (downloading the
    /// portable MinGW-w64 toolchain on first run).
    /// Run manually: cargo test -p fengine-editor --offline -- --ignored test_ensure_host_c_compiler_provisions
    #[test]
    #[ignore = "downloads portable MinGW-w64 (~112 MB) on first run when no host C compiler exists"]
    fn test_ensure_host_c_compiler_provisions() {
        #[cfg(windows)]
        {
            for v in [
                "CC",
                "CXX",
                "AR",
                "RANLIB",
                "CC_x86_64_pc_windows_gnu",
                "CXX_x86_64_pc_windows_gnu",
                "AR_x86_64_pc_windows_gnu",
                "RANLIB_x86_64_pc_windows_gnu",
            ] {
                std::env::remove_var(v);
            }
            // Also hide any compiler a test-runner PATH might provide
            // (rustup's self-contained dir, a MinGW install, ...), so
            // provisioning really has to fall back to the download.
            if let Some(path) = std::env::var_os("PATH") {
                let kept: Vec<_> = std::env::split_paths(&path)
                    .filter(|p| {
                        let s = p.to_string_lossy().to_ascii_lowercase();
                        !s.contains("self-contained") && !s.contains("mingw")
                    })
                    .collect();
                if let Ok(joined) = std::env::join_paths(kept) {
                    std::env::set_var("PATH", joined);
                }
            }
            let ws = find_workspace_root().expect("workspace root");
            let worker = Arc::new(Mutex::new(ExportWorkerState::default()));
            let envs = ensure_host_c_compiler(&worker, &egui::Context::default(), &ws)
                .expect("host C compiler provisioning");
            for (k, v) in &envs {
                if k == "CC_x86_64_pc_windows_gnu" {
                    assert!(
                        Path::new(v).exists(),
                        "provisioned CC missing: {}",
                        Path::new(v).display()
                    );
                }
            }
            eprintln!("provisioned compiler envs: {envs:?}");
        }
    }
}
