use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};

use fengine_core::{init_engine_logger, EngineConfig, EngineContext, GameCallbacks};
use fengine_math::{Mat4, Quat, Vec3};
use fengine_rhi::{SceneDrawItem, SceneFrameDrawData, SceneMeshUpload, SceneVertex};
use fengine_scene::mesh::{create_cube, create_plane, create_uv_sphere, load_gltf_meshes, MeshData};
use fengine_scene::{LightKind, MeshKind, NodeId};
use fengine_vfs::project::{FEngineProject, PROJECT_FILE_NAME};

struct PlayerMeshCache {
    cpu_meshes: HashMap<u64, MeshData>,
    uploaded: HashSet<u64>,
}

impl PlayerMeshCache {
    fn new() -> Self {
        let mut cpu_meshes = HashMap::new();
        cpu_meshes.insert(1, create_cube());
        cpu_meshes.insert(2, create_uv_sphere(16, 24));
        cpu_meshes.insert(3, create_plane(10.0));
        Self {
            cpu_meshes,
            uploaded: HashSet::new(),
        }
    }

    fn key_for(&mut self, project_root: &Path, kind: &MeshKind) -> u64 {
        match kind {
            MeshKind::Cube => 1,
            MeshKind::Sphere => 2,
            MeshKind::Plane => 3,
            MeshKind::Gltf { path, mesh_index } => {
                use std::hash::{Hash, Hasher};
                let mut h = std::collections::hash_map::DefaultHasher::new();
                path.hash(&mut h);
                mesh_index.hash(&mut h);
                let key = (h.finish() & 0x7FFF_FFFF_FFFF_FFFF).max(100);
                if !self.cpu_meshes.contains_key(&key) {
                    let full_path = if Path::new(path).is_absolute() {
                        PathBuf::from(path)
                    } else {
                        project_root.join(path)
                    };
                    if let Ok(meshes) = load_gltf_meshes(&full_path) {
                        if let Some(m) = meshes.into_iter().nth(*mesh_index) {
                            self.cpu_meshes.insert(key, m);
                        } else {
                            return 1;
                        }
                    } else {
                        return 1;
                    }
                }
                key
            }
        }
    }

    fn drain_pending(&mut self) -> Vec<SceneMeshUpload> {
        let mut out = Vec::new();
        for (&key, data) in &self.cpu_meshes {
            if self.uploaded.insert(key) {
                out.push(SceneMeshUpload {
                    key,
                    vertices: data
                        .vertices
                        .iter()
                        .map(|v| SceneVertex {
                            pos: v.pos,
                            normal: v.normal,
                            uv: v.uv,
                            color: v.color,
                        })
                        .collect(),
                    indices: data.indices.clone(),
                    base_color_texture: data.base_color_texture.clone(),
                });
            }
        }
        out
    }
}

pub struct PlayerApp {
    project_root: PathBuf,
    manifest: FEngineProject,
    meshes: PlayerMeshCache,
}

impl GameCallbacks for PlayerApp {
    fn on_init(&mut self, engine: &mut EngineContext<'_>) {
        let scene_path = self.project_root.join(&self.manifest.default_scene);
        if scene_path.exists() {
            if let Err(err) = engine.scene.load_json(&scene_path) {
                log::error!("Failed to load scene {}: {err}", scene_path.display());
            }
        }
        let script_path = self.project_root.join(&self.manifest.entry_script);
        if script_path.exists() {
            if let Err(err) = engine.script.load_file(&script_path) {
                log::error!("Failed to load script {}: {err}", script_path.display());
            }
        }
        *engine.physics_paused = false;
        *engine.scripts_paused = false;
        log::info!("FEngine Player started: {}", self.manifest.name);
    }

    fn on_ui(&mut self, ui: &mut egui::Ui, engine: &mut EngineContext<'_>) {
        let ctx = ui.ctx().clone();
        egui::CentralPanel::default()
            .frame(egui::Frame::NONE)
            .show_inside(ui, |ui| {
                let avail = ui.available_size();
                let ppp = ctx.pixels_per_point();
                let vp_w = (avail.x * ppp).max(64.0) as u32;
                let vp_h = (avail.y * ppp).max(64.0) as u32;
                let (rect, _) = ui.allocate_exact_size(avail, egui::Sense::hover());
                ui.painter().image(
                    engine.viewport_texture_id,
                    rect,
                    egui::Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(1.0, 1.0)),
                    egui::Color32::WHITE,
                );

                let cam_pos = Vec3::new(4.0, 3.2, 6.0);
                let view = Mat4::look_at_rh(cam_pos, Vec3::ZERO, Vec3::Y);
                let aspect = rect.width().max(1.0) / rect.height().max(1.0);
                let proj = Mat4::perspective_rh(55.0f32.to_radians(), aspect, 0.1, 200.0);

                let mut light_dir = Vec3::new(0.4, 0.85, 0.4).normalize();
                let mut light_color = [1.0, 0.98, 0.95];
                let mut point_light_pos = [0.0f32; 3];
                let mut point_light_range = 0.0f32;
                let mut point_light_color = [0.0f32; 3];
                let mut items = Vec::new();

                let ids: Vec<NodeId> = engine.scene.nodes.keys().collect();
                for id in ids {
                    let Some(node) = engine.scene.nodes.get(id) else {
                        continue;
                    };
                    if !node.enabled {
                        continue;
                    }
                    if let Some(light) = &node.light {
                        match light.kind {
                            LightKind::Directional => {
                                let shine = (node.transform.rotation * Vec3::NEG_Z).normalize_or_zero();
                                if shine.length_squared() > 0.01 {
                                    light_dir = -shine;
                                }
                                light_color = [
                                    light.color[0] * light.intensity,
                                    light.color[1] * light.intensity,
                                    light.color[2] * light.intensity,
                                ];
                            }
                            LightKind::Point { range } => {
                                if point_light_range <= 0.0 {
                                    let pos = engine
                                        .scene
                                        .world_matrix(id)
                                        .transform_point3(Vec3::ZERO);
                                    point_light_pos = pos.to_array();
                                    point_light_range = range.max(0.1);
                                    point_light_color = [
                                        light.color[0] * light.intensity,
                                        light.color[1] * light.intensity,
                                        light.color[2] * light.intensity,
                                    ];
                                }
                            }
                        }
                    }
                    if let Some(mr) = &node.mesh_renderer {
                        let mesh_key = self.meshes.key_for(&self.project_root, &mr.mesh);
                        let (bmin, bmax) = self
                            .meshes
                            .cpu_meshes
                            .get(&mesh_key)
                            .map(|m| (m.bounds_min.to_array(), m.bounds_max.to_array()))
                            .unwrap_or(([-0.5; 3], [0.5; 3]));
                        items.push(SceneDrawItem {
                            mesh_key,
                            model: engine.scene.world_matrix(id).to_cols_array_2d(),
                            base_color: mr.material.base_color,
                            metallic: mr.material.metallic,
                            roughness: mr.material.roughness,
                            selected: false,
                            bounds_min: bmin,
                            bounds_max: bmax,
                        });
                    }
                }

                // Render active Kinesis ragdolls in exported player builds
                for ch in engine.scene.ragdolls.values() {
                    for bt in ch.rig.bone_transforms(&engine.scene.rigid_body_set) {
                        let bone_mat = Mat4::from_scale_rotation_translation(
                            bt.half_extents * 2.0,
                            bt.rotation,
                            bt.position,
                        );
                        items.push(SceneDrawItem {
                            mesh_key: 1,
                            model: bone_mat.to_cols_array_2d(),
                            base_color: bt.color,
                            metallic: 0.08,
                            roughness: 0.65,
                            selected: false,
                            bounds_min: [-0.5; 3],
                            bounds_max: [0.5; 3],
                        });
                    }
                }

                *engine.scene_draw = Some(SceneFrameDrawData {
                    viewport_size: [vp_w, vp_h],
                    view_proj: (proj * view).to_cols_array_2d(),
                    camera_pos: cam_pos.to_array(),
                    light_dir: light_dir.to_array(),
                    light_color,
                    point_light_pos,
                    point_light_range,
                    point_light_color,
                    show_grid: false,
                    clear_color: [0.06, 0.08, 0.11, 1.0],
                    meshes_to_upload: self.meshes.drain_pending(),
                    items,
                    debug_lines: Vec::new(),
                });
            });
    }
}

/// Returns `base` (or `base/Resources`) whichever actually contains a
/// `project.fproj`. Exported games keep the manifest next to the
/// executable on Windows, while iOS bundles may nest the exported files
/// under a `Resources/` folder inside the `.app`.
pub fn resolve_project_root_from(base: &Path) -> PathBuf {
    for cand in [
        base.to_path_buf(),
        base.join("Resources"),
        base.join("resources"),
    ] {
        if cand.join(PROJECT_FILE_NAME).exists() {
            return cand;
        }
    }
    base.to_path_buf()
}

/// Locates the exported project directory: next to the executable first
/// (works when launched from Explorer/a shortcut with an unrelated
/// working directory), then the current directory.
pub fn resolve_project_root() -> PathBuf {
    let exe_dir = std::env::current_exe()
        .ok()
        .and_then(|p| p.parent().map(PathBuf::from))
        .unwrap_or_else(|| PathBuf::from("."));
    let mut candidates = vec![exe_dir.clone()];
    if let Ok(cwd) = std::env::current_dir() {
        candidates.push(cwd);
    }
    for cand in &candidates {
        let resolved = resolve_project_root_from(cand);
        if resolved.join(PROJECT_FILE_NAME).exists() {
            return resolved;
        }
    }
    exe_dir
}

fn build_player(project_root: PathBuf) -> (EngineConfig, PlayerApp) {
    init_engine_logger();
    let project_root = resolve_project_root_from(&project_root);
    let fproj = project_root.join(PROJECT_FILE_NAME);
    let manifest = match FEngineProject::load(&fproj) {
        Ok(m) => m,
        Err(err) => {
            // Do not fail silently with an empty black window: say exactly
            // where the game expected its files. This almost always means
            // the .exe/.apk was copied somewhere without its data folder.
            let msg = format!(
                "FEngine Player: no readable {} at {} ({err}). \
                 The exported game files are missing next to the executable -- \
                 keep the whole exported folder together (or re-export from the editor).",
                PROJECT_FILE_NAME,
                fproj.display()
            );
            eprintln!("{msg}");
            log::error!("{msg}");
            FEngineProject::new("FEngine Game")
        }
    };

    let _ = Quat::IDENTITY;
    let config = EngineConfig {
        title: manifest.name.clone(),
        width: 1280,
        height: 720,
        clear_color: [0.06, 0.08, 0.11, 1.0],
        script_path: None,
        run_scripts_on_start: false,
        icon_png: Some(include_bytes!("../../../assets/icon.png")),
    };
    let app = PlayerApp {
        project_root,
        manifest,
        meshes: PlayerMeshCache::new(),
    };
    (config, app)
}

/// Desktop entry (Windows/Linux/macOS/iOS host run). Android must go
/// through [`run_player_android`] because winit needs the `AndroidApp`.
#[cfg(not(target_os = "android"))]
pub fn run_player(project_root: PathBuf) {
    let (config, app) = build_player(project_root);
    fengine_core::run(config, app);
}

/// Android entry: called from `android_main` with the `AndroidApp`
/// provided by the android-activity glue.
#[cfg(target_os = "android")]
pub fn run_player_android(
    project_root: PathBuf,
    android_app: winit::platform::android::activity::AndroidApp,
) {
    let (config, app) = build_player(project_root);
    fengine_core::run_with_android_app(config, app, android_app);
}

/// Rejects absolute paths and `..` traversal in asset names coming from
/// the APK (they are written to the app's private files dir).
#[cfg(target_os = "android")]
fn is_safe_asset_rel(rel: &str) -> bool {
    !rel.is_empty()
        && !rel.starts_with('/')
        && !rel.contains('\\')
        && rel.split('/').all(|c| !c.is_empty() && c != "." && c != "..")
}

/// Extracts the project files bundled in the APK `assets/` dir into the
/// app's private internal-data dir and returns that directory.
///
/// APK assets are NOT real filesystem files, so the plain
/// `Path::join(...)+fs::read` loading used on desktop finds nothing on
/// Android and the exported game starts empty. The exporter writes a
/// `fengine_assets.txt` file list into the APK; when it is missing we
/// fall back to walking the asset dirs recursively. Extraction is
/// skipped per-file when the on-device copy already has the same size
/// (i.e. it came from the currently installed APK).
#[cfg(target_os = "android")]
fn extract_android_project(
    app: &winit::platform::android::activity::AndroidApp,
) -> PathBuf {
    use std::ffi::CString;
    use std::io::Read;

    let base = app
        .internal_data_path()
        .or_else(|| app.external_data_path())
        .unwrap_or_else(std::env::temp_dir);
    let dest_root = base.join("fengine_project");
    let mgr = app.asset_manager();

    let read_asset = |rel: &str| -> Option<Vec<u8>> {
        let cpath = CString::new(rel).ok()?;
        let mut asset = mgr.open(&cpath)?;
        let mut buf = Vec::with_capacity(asset.length());
        asset.read_to_end(&mut buf).ok().map(|_| buf)
    };

    // 1) Preferred: explicit file list written by the exporter.
    let mut files: Vec<String> = Vec::new();
    if let Some(list) = read_asset("fengine_assets.txt") {
        if let Ok(text) = std::str::from_utf8(&list) {
            for line in text.lines() {
                let rel = line.trim();
                if is_safe_asset_rel(rel) {
                    files.push(rel.to_string());
                }
            }
        }
    }

    // 2) Fallback: recursively walk asset directories (iteratively, so
    //    no helper needs to name the AssetManager type).
    if files.is_empty() {
        let mut stack: Vec<String> = vec![String::new()];
        while let Some(dir) = stack.pop() {
            let cdir = match CString::new(dir.as_str()) {
                Ok(c) => c,
                Err(_) => continue,
            };
            let Some(adir) = mgr.open_dir(&cdir) else {
                continue;
            };
            let names: Vec<String> = adir
                .map(|c| c.to_string_lossy().into_owned())
                .collect();
            for name in names {
                if name.is_empty() || name == "." || name == ".." {
                    continue;
                }
                let rel = if dir.is_empty() {
                    name
                } else {
                    format!("{dir}/{name}")
                };
                let opens_as_file = CString::new(rel.as_str())
                    .map(|c| mgr.open(&c).is_some())
                    .unwrap_or(false);
                if opens_as_file {
                    files.push(rel);
                } else {
                    stack.push(rel);
                }
            }
        }
    }

    // 3) Last resort: the well-known project layout.
    if files.is_empty() {
        files = vec![
            PROJECT_FILE_NAME.to_string(),
            "scenes/main.fscene.json".to_string(),
            "scripts/main.luau".to_string(),
        ];
    }

    let mut extracted = 0usize;
    for rel in &files {
        if !is_safe_asset_rel(rel) {
            continue;
        }
        let dest = dest_root.join(rel);
        let Some(cpath) = CString::new(rel.as_str()).ok() else {
            continue;
        };
        let Some(mut asset) = mgr.open(&cpath) else {
            continue;
        };
        let expected_len = asset.length();
        if expected_len > 0 {
            if let Ok(meta) = std::fs::metadata(&dest) {
                if meta.len() as usize == expected_len {
                    continue; // already extracted from this APK build
                }
            }
        }
        let mut buf = Vec::with_capacity(expected_len);
        if asset.read_to_end(&mut buf).is_err() {
            eprintln!("FEngine Player: failed to read APK asset {rel}");
            continue;
        }
        if let Some(parent) = dest.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        match std::fs::write(&dest, &buf) {
            Ok(()) => extracted += 1,
            Err(err) => eprintln!("FEngine Player: cannot write {}: {err}", dest.display()),
        }
    }
    eprintln!(
        "FEngine Player: extracted {extracted}/{} APK assets into {}",
        files.len(),
        dest_root.display()
    );
    dest_root
}

/// Required entry point for `android-activity` (NativeActivity glue).
/// The symbol must be exported unmangled with Rust ABI; the glue spawns
/// this on a dedicated thread and expects it to run the event loop.
#[cfg(target_os = "android")]
#[unsafe(no_mangle)]
fn android_main(app: winit::platform::android::activity::AndroidApp) {
    let root = extract_android_project(&app);
    run_player_android(root, app);
}

#[cfg(target_os = "ios")]
#[no_mangle]
pub extern "C" fn fengine_ios_main() {
    run_player(resolve_project_root());
}
