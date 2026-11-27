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

pub fn run_player(project_root: PathBuf) {
    init_engine_logger();
    let fproj = project_root.join(PROJECT_FILE_NAME);
    let manifest = FEngineProject::load(&fproj).unwrap_or_else(|_| FEngineProject::new("FEngine Game"));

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

    fengine_core::run(
        config,
        PlayerApp {
            project_root,
            manifest,
            meshes: PlayerMeshCache::new(),
        },
    );
}

#[cfg(target_os = "ios")]
#[no_mangle]
pub extern "C" fn fengine_ios_main() {
    let root = std::env::current_exe()
        .ok()
        .and_then(|p| p.parent().map(PathBuf::from))
        .unwrap_or_else(|| PathBuf::from("."));
    run_player(root);
}
