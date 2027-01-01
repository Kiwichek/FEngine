use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};

use fengine_core::{init_engine_logger, EngineConfig, EngineContext, GameCallbacks};
use fengine_math::{Mat4, Vec3};
use fengine_rhi::{
    SceneDrawItem, SceneFrameDrawData, SceneMeshUpload, SceneMorphDelta, SceneVertex,
    MAX_SCENE_MORPH_WEIGHTS, MAX_SCENE_SKIN_MATRICES,
};
use fengine_scene::mesh::{
    create_cube, create_plane, create_uv_sphere, load_gltf_meshes, MeshData,
};
use fengine_scene::{LightKind, MeshKind, NodeId};
use fengine_vfs::project::{FEngineProject, PROJECT_FILE_NAME};

const MAX_PROJECT_MANIFEST_BYTES: u64 = 1024 * 1024;
const MAX_PROJECT_SCENE_BYTES: u64 = 64 * 1024 * 1024;
const MAX_PROJECT_ASSET_BYTES: u64 = 64 * 1024 * 1024;
const MAX_GLTF_MODEL_BYTES: u64 = 64 * 1024 * 1024;
const MAX_PROJECT_GLTF_BYTES: u64 = 128 * 1024 * 1024;
const MAX_ANDROID_PROJECT_FILES: usize = 16_384;
const MAX_ANDROID_PROJECT_TOTAL_BYTES: u64 = 512 * 1024 * 1024;
const MAX_GLTF_EXTERNAL_RESOURCES: usize = 4096;
const MAX_PLAYER_MESH_CACHE_BYTES: usize = 256 * 1024 * 1024;
const MAX_PROJECT_IMAGE_DIMENSION: u32 = 8192;
const MAX_PROJECT_IMAGE_DECODE_BYTES: u64 = 64 * 1024 * 1024;
const MAX_GLTF_ACCESSOR_ELEMENTS: usize = 4 * 1024 * 1024;

/// Resolves a project-controlled path while keeping it inside the project
/// root. Existing paths are canonicalized so symlinks cannot escape it.
fn resolve_project_file(root: &Path, rel: &str) -> Option<PathBuf> {
    if rel.is_empty() || rel.contains('\0') {
        return None;
    }
    let relative = Path::new(rel);
    let root = root.canonicalize().ok()?;
    if relative.is_absolute()
        || rel.contains('\\')
        || rel.contains(':')
        || rel
            .split(['/', '\\'])
            .next()
            .is_some_and(|first| first.as_bytes().get(1) == Some(&b':'))
        || relative
            .components()
            .any(|component| !matches!(component, std::path::Component::Normal(_)))
    {
        return None;
    }
    let candidate = root.join(relative);
    if candidate.exists() {
        let canonical = candidate.canonicalize().ok()?;
        canonical.starts_with(root).then_some(canonical)
    } else {
        // Missing entry scripts are allowed and logged by the caller. Validate
        // the nearest existing ancestor to prevent writing/reading through an
        // in-project symlink that points outside the exported project.
        let mut ancestor = candidate.as_path();
        while std::fs::symlink_metadata(ancestor).is_err() {
            ancestor = ancestor.parent()?;
        }
        let canonical_ancestor = ancestor.canonicalize().ok()?;
        if !canonical_ancestor.starts_with(&root) {
            return None;
        }
        Some(candidate)
    }
}

fn gltf_uri_project_size(root: &Path, model_path: &Path, uri: &str) -> Option<u64> {
    if uri.starts_with("data:") {
        let (_, payload) = uri.split_once(',')?;
        if payload.len() as u64 > MAX_PROJECT_ASSET_BYTES {
            return None;
        }
        let size = u64::try_from(payload.len()).ok()?;
        return (size <= MAX_PROJECT_ASSET_BYTES).then_some(size);
    }
    if uri.contains(':') {
        return None;
    }
    let Ok(decoded) = urlencoding::decode(uri) else {
        return None;
    };
    let relative = Path::new(decoded.as_ref());
    if relative.is_absolute()
        || decoded.contains('\\')
        || decoded.contains('\0')
        || decoded.contains(':')
    {
        return None;
    }
    if relative.components().any(|component| {
        matches!(
            component,
            std::path::Component::Prefix(_) | std::path::Component::RootDir
        )
    }) {
        return None;
    }

    let Ok(root) = root.canonicalize() else {
        return None;
    };
    let Some(parent) = model_path.parent() else {
        return None;
    };
    let candidate = parent.join(relative);
    let mut ancestor = candidate.as_path();
    while std::fs::symlink_metadata(ancestor).is_err() {
        let Some(next) = ancestor.parent() else {
            return None;
        };
        ancestor = next;
    }
    let Ok(canonical) = ancestor.canonicalize() else {
        return None;
    };
    if !canonical.starts_with(&root) {
        return None;
    }
    let metadata = candidate.metadata().ok()?;
    if !metadata.is_file() || metadata.len() > MAX_PROJECT_ASSET_BYTES {
        return None;
    }
    Some(metadata.len())
}

fn gltf_image_decoded_size(uri: &str, model_path: &Path, project_root: &Path) -> Option<u64> {
    let encoded = if let Some((metadata, payload)) =
        uri.strip_prefix("data:").and_then(|s| s.split_once(','))
    {
        if payload.len() as u64 > MAX_PROJECT_ASSET_BYTES.saturating_mul(2) {
            return None;
        }
        if metadata.ends_with(";base64") {
            let Ok(bytes) = base64::decode(payload) else {
                return None;
            };
            bytes
        } else {
            let Ok(bytes) = percent_decode_data(payload.as_bytes()) else {
                return None;
            };
            bytes
        }
    } else {
        let Ok(decoded) = urlencoding::decode(uri) else {
            return None;
        };
        let Some(parent) = model_path.parent() else {
            return None;
        };
        let root = project_root.canonicalize().ok()?;
        let candidate = parent.join(decoded.as_ref());
        let canonical = candidate.canonicalize().ok()?;
        if !canonical.starts_with(root) {
            return None;
        }
        let Ok(bytes) = read_regular_file_bounded(&canonical, MAX_PROJECT_ASSET_BYTES) else {
            return None;
        };
        bytes
    };

    image_decoded_size_bounded(&encoded)
}

fn percent_decode_data(input: &[u8]) -> Result<Vec<u8>, ()> {
    fn hex(byte: u8) -> Result<u8, ()> {
        match byte {
            b'0'..=b'9' => Ok(byte - b'0'),
            b'a'..=b'f' => Ok(byte - b'a' + 10),
            b'A'..=b'F' => Ok(byte - b'A' + 10),
            _ => Err(()),
        }
    }

    let mut decoded = Vec::with_capacity(input.len());
    let mut index = 0;
    while index < input.len() {
        if input[index] == b'%' {
            let high = *input.get(index + 1).ok_or(())?;
            let low = *input.get(index + 2).ok_or(())?;
            decoded.push((hex(high)? << 4) | hex(low)?);
            index += 3;
        } else {
            decoded.push(input[index]);
            index += 1;
        }
    }
    Ok(decoded)
}

fn image_decoded_size_bounded(encoded: &[u8]) -> Option<u64> {
    if encoded.len() as u64 > MAX_PROJECT_ASSET_BYTES {
        return None;
    }
    let mut reader = image::ImageReader::new(std::io::Cursor::new(encoded));
    let mut limits = image::Limits::default();
    limits.max_image_width = Some(MAX_PROJECT_IMAGE_DIMENSION);
    limits.max_image_height = Some(MAX_PROJECT_IMAGE_DIMENSION);
    limits.max_alloc = Some(MAX_PROJECT_IMAGE_DECODE_BYTES);
    reader.limits(limits);
    let (width, height) = reader
        .with_guessed_format()
        .ok()
        .and_then(|reader| reader.into_dimensions().ok())?;
    if width > MAX_PROJECT_IMAGE_DIMENSION || height > MAX_PROJECT_IMAGE_DIMENSION {
        return None;
    }
    let bytes = u64::from(width)
        .checked_mul(u64::from(height))?
        .checked_mul(8)?;
    (bytes <= MAX_PROJECT_IMAGE_DECODE_BYTES).then_some(bytes)
}

fn gltf_resources_stay_in_project(root: &Path, model_path: &Path) -> bool {
    if !model_path
        .metadata()
        .is_ok_and(|metadata| metadata.is_file() && metadata.len() <= MAX_GLTF_MODEL_BYTES)
    {
        return false;
    }
    let Ok(gltf) = gltf::Gltf::open(model_path) else {
        return false;
    };
    let gltf::Gltf { document, blob } = gltf;
    let blob_len = blob.as_ref().map_or(0, Vec::len);
    let buffers = document.buffers();
    let images = document.images();
    let Some(resource_count) = buffers.len().checked_add(images.len()) else {
        return false;
    };
    if resource_count > MAX_GLTF_EXTERNAL_RESOURCES {
        return false;
    }
    let mut accessor_elements = 0usize;
    for accessor in document.accessors() {
        if accessor.count() > MAX_GLTF_ACCESSOR_ELEMENTS {
            return false;
        }
        let Some(total) = accessor_elements.checked_add(accessor.count()) else {
            return false;
        };
        accessor_elements = total;
        if accessor_elements > MAX_GLTF_ACCESSOR_ELEMENTS {
            return false;
        }
    }
    let mut primitive_elements = 0usize;
    let mut primitive_count = 0usize;
    for mesh in document.meshes() {
        for primitive in mesh.primitives() {
            primitive_count = primitive_count.saturating_add(1);
            if primitive_count > MAX_GLTF_EXTERNAL_RESOURCES {
                return false;
            }
            if let Some(positions) = primitive.get(&gltf::Semantic::Positions) {
                let Some(total) = primitive_elements.checked_add(positions.count()) else {
                    return false;
                };
                primitive_elements = total;
            }
            if let Some(indices) = primitive.indices() {
                let Some(total) = primitive_elements.checked_add(indices.count()) else {
                    return false;
                };
                primitive_elements = total;
            }
            if primitive_elements > MAX_GLTF_ACCESSOR_ELEMENTS {
                return false;
            }
        }
    }
    let mut total_bytes = model_path.metadata().map_or(u64::MAX, |meta| meta.len());
    let Some(total) = total_bytes.checked_add(blob_len as u64) else {
        return false;
    };
    total_bytes = total;
    if total_bytes > MAX_PROJECT_GLTF_BYTES {
        return false;
    }
    for buffer in document.buffers() {
        let size = match buffer.source() {
            gltf::buffer::Source::Uri(uri) => {
                let Some(size) = gltf_uri_project_size(root, model_path, uri) else {
                    return false;
                };
                size
            }
            gltf::buffer::Source::Bin => {
                if blob_len as u64 > MAX_PROJECT_ASSET_BYTES {
                    return false;
                }
                0
            }
        };
        let Some(total) = total_bytes.checked_add(size) else {
            return false;
        };
        total_bytes = total;
        if total_bytes > MAX_PROJECT_GLTF_BYTES {
            return false;
        }
    }
    let needs_buffer_views = document
        .images()
        .any(|image| matches!(image.source(), gltf::image::Source::View { .. }));
    let image_buffers = if needs_buffer_views {
        let Some(base) = model_path.parent() else {
            return false;
        };
        let Ok(buffers) = gltf::import_buffers(&document, Some(base), blob) else {
            return false;
        };
        buffers
    } else {
        Vec::new()
    };
    let mut total_decoded_image_bytes = 0u64;
    for image in document.images() {
        let decoded_size = match image.source() {
            gltf::image::Source::Uri { uri, .. } => {
                let Some(size) = gltf_uri_project_size(root, model_path, uri) else {
                    return false;
                };
                let Some(total) = total_bytes.checked_add(size) else {
                    return false;
                };
                total_bytes = total;
                let Some(size) = gltf_image_decoded_size(uri, model_path, root) else {
                    return false;
                };
                size
            }
            gltf::image::Source::View { view, .. } => {
                let Some(data) = image_buffers.get(view.buffer().index()) else {
                    return false;
                };
                let Some(end) = view.offset().checked_add(view.length()) else {
                    return false;
                };
                let Some(encoded) = data.get(view.offset()..end) else {
                    return false;
                };
                let Some(size) = image_decoded_size_bounded(encoded) else {
                    return false;
                };
                size
            }
            gltf::image::Source::Invalid => return false,
        };
        let Some(total) = total_decoded_image_bytes.checked_add(decoded_size) else {
            return false;
        };
        total_decoded_image_bytes = total;
        if total_decoded_image_bytes > MAX_PROJECT_GLTF_BYTES {
            return false;
        }
    }
    total_bytes <= MAX_PROJECT_GLTF_BYTES
}

struct PlayerMeshCache {
    cpu_meshes: HashMap<u64, MeshData>,
    uploaded: HashSet<u64>,
    gltf_keys: HashMap<(PathBuf, usize), u64>,
    failed_gltf_keys: HashSet<(PathBuf, usize)>,
    next_gltf_key: u64,
    mesh_bytes: usize,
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
            gltf_keys: HashMap::new(),
            failed_gltf_keys: HashSet::new(),
            next_gltf_key: 100,
            mesh_bytes: 0,
        }
    }

    fn key_for(&mut self, project_root: &Path, kind: &MeshKind) -> u64 {
        match kind {
            MeshKind::Cube => 1,
            MeshKind::Sphere => 2,
            MeshKind::Plane => 3,
            MeshKind::Gltf { path, mesh_index } => {
                let Some(full_path) = resolve_project_file(project_root, path) else {
                    log::warn!("Skipping glTF path outside project: {path}");
                    return 1;
                };
                let cache_entry = (full_path.clone(), *mesh_index);
                if let Some(&key) = self.gltf_keys.get(&cache_entry) {
                    return key;
                }
                if self.failed_gltf_keys.contains(&cache_entry) {
                    return 1;
                }
                if !gltf_resources_stay_in_project(project_root, &full_path) {
                    log::warn!("Skipping glTF with an external resource path: {path}");
                    self.failed_gltf_keys.insert(cache_entry);
                    return 1;
                }
                let Ok(meshes) = load_gltf_meshes(&full_path) else {
                    self.failed_gltf_keys.insert(cache_entry);
                    return 1;
                };
                let Some(mesh) = meshes.into_iter().nth(*mesh_index) else {
                    self.failed_gltf_keys.insert(cache_entry);
                    return 1;
                };
                let Some(mesh_size) = mesh_data_size(&mesh) else {
                    self.failed_gltf_keys.insert(cache_entry);
                    return 1;
                };
                if mesh_size > MAX_PLAYER_MESH_CACHE_BYTES.saturating_sub(self.mesh_bytes) {
                    log::warn!("Skipping glTF mesh cache over budget: {path}");
                    self.failed_gltf_keys.insert(cache_entry);
                    return 1;
                }
                let key = self.next_gltf_key;
                let Some(next_key) = key.checked_add(1) else {
                    self.failed_gltf_keys.insert(cache_entry);
                    return 1;
                };
                self.next_gltf_key = next_key;
                self.gltf_keys.insert(cache_entry, key);
                self.cpu_meshes.insert(key, mesh);
                self.mesh_bytes += mesh_size;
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
                            joints: v.joints,
                            weights: v.weights,
                        })
                        .collect(),
                    indices: data.indices.clone(),
                    base_color_texture: data.base_color_texture.clone(),
                    morph_count: data.morph_target_count as u32,
                    morph_deltas: data
                        .morph_deltas
                        .iter()
                        .map(|delta| SceneMorphDelta {
                            position: [
                                delta.position[0],
                                delta.position[1],
                                delta.position[2],
                                0.0,
                            ],
                            normal: [delta.normal[0], delta.normal[1], delta.normal[2], 0.0],
                        })
                        .collect(),
                });
            }
        }
        out
    }
}

fn mesh_data_size(mesh: &MeshData) -> Option<usize> {
    let skin_bytes = mesh.skin.as_ref().map_or(0, |skin| {
        skin.inverse_bind_matrices
            .len()
            .saturating_mul(std::mem::size_of::<[[f32; 4]; 4]>())
            .saturating_add(
                skin.joint_names
                    .iter()
                    .map(|name| name.len())
                    .sum::<usize>(),
            )
    });
    let morph_bytes = mesh
        .morph_deltas
        .len()
        .saturating_mul(std::mem::size_of::<fengine_scene::mesh::MeshMorphDelta>());
    mesh.vertices
        .len()
        .checked_mul(std::mem::size_of::<fengine_scene::mesh::MeshVertex>())?
        .checked_add(mesh.indices.len().checked_mul(std::mem::size_of::<u32>())?)?
        .checked_add(
            mesh.base_color_texture
                .as_ref()
                .map_or(0, |(_, pixels)| pixels.len()),
        )?
        .checked_add(skin_bytes)?
        .checked_add(morph_bytes)
}

pub struct PlayerApp {
    project_root: PathBuf,
    manifest: FEngineProject,
    meshes: PlayerMeshCache,
}

impl GameCallbacks for PlayerApp {
    fn on_init(&mut self, engine: &mut EngineContext<'_>) {
        let scene_path = resolve_project_file(&self.project_root, &self.manifest.default_scene);
        if let Some(scene_path) = scene_path.filter(|path| {
            path.metadata().is_ok_and(|metadata| {
                metadata.is_file() && metadata.len() <= MAX_PROJECT_SCENE_BYTES
            })
        }) {
            if let Err(err) = engine.scene.load_json(&scene_path) {
                log::error!("Failed to load scene {}: {err}", scene_path.display());
            }
        } else {
            log::error!(
                "Invalid or missing default scene path in project manifest: {}",
                self.manifest.default_scene
            );
        }
        let script_path = resolve_project_file(&self.project_root, &self.manifest.entry_script);
        if let Some(script_path) = script_path.filter(|path| {
            path.metadata().is_ok_and(|metadata| {
                metadata.is_file() && metadata.len() <= MAX_PROJECT_ASSET_BYTES
            })
        }) {
            if let Err(err) = engine.script.load_file(&script_path) {
                log::error!("Failed to load script {}: {err}", script_path.display());
            }
        } else {
            log::error!(
                "Invalid or missing entry script path in project manifest: {}",
                self.manifest.entry_script
            );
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
                let mut skin_palettes: Vec<[[f32; 4]; 4]> = Vec::new();
                let mut frame_morph_weights: Vec<f32> = Vec::new();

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
                                let shine =
                                    (node.transform.rotation * Vec3::NEG_Z).normalize_or_zero();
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
                                    let pos =
                                        engine.scene.world_matrix(id).transform_point3(Vec3::ZERO);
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
                        let cpu_mesh = self.meshes.cpu_meshes.get(&mesh_key);
                        let (bmin, bmax) = cpu_mesh
                            .map(|m| (m.bounds_min.to_array(), m.bounds_max.to_array()))
                            .unwrap_or(([-0.5; 3], [0.5; 3]));
                        let (skin_offset, skin_count) = cpu_mesh
                            .and_then(|mesh| mesh.skin.as_ref())
                            .and_then(|skin| engine.scene.skin_palette(id, skin))
                            .filter(|palette| {
                                !palette.is_empty()
                                    && skin_palettes
                                        .len()
                                        .checked_add(palette.len())
                                        .is_some_and(|len| len <= MAX_SCENE_SKIN_MATRICES)
                            })
                            .map(|palette| {
                                let offset = skin_palettes.len() as u32;
                                let count = palette.len() as u32;
                                skin_palettes.extend(palette.iter().map(|m| m.to_cols_array_2d()));
                                (offset, count)
                            })
                            .unwrap_or((0, 0));
                        let (morph_offset, morph_count) = cpu_mesh
                            .filter(|mesh| mesh.morph_target_count > 0)
                            .and_then(|mesh| {
                                let count = mesh.morph_target_count;
                                let weights: Vec<f32> = (0..count)
                                    .map(|i| {
                                        if mr.morph_weights.is_empty() {
                                            mesh.default_morph_weights
                                                .get(i)
                                                .copied()
                                                .unwrap_or(0.0)
                                        } else {
                                            mr.morph_weights.get(i).copied().unwrap_or_else(|| {
                                                mesh.default_morph_weights
                                                    .get(i)
                                                    .copied()
                                                    .unwrap_or(0.0)
                                            })
                                        }
                                    })
                                    .collect();
                                let len = frame_morph_weights.len().checked_add(count)?;
                                (len <= MAX_SCENE_MORPH_WEIGHTS).then(|| {
                                    let offset = frame_morph_weights.len() as u32;
                                    frame_morph_weights.extend(weights);
                                    (offset, count as u32)
                                })
                            })
                            .unwrap_or((0, 0));
                        items.push(SceneDrawItem {
                            mesh_key,
                            model: engine.scene.world_matrix(id).to_cols_array_2d(),
                            base_color: mr.material.base_color,
                            metallic: mr.material.metallic,
                            roughness: mr.material.roughness,
                            selected: false,
                            bounds_min: bmin,
                            bounds_max: bmax,
                            skin_offset,
                            skin_count,
                            morph_offset,
                            morph_count,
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
                    skin_palettes,
                    morph_weights: frame_morph_weights,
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

#[cfg(test)]
mod tests {
    use super::{gltf_uri_project_size, percent_decode_data, resolve_project_file};

    #[test]
    fn percent_decode_data_handles_plain_and_escaped_payloads() {
        assert_eq!(percent_decode_data(b"plain").unwrap(), b"plain");
        assert_eq!(
            percent_decode_data(b"hello%20world").unwrap(),
            b"hello world"
        );
        assert!(percent_decode_data(b"bad%2").is_err());
    }

    #[test]
    fn project_file_resolution_rejects_absolute_and_traversal_paths() {
        let root =
            std::env::temp_dir().join(format!("fengine-player-path-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();
        assert!(resolve_project_file(&root, "../outside.txt").is_none());
        assert!(resolve_project_file(&root, "nested/../../outside.txt").is_none());
        assert!(resolve_project_file(&root, "C:/outside.txt").is_none());
        assert!(resolve_project_file(&root, "C:outside.txt").is_none());
        assert!(resolve_project_file(&root, r"nested\outside.txt").is_none());
        assert!(resolve_project_file(&root, "").is_none());
        let _ = std::fs::remove_dir_all(root);
    }

    #[test]
    fn project_file_resolution_accepts_in_root_paths_and_rejects_escaping_symlinks() {
        let root = std::env::temp_dir().join(format!(
            "fengine-player-path-test-valid-{}",
            std::process::id()
        ));
        let outside = root.with_extension("outside");
        let _ = std::fs::remove_dir_all(&root);
        let _ = std::fs::remove_dir_all(&outside);
        std::fs::create_dir_all(&root).unwrap();
        std::fs::create_dir_all(&outside).unwrap();
        std::fs::write(root.join("inside.txt"), "safe").unwrap();
        assert_eq!(
            resolve_project_file(&root, "inside.txt").as_deref(),
            root.canonicalize()
                .ok()
                .map(|p| p.join("inside.txt"))
                .as_deref()
        );
        assert!(resolve_project_file(&root, "new/nested/script.luau").is_some());
        assert!(
            resolve_project_file(&root, root.join("inside.txt").to_string_lossy().as_ref())
                .is_none()
        );

        #[cfg(unix)]
        let symlink_created = std::os::unix::fs::symlink(&outside, root.join("escape")).is_ok();
        #[cfg(windows)]
        let symlink_created =
            std::os::windows::fs::symlink_dir(&outside, root.join("escape")).is_ok();
        #[cfg(not(any(unix, windows)))]
        let symlink_created = false;
        if symlink_created {
            assert!(resolve_project_file(&root, "escape/secret.txt").is_none());
        }

        let _ = std::fs::remove_dir_all(root);
        let _ = std::fs::remove_dir_all(outside);
    }

    #[test]
    fn gltf_external_resources_must_stay_inside_project() {
        let root = std::env::temp_dir().join(format!(
            "fengine-player-gltf-path-test-{}",
            std::process::id()
        ));
        let outside = root.with_extension("gltf-outside");
        let _ = std::fs::remove_dir_all(&root);
        let _ = std::fs::remove_dir_all(&outside);
        std::fs::create_dir_all(root.join("models")).unwrap();
        std::fs::create_dir_all(&outside).unwrap();
        std::fs::write(root.join("models/mesh.bin"), b"buffer").unwrap();
        std::fs::write(outside.join("secret.bin"), b"secret").unwrap();
        let model = root.join("models/model.gltf");
        std::fs::write(&model, b"{}").unwrap();

        assert_eq!(gltf_uri_project_size(&root, &model, "mesh.bin"), Some(6));
        assert_eq!(
            gltf_uri_project_size(&root, &model, "../gltf-outside/secret.bin"),
            None
        );
        assert_eq!(
            gltf_uri_project_size(&root, &model, "%2e%2e/gltf-outside/secret.bin"),
            None
        );
        assert_eq!(
            gltf_uri_project_size(&root, &model, "https://example.test/asset.bin"),
            None
        );
        assert!(
            gltf_uri_project_size(&root, &model, "data:application/octet-stream;base64,AA==")
                .is_some()
        );

        let _ = std::fs::remove_dir_all(root);
        let _ = std::fs::remove_dir_all(outside);
    }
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
    let manifest = match resolve_project_file(&project_root, PROJECT_FILE_NAME)
        .ok_or_else(|| "project manifest path resolves outside the project root".to_string())
        .and_then(|path| load_project_manifest(&path))
    {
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

fn load_project_manifest(path: &Path) -> Result<FEngineProject, String> {
    let bytes = read_regular_file_bounded(path, MAX_PROJECT_MANIFEST_BYTES)
        .map_err(|err| err.to_string())?;
    serde_json::from_slice(&bytes).map_err(|err| err.to_string())
}

fn read_regular_file_bounded(path: &Path, max_bytes: u64) -> std::io::Result<Vec<u8>> {
    use std::io::Read;
    let mut options = std::fs::OpenOptions::new();
    options.read(true);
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
    let mut file = options.open(path)?;
    let metadata = file.metadata()?;
    if metadata.file_type().is_symlink() || !metadata.is_file() || metadata.len() > max_bytes {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "resource is not a regular file or exceeds its size limit",
        ));
    }
    let mut bytes = Vec::with_capacity(usize::try_from(metadata.len()).unwrap_or(0));
    file.take(max_bytes + 1).read_to_end(&mut bytes)?;
    if bytes.len() as u64 > max_bytes {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "resource exceeded its size limit while reading",
        ));
    }
    Ok(bytes)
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
        && rel.len() <= 4096
        && !rel.starts_with('/')
        && !rel.contains('\\')
        && !rel.contains(':')
        && !rel.contains('\0')
        && rel
            .split('/')
            .all(|c| !c.is_empty() && c != "." && c != "..")
}

#[cfg(target_os = "android")]
fn safe_android_destination(root: &Path, rel: &str) -> Option<PathBuf> {
    if !is_safe_asset_rel(rel) {
        return None;
    }
    let parts: Vec<&str> = rel.split('/').collect();
    let mut current = root.to_path_buf();
    for (index, part) in parts.iter().enumerate() {
        current.push(part);
        match std::fs::symlink_metadata(&current) {
            Ok(metadata) => {
                if metadata.file_type().is_symlink()
                    || (index + 1 < parts.len() && !metadata.is_dir())
                {
                    return None;
                }
            }
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
            Err(_) => return None,
        }
    }
    Some(current)
}

/// Extracts the project files bundled in the APK `assets/` dir into the
/// app's private internal-data dir and returns that directory.
///
/// APK assets are NOT real filesystem files, so the plain
/// `Path::join(...)+fs::read` loading used on desktop finds nothing on
/// Android and the exported game starts empty. The exporter writes a
/// `fengine_assets.txt` file list into the APK; when it is missing we
/// fall back to walking the asset dirs recursively. Extraction is
/// skipped per-file when the on-device copy already has identical content.
#[cfg(target_os = "android")]
fn extract_android_project(app: &winit::platform::android::activity::AndroidApp) -> PathBuf {
    use std::ffi::CString;
    use std::io::Read;

    let base = app
        .internal_data_path()
        .or_else(|| app.external_data_path())
        .unwrap_or_else(std::env::temp_dir);
    let dest_root = base.join("fengine_project");
    let mgr = app.asset_manager();

    match std::fs::symlink_metadata(&dest_root) {
        Ok(metadata) if metadata.file_type().is_symlink() || !metadata.is_dir() => {
            eprintln!(
                "FEngine Player: refusing to extract through unsafe project directory {}",
                dest_root.display()
            );
            return dest_root;
        }
        Ok(_) => {}
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
            if let Err(error) = std::fs::create_dir_all(&dest_root) {
                eprintln!(
                    "FEngine Player: cannot create project extraction directory {}: {error}",
                    dest_root.display()
                );
                return dest_root;
            }
        }
        Err(error) => {
            eprintln!(
                "FEngine Player: cannot inspect project extraction directory {}: {error}",
                dest_root.display()
            );
            return dest_root;
        }
    }

    let read_asset = |rel: &str, max_len: usize| -> Option<Vec<u8>> {
        let cpath = CString::new(rel).ok()?;
        let mut asset = mgr.open(&cpath)?;
        if asset.length() > max_len {
            return None;
        }
        let mut buf = Vec::with_capacity(asset.length());
        asset.take(max_len as u64 + 1).read_to_end(&mut buf).ok()?;
        (buf.len() <= max_len).then_some(buf)
    };

    // 1) Preferred: explicit file list written by the exporter.
    let mut files: Vec<String> = Vec::new();
    if let Some(list) = read_asset("fengine_assets.txt", 8 * 1024 * 1024) {
        if let Ok(text) = std::str::from_utf8(&list) {
            for line in text.lines() {
                let rel = line.trim();
                if is_safe_asset_rel(rel) {
                    files.push(rel.to_string());
                    if files.len() >= MAX_ANDROID_PROJECT_FILES {
                        break;
                    }
                }
            }
        }
    }

    // 2) Fallback: recursively walk asset directories (iteratively, so
    //    no helper needs to name the AssetManager type).
    if files.is_empty() {
        let mut stack: Vec<String> = vec![String::new()];
        let mut visited_entries = 0usize;
        while let Some(dir) = stack.pop() {
            if files.len() >= MAX_ANDROID_PROJECT_FILES
                || visited_entries >= MAX_ANDROID_PROJECT_FILES
            {
                break;
            }
            let cdir = match CString::new(dir.as_str()) {
                Ok(c) => c,
                Err(_) => continue,
            };
            let Some(adir) = mgr.open_dir(&cdir) else {
                continue;
            };
            for component in adir {
                if visited_entries >= MAX_ANDROID_PROJECT_FILES {
                    break;
                }
                visited_entries += 1;
                let name = component.to_string_lossy().into_owned();
                if name.is_empty() || name.len() > 4096 || name == "." || name == ".." {
                    continue;
                }
                let rel = if dir.is_empty() {
                    name
                } else {
                    format!("{dir}/{name}")
                };
                if !is_safe_asset_rel(&rel) {
                    continue;
                }
                let opens_as_file = CString::new(rel.as_str())
                    .map(|c| mgr.open(&c).is_some())
                    .unwrap_or(false);
                if opens_as_file {
                    files.push(rel);
                    if files.len() >= MAX_ANDROID_PROJECT_FILES {
                        break;
                    }
                } else if stack.len() + files.len() < MAX_ANDROID_PROJECT_FILES {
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
    files.sort_unstable();
    files.dedup();
    let mut total_extracted_bytes = 0u64;
    for rel in &files {
        if !is_safe_asset_rel(rel) {
            continue;
        }
        let Some(dest) = safe_android_destination(&dest_root, rel) else {
            eprintln!("FEngine Player: refusing unsafe APK destination {rel}");
            continue;
        };
        let Some(cpath) = CString::new(rel.as_str()).ok() else {
            continue;
        };
        let Some(mut asset) = mgr.open(&cpath) else {
            continue;
        };
        let expected_len = asset.length();
        if expected_len as u64 > MAX_PROJECT_ASSET_BYTES {
            eprintln!("FEngine Player: skipping oversized APK asset {rel}");
            continue;
        }
        if total_extracted_bytes.saturating_add(expected_len as u64)
            > MAX_ANDROID_PROJECT_TOTAL_BYTES
        {
            eprintln!("FEngine Player: APK project extraction reached its total size limit");
            break;
        }
        let mut buf = Vec::with_capacity(expected_len);
        if asset
            .take(MAX_PROJECT_ASSET_BYTES + 1)
            .read_to_end(&mut buf)
            .is_err()
            || buf.len() as u64 > MAX_PROJECT_ASSET_BYTES
        {
            eprintln!("FEngine Player: failed to read APK asset {rel}");
            continue;
        }
        total_extracted_bytes = total_extracted_bytes.saturating_add(buf.len() as u64);
        if file_matches_bytes(&dest, &buf) {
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

#[cfg(target_os = "android")]
fn file_matches_bytes(path: &Path, expected: &[u8]) -> bool {
    use std::io::Read;
    let Ok(mut file) = std::fs::File::open(path) else {
        return false;
    };
    if !file
        .metadata()
        .is_ok_and(|metadata| metadata.is_file() && metadata.len() == expected.len() as u64)
    {
        return false;
    }
    let mut buffer = [0u8; 8192];
    for chunk in expected.chunks(buffer.len()) {
        if file.read_exact(&mut buffer[..chunk.len()]).is_err() || &buffer[..chunk.len()] != chunk {
            return false;
        }
    }
    let mut extra = [0u8; 1];
    file.read(&mut extra).is_ok_and(|len| len == 0)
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
