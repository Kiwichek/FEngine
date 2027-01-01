use std::io::Read;
use std::path::Path;

use fengine_math::{Mat4, Vec3};

use crate::SceneError;

/// glTF skin description kept alongside a loaded mesh.
///
/// `joint_names` are the skin's joint node names in glTF skin-joint order.
/// `inverse_bind_matrices` uses the same order and is what maps a vertex from
/// mesh space into each joint's local bind space.
#[derive(Debug, Clone, Default)]
pub struct MeshSkin {
    pub joint_names: Vec<String>,
    pub inverse_bind_matrices: Vec<[[f32; 4]; 4]>,
}

/// Number of skin influences retained per loaded mesh vertex (four glTF sets).
pub const MAX_MESH_JOINTS: usize = 16;
/// Memory guard for morph target deltas on a single mesh.
pub const MAX_MORPH_DELTAS_PER_MESH: usize = 4 * 1024 * 1024;

/// Position/normal delta for one morph target of one vertex.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct MeshMorphDelta {
    pub position: [f32; 3],
    pub normal: [f32; 3],
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct MeshVertex {
    pub pos: [f32; 3],
    pub normal: [f32; 3],
    pub uv: [f32; 2],
    pub color: [f32; 4],
    /// Up to sixteen joint indices into `MeshSkin::joint_names`.
    pub joints: [u16; MAX_MESH_JOINTS],
    /// Skin weights matching `joints`; all zero for static meshes.
    pub weights: [f32; MAX_MESH_JOINTS],
}

#[derive(Debug, Clone)]
pub struct MeshData {
    pub vertices: Vec<MeshVertex>,
    pub indices: Vec<u32>,
    pub bounds_min: Vec3,
    pub bounds_max: Vec3,
    pub base_color_texture: Option<([u32; 2], Vec<u8>)>,
    pub skin: Option<MeshSkin>,
    /// Default morph weights from glTF `mesh.weights` (`morph_target_count` entries).
    pub default_morph_weights: Vec<f32>,
    /// Number of morph targets stored per vertex.
    pub morph_target_count: usize,
    /// Vertex-major morph deltas: `vertices.len() * morph_target_count` entries.
    pub morph_deltas: Vec<MeshMorphDelta>,
}

/// CPU reference of the GPU skinning formula.
///
/// `palette` is indexed by the vertex's joint indices and already contains
/// `ozz_model_matrix * inverse_bind_matrix` for every skin joint.
pub fn skin_vertex_position(
    position: Vec3,
    joints: [u16; MAX_MESH_JOINTS],
    weights: [f32; MAX_MESH_JOINTS],
    palette: &[Mat4],
) -> Vec3 {
    if palette.is_empty() {
        return position;
    }
    let mut skinned = Vec3::ZERO;
    let mut weight_sum = 0.0;
    for (joint, weight) in joints.into_iter().zip(weights) {
        if weight == 0.0 {
            continue;
        }
        let Some(matrix) = palette.get(joint as usize) else {
            continue;
        };
        skinned += matrix.transform_point3(position) * weight;
        weight_sum += weight;
    }
    if weight_sum > 0.0 {
        skinned
    } else {
        position
    }
}

/// CPU reference of the GPU morph-target formula.
///
/// `deltas` uses the same vertex-major layout as `MeshData::morph_deltas`.
pub fn morph_vertex(
    position: Vec3,
    normal: Vec3,
    deltas: &[MeshMorphDelta],
    morph_count: usize,
    vertex_index: usize,
    weights: &[f32],
) -> (Vec3, Vec3) {
    let mut out_pos = position;
    let mut out_normal = normal;
    if morph_count == 0 {
        return (out_pos, out_normal);
    }
    let Some(base) = vertex_index.checked_mul(morph_count) else {
        return (out_pos, out_normal);
    };
    for target in 0..morph_count {
        let weight = weights.get(target).copied().unwrap_or(0.0);
        if weight == 0.0 {
            continue;
        }
        let Some(delta) = deltas.get(base + target) else {
            continue;
        };
        out_pos += Vec3::from_array(delta.position) * weight;
        out_normal += Vec3::from_array(delta.normal) * weight;
    }
    (out_pos, out_normal)
}

fn static_vertex(pos: [f32; 3], normal: [f32; 3], uv: [f32; 2], color: [f32; 4]) -> MeshVertex {
    MeshVertex {
        pos,
        normal,
        uv,
        color,
        joints: [0; MAX_MESH_JOINTS],
        weights: [0.0; MAX_MESH_JOINTS],
    }
}

impl MeshData {
    pub fn compute_bounds(vertices: &[MeshVertex]) -> (Vec3, Vec3) {
        let mut min = Vec3::splat(f32::MAX);
        let mut max = Vec3::splat(f32::MIN);
        for v in vertices {
            let p = Vec3::from_array(v.pos);
            min = min.min(p);
            max = max.max(p);
        }
        if vertices.is_empty() {
            (Vec3::splat(-0.5), Vec3::splat(0.5))
        } else {
            (min, max)
        }
    }
}

/// Unit cube centered at origin (half-extent 0.5).
pub fn create_cube() -> MeshData {
    let faces: [([f32; 3], [[f32; 3]; 4]); 6] = [
        (
            [0.0, 0.0, 1.0],
            [
                [-0.5, -0.5, 0.5],
                [0.5, -0.5, 0.5],
                [0.5, 0.5, 0.5],
                [-0.5, 0.5, 0.5],
            ],
        ),
        (
            [0.0, 0.0, -1.0],
            [
                [0.5, -0.5, -0.5],
                [-0.5, -0.5, -0.5],
                [-0.5, 0.5, -0.5],
                [0.5, 0.5, -0.5],
            ],
        ),
        (
            [1.0, 0.0, 0.0],
            [
                [0.5, -0.5, 0.5],
                [0.5, -0.5, -0.5],
                [0.5, 0.5, -0.5],
                [0.5, 0.5, 0.5],
            ],
        ),
        (
            [-1.0, 0.0, 0.0],
            [
                [-0.5, -0.5, -0.5],
                [-0.5, -0.5, 0.5],
                [-0.5, 0.5, 0.5],
                [-0.5, 0.5, -0.5],
            ],
        ),
        (
            [0.0, 1.0, 0.0],
            [
                [-0.5, 0.5, 0.5],
                [0.5, 0.5, 0.5],
                [0.5, 0.5, -0.5],
                [-0.5, 0.5, -0.5],
            ],
        ),
        (
            [0.0, -1.0, 0.0],
            [
                [-0.5, -0.5, -0.5],
                [0.5, -0.5, -0.5],
                [0.5, -0.5, 0.5],
                [-0.5, -0.5, 0.5],
            ],
        ),
    ];
    let uvs = [[0.0, 1.0], [1.0, 1.0], [1.0, 0.0], [0.0, 0.0]];

    let mut vertices = Vec::with_capacity(24);
    let mut indices = Vec::with_capacity(36);
    for (normal, corners) in faces {
        let base = vertices.len() as u32;
        for (i, pos) in corners.into_iter().enumerate() {
            vertices.push(static_vertex(pos, normal, uvs[i], [1.0, 1.0, 1.0, 1.0]));
        }
        indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
    }
    MeshData {
        vertices,
        indices,
        bounds_min: Vec3::splat(-0.5),
        bounds_max: Vec3::splat(0.5),
        base_color_texture: None,
        skin: None,
        default_morph_weights: Vec::new(),
        morph_target_count: 0,
        morph_deltas: Vec::new(),
    }
}

/// Ground plane centered at origin (10x10 units).
pub fn create_plane(size: f32) -> MeshData {
    let h = size * 0.5;
    let vertices = vec![
        static_vertex([-h, 0.0, h], [0.0, 1.0, 0.0], [0.0, 1.0], [1.0; 4]),
        static_vertex([h, 0.0, h], [0.0, 1.0, 0.0], [1.0, 1.0], [1.0; 4]),
        static_vertex([h, 0.0, -h], [0.0, 1.0, 0.0], [1.0, 0.0], [1.0; 4]),
        static_vertex([-h, 0.0, -h], [0.0, 1.0, 0.0], [0.0, 0.0], [1.0; 4]),
    ];
    let indices = vec![0, 1, 2, 0, 2, 3];
    MeshData {
        vertices,
        indices,
        bounds_min: Vec3::new(-h, -0.05, -h),
        bounds_max: Vec3::new(h, 0.05, h),
        base_color_texture: None,
        skin: None,
        default_morph_weights: Vec::new(),
        morph_target_count: 0,
        morph_deltas: Vec::new(),
    }
}

/// UV sphere with radius 0.5.
pub fn create_uv_sphere(stacks: u32, slices: u32) -> MeshData {
    let radius = 0.5f32;
    let mut vertices = Vec::new();
    let mut indices = Vec::new();

    for i in 0..=stacks {
        let v = i as f32 / stacks as f32;
        let phi = v * std::f32::consts::PI;
        for j in 0..=slices {
            let u = j as f32 / slices as f32;
            let theta = u * std::f32::consts::TAU;
            let nx = phi.sin() * theta.cos();
            let ny = phi.cos();
            let nz = phi.sin() * theta.sin();
            vertices.push(static_vertex(
                [nx * radius, ny * radius, nz * radius],
                [nx, ny, nz],
                [u, v],
                [1.0, 1.0, 1.0, 1.0],
            ));
        }
    }

    let stride = slices + 1;
    for i in 0..stacks {
        for j in 0..slices {
            let a = i * stride + j;
            let b = a + stride;
            indices.extend_from_slice(&[a, b, a + 1, b, b + 1, a + 1]);
        }
    }

    MeshData {
        vertices,
        indices,
        bounds_min: Vec3::splat(-radius),
        bounds_max: Vec3::splat(radius),
        base_color_texture: None,
        skin: None,
        default_morph_weights: Vec::new(),
        morph_target_count: 0,
        morph_deltas: Vec::new(),
    }
}

/// Loads all mesh primitives from a glTF/GLB file, including PBR base colors, vertex colors, and textures.
/// Resources are restricted to the model directory, or the containing project root when present.
pub fn load_gltf_meshes(path: impl AsRef<Path>) -> Result<Vec<MeshData>, SceneError> {
    let path_ref = path.as_ref();
    let asset_root = path_ref
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    load_gltf_meshes_with_root(path_ref, project_root_for(asset_root).unwrap_or(asset_root))
}

/// Loads glTF meshes while allowing external resources contained under `allowed_root`.
/// This supports project layouts where models reference sibling files under an explicit
/// project assets directory. Paths outside that root are rejected after canonicalization.
pub fn load_gltf_meshes_with_root(
    path: impl AsRef<Path>,
    allowed_root: impl AsRef<Path>,
) -> Result<Vec<MeshData>, SceneError> {
    let path_ref = path.as_ref();
    let (doc, buffers, images) = import_gltf_safely_with_root(path_ref, allowed_root.as_ref())?;

    let mut out = Vec::new();
    for mesh in doc.meshes() {
        let mut vertices = Vec::new();
        let mut indices = Vec::new();
        let mut base_color_texture: Option<([u32; 2], Vec<u8>)> = None;
        let mut morph_deltas: Vec<MeshMorphDelta> = Vec::new();
        let mesh_skin = find_mesh_skin(&doc, &buffers, mesh.index());
        let mesh_morph_target_count = mesh
            .primitives()
            .map(|prim| prim.morph_targets().len())
            .max()
            .unwrap_or(0);
        let mut default_morph_weights = vec![0.0f32; mesh_morph_target_count];
        if let Some(weights) = mesh.weights() {
            for (i, weight) in weights.iter().take(mesh_morph_target_count).enumerate() {
                if !weight.is_finite() {
                    return Err(SceneError::GltfLoad(
                        path_ref.display().to_string(),
                        format!("mesh {} has non-finite morph weights", mesh.index()),
                    ));
                }
                default_morph_weights[i] = *weight;
            }
        }

        for prim in mesh.primitives() {
            if prim.mode() != gltf::mesh::Mode::Triangles {
                return Err(SceneError::GltfLoad(
                    path_ref.display().to_string(),
                    format!(
                        "mesh {} primitive {} uses unsupported {:?} topology; only triangles are supported",
                        mesh.index(),
                        prim.index(),
                        prim.mode()
                    ),
                ));
            }
            let reader = prim.reader(|b| Some(&buffers[b.index()]));
            let Some(positions) = reader.read_positions() else {
                continue;
            };
            let normals: Vec<[f32; 3]> = reader
                .read_normals()
                .map(|it| it.collect())
                .unwrap_or_default();
            let uvs: Vec<[f32; 2]> = reader
                .read_tex_coords(0)
                .map(|tc| tc.into_f32().collect())
                .unwrap_or_default();
            let vcolors: Vec<[f32; 4]> = reader
                .read_colors(0)
                .map(|c| c.into_rgba_f32().collect())
                .unwrap_or_default();
            if normals.iter().flatten().any(|v| !v.is_finite())
                || uvs.iter().flatten().any(|v| !v.is_finite())
                || vcolors.iter().flatten().any(|v| !v.is_finite())
            {
                return Err(SceneError::GltfLoad(
                    path_ref.display().to_string(),
                    format!(
                        "mesh {} contains non-finite vertex attributes",
                        mesh.index()
                    ),
                ));
            }

            let pbr = prim.material().pbr_metallic_roughness();
            let factor = pbr.base_color_factor();
            if base_color_texture.is_none() {
                if let Some(tex_info) = pbr.base_color_texture() {
                    let img_idx = tex_info.texture().source().index();
                    if let Some(img) = images.get(img_idx) {
                        if let Some(rgba) = gltf_image_to_rgba8(img) {
                            base_color_texture = Some(([img.width, img.height], rgba));
                        }
                    }
                }
            }

            let primitive_positions: Vec<[f32; 3]> = positions.collect();
            let primitive_vertex_count =
                u32::try_from(primitive_positions.len()).map_err(|_| {
                    SceneError::GltfLoad(
                        path_ref.display().to_string(),
                        "too many primitive vertices".into(),
                    )
                })?;
            let mut primitive_joints = vec![[0u16; MAX_MESH_JOINTS]; primitive_positions.len()];
            let mut primitive_weights = vec![[0.0f32; MAX_MESH_JOINTS]; primitive_positions.len()];
            for set in 0..4usize {
                if let Some(joints) = reader.read_joints(set as u32) {
                    for (idx, joint) in joints.into_u16().enumerate() {
                        if let Some(slot) = primitive_joints.get_mut(idx) {
                            slot[set * 4..set * 4 + 4].copy_from_slice(&joint);
                        }
                    }
                }
                if let Some(weights) = reader.read_weights(set as u32) {
                    for (idx, weight) in weights.into_f32().enumerate() {
                        if let Some(slot) = primitive_weights.get_mut(idx) {
                            slot[set * 4..set * 4 + 4].copy_from_slice(&weight);
                        }
                    }
                }
            }
            let primitive_morph_len = primitive_positions
                .len()
                .checked_mul(mesh_morph_target_count)
                .filter(|len| *len <= MAX_MORPH_DELTAS_PER_MESH)
                .ok_or_else(|| {
                    SceneError::GltfLoad(
                        path_ref.display().to_string(),
                        format!("mesh {} has too many morph target deltas", mesh.index()),
                    )
                })?;
            let mut primitive_morph = vec![MeshMorphDelta::default(); primitive_morph_len];
            for (target_idx, (pos_disp, normal_disp, _)) in reader.read_morph_targets().enumerate()
            {
                if target_idx >= mesh_morph_target_count {
                    break;
                }
                if let Some(pos_disp) = pos_disp {
                    for (idx, delta) in pos_disp.enumerate() {
                        if delta.iter().any(|v| !v.is_finite()) {
                            return Err(SceneError::GltfLoad(
                                path_ref.display().to_string(),
                                format!(
                                    "mesh {} contains non-finite morph position deltas",
                                    mesh.index()
                                ),
                            ));
                        }
                        if let Some(slot) =
                            primitive_morph.get_mut(idx * mesh_morph_target_count + target_idx)
                        {
                            slot.position = delta;
                        }
                    }
                }
                if let Some(normal_disp) = normal_disp {
                    for (idx, delta) in normal_disp.enumerate() {
                        if delta.iter().any(|v| !v.is_finite()) {
                            return Err(SceneError::GltfLoad(
                                path_ref.display().to_string(),
                                format!(
                                    "mesh {} contains non-finite morph normal deltas",
                                    mesh.index()
                                ),
                            ));
                        }
                        if let Some(slot) =
                            primitive_morph.get_mut(idx * mesh_morph_target_count + target_idx)
                        {
                            slot.normal = delta;
                        }
                    }
                }
            }
            let base = u32::try_from(vertices.len()).map_err(|_| {
                SceneError::GltfLoad(
                    path_ref.display().to_string(),
                    "too many mesh vertices".into(),
                )
            })?;
            let total_vertices = base.checked_add(primitive_vertex_count).ok_or_else(|| {
                SceneError::GltfLoad(
                    path_ref.display().to_string(),
                    "mesh vertex count overflow".into(),
                )
            })?;
            if total_vertices > u32::MAX {
                return Err(SceneError::GltfLoad(
                    path_ref.display().to_string(),
                    "too many mesh vertices".into(),
                ));
            }
            if primitive_positions.iter().flatten().any(|v| !v.is_finite()) {
                return Err(SceneError::GltfLoad(
                    path_ref.display().to_string(),
                    format!("mesh {} contains non-finite vertex positions", mesh.index()),
                ));
            }
            for (idx, pos) in primitive_positions.iter().copied().enumerate() {
                let vc = vcolors.get(idx).copied().unwrap_or([1.0, 1.0, 1.0, 1.0]);
                let mut joints = [0u16; MAX_MESH_JOINTS];
                let mut weights = [0.0f32; MAX_MESH_JOINTS];
                if let Some(skin) = &mesh_skin {
                    if let (Some(src_joints), Some(src_weights)) =
                        (primitive_joints.get(idx), primitive_weights.get(idx))
                    {
                        let mut weight_sum = 0.0f32;
                        for k in 0..MAX_MESH_JOINTS {
                            let weight = src_weights[k];
                            if !weight.is_finite() {
                                return Err(SceneError::GltfLoad(
                                    path_ref.display().to_string(),
                                    format!(
                                        "mesh {} contains non-finite skin weights",
                                        mesh.index()
                                    ),
                                ));
                            }
                            let weight = weight.max(0.0);
                            if weight > 0.0 && src_joints[k] as usize >= skin.joint_names.len() {
                                return Err(SceneError::GltfLoad(
                                    path_ref.display().to_string(),
                                    format!(
                                        "mesh {} references skin joint {} outside {} joints",
                                        mesh.index(),
                                        src_joints[k],
                                        skin.joint_names.len()
                                    ),
                                ));
                            }
                            joints[k] = src_joints[k];
                            weights[k] = weight;
                            weight_sum += weight;
                        }
                        if weight_sum > 0.0 {
                            for weight in &mut weights {
                                *weight /= weight_sum;
                            }
                        } else {
                            joints = [0; MAX_MESH_JOINTS];
                            weights = [0.0; MAX_MESH_JOINTS];
                        }
                    }
                }
                vertices.push(MeshVertex {
                    pos,
                    normal: normals.get(idx).copied().unwrap_or([0.0, 1.0, 0.0]),
                    uv: uvs.get(idx).copied().unwrap_or([0.0, 0.0]),
                    color: [
                        vc[0] * factor[0],
                        vc[1] * factor[1],
                        vc[2] * factor[2],
                        vc[3] * factor[3],
                    ],
                    joints,
                    weights,
                });
                let base_index = idx * mesh_morph_target_count;
                for target in 0..mesh_morph_target_count {
                    morph_deltas.push(
                        primitive_morph
                            .get(base_index + target)
                            .copied()
                            .unwrap_or_default(),
                    );
                }
            }

            if let Some(ind_reader) = reader.read_indices() {
                let mut primitive_index_count = 0usize;
                for i in ind_reader.into_u32() {
                    primitive_index_count += 1;
                    if i >= primitive_vertex_count {
                        return Err(SceneError::GltfLoad(
                            path_ref.display().to_string(),
                            format!(
                                "mesh {} contains index {} outside {} vertices",
                                mesh.index(),
                                i,
                                primitive_vertex_count
                            ),
                        ));
                    }
                    let idx = base.checked_add(i).ok_or_else(|| {
                        SceneError::GltfLoad(
                            path_ref.display().to_string(),
                            "mesh index overflow".into(),
                        )
                    })?;
                    indices.push(idx);
                }
                if primitive_index_count % 3 != 0 {
                    return Err(SceneError::GltfLoad(
                        path_ref.display().to_string(),
                        format!(
                            "mesh {} triangle primitive has a non-multiple-of-three index count",
                            mesh.index()
                        ),
                    ));
                }
            } else {
                if primitive_vertex_count % 3 != 0 {
                    return Err(SceneError::GltfLoad(
                        path_ref.display().to_string(),
                        format!(
                            "mesh {} triangle primitive has a non-multiple-of-three vertex count",
                            mesh.index()
                        ),
                    ));
                }
                for i in 0..primitive_vertex_count {
                    indices.push(base + i);
                }
            }
        }

        if !vertices.is_empty() {
            let (bounds_min, bounds_max) = MeshData::compute_bounds(&vertices);
            out.push(MeshData {
                vertices,
                indices,
                bounds_min,
                bounds_max,
                base_color_texture,
                skin: mesh_skin,
                default_morph_weights,
                morph_target_count: mesh_morph_target_count,
                morph_deltas,
            });
        }
    }

    Ok(out)
}

/// Returns the stable joint name used to match glTF skins against ozz
/// skeletons. Unnamed glTF nodes fall back to `joint_<node index>`.
pub(crate) fn skin_joint_name(joint: &gltf::Node<'_>) -> String {
    joint
        .name()
        .filter(|name| !name.is_empty())
        .map(str::to_string)
        .unwrap_or_else(|| format!("joint_{}", joint.index()))
}

/// Finds the glTF skin used by a node referencing `mesh_index` and reads its
/// joint names and inverse bind matrices.
fn find_mesh_skin(
    doc: &gltf::Document,
    buffers: &[gltf::buffer::Data],
    mesh_index: usize,
) -> Option<MeshSkin> {
    let skin = doc.nodes().find_map(|node| {
        if node.mesh().is_some_and(|mesh| mesh.index() == mesh_index) {
            node.skin()
        } else {
            None
        }
    })?;
    let joint_names: Vec<String> = skin.joints().map(|joint| skin_joint_name(&joint)).collect();
    if joint_names.is_empty() {
        return None;
    }
    let inverse_bind_matrices = skin
        .reader(|buffer| Some(&buffers[buffer.index()]))
        .read_inverse_bind_matrices()
        .map(|matrices| matrices.collect::<Vec<_>>())
        .filter(|matrices| {
            matrices.len() == joint_names.len()
                && matrices.iter().flatten().flatten().all(|v| v.is_finite())
        })
        .unwrap_or_else(|| vec![Mat4::IDENTITY.to_cols_array_2d(); joint_names.len()]);
    Some(MeshSkin {
        joint_names,
        inverse_bind_matrices,
    })
}

/// Imports a glTF while constraining every filesystem resource to the selected asset root.
/// Data URIs and embedded GLB buffer views need no filesystem access and remain supported.
pub(crate) fn open_gltf_document(path: &Path) -> Result<gltf::Gltf, SceneError> {
    let label = path.display().to_string();
    let canonical_path = std::fs::canonicalize(path)
        .map_err(|e| SceneError::GltfLoad(label.clone(), e.to_string()))?;
    let bytes = read_regular_file_bounded(&canonical_path, MAX_GLTF_MODEL_BYTES, &label)?;
    let gltf = gltf::Gltf::from_slice(&bytes)
        .map_err(|e| SceneError::GltfLoad(label.clone(), e.to_string()))?;
    validate_gltf_resource_counts(&gltf.document, &label)?;
    Ok(gltf)
}

pub(crate) fn import_gltf_safely(
    path: &Path,
) -> Result<
    (
        gltf::Document,
        Vec<gltf::buffer::Data>,
        Vec<gltf::image::Data>,
    ),
    SceneError,
> {
    let asset_root = path
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    import_gltf_safely_with_root(path, project_root_for(asset_root).unwrap_or(asset_root))
}

fn import_gltf_safely_with_root(
    path: &Path,
    allowed_root: &Path,
) -> Result<
    (
        gltf::Document,
        Vec<gltf::buffer::Data>,
        Vec<gltf::image::Data>,
    ),
    SceneError,
> {
    let canonical_path = std::fs::canonicalize(path)
        .map_err(|e| SceneError::GltfLoad(path.display().to_string(), e.to_string()))?;
    let label = canonical_path.display().to_string();
    let model_bytes = read_regular_file_bounded(&canonical_path, MAX_GLTF_MODEL_BYTES, &label)?;
    let parsed = gltf::Gltf::from_slice(&model_bytes)
        .map_err(|e| SceneError::GltfLoad(label.clone(), e.to_string()))?;
    validate_gltf_resource_counts(&parsed.document, &label)?;
    let gltf::Gltf { document, blob } = parsed;
    let base = canonical_path
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let canonical_base = std::fs::canonicalize(base)
        .map_err(|e| SceneError::GltfLoad(label.clone(), format!("asset directory: {e}")))?;
    let security_root = std::fs::canonicalize(allowed_root)
        .map_err(|e| SceneError::GltfLoad(label.clone(), format!("allowed asset root: {e}")))?;
    if !canonical_base.starts_with(&security_root) {
        return Err(SceneError::GltfLoad(
            label,
            "glTF file is outside the allowed asset root".into(),
        ));
    }

    let mut total_resource_bytes = 0u64;
    let mut json = document.into_json();
    for buffer in &mut json.buffers {
        if let Some(uri) = buffer.uri.as_deref() {
            if uri.starts_with("data:") {
                add_inline_resource_size(uri, "buffer", &mut total_resource_bytes, &label)?;
                continue;
            }
            if let Some(resource) = canonical_external_path(&canonical_base, &security_root, uri)
                .map_err(|reason| {
                    SceneError::GltfLoad(
                        label.clone(),
                        format!("unsafe buffer URI {uri:?}: {reason}"),
                    )
                })?
            {
                let bytes =
                    read_bounded_gltf_resource(&resource, &mut total_resource_bytes, &label)?;
                buffer.uri = Some(format!(
                    "data:application/octet-stream;base64,{}",
                    base64::encode(bytes)
                ));
            }
        }
    }
    for image in &mut json.images {
        if let Some(uri) = image.uri.as_deref() {
            if uri.starts_with("data:") {
                add_inline_resource_size(uri, "image", &mut total_resource_bytes, &label)?;
                continue;
            }
            if let Some(resource) = canonical_external_path(&canonical_base, &security_root, uri)
                .map_err(|reason| {
                    SceneError::GltfLoad(
                        label.clone(),
                        format!("unsafe image URI {uri:?}: {reason}"),
                    )
                })?
            {
                let bytes =
                    read_bounded_gltf_resource(&resource, &mut total_resource_bytes, &label)?;
                let mime = image
                    .mime_type
                    .as_ref()
                    .map(|mime| mime.0.as_str())
                    .or_else(|| match resource.extension().and_then(|ext| ext.to_str()) {
                        Some(ext) if ext.eq_ignore_ascii_case("png") => Some("image/png"),
                        Some(ext)
                            if ext.eq_ignore_ascii_case("jpg")
                                || ext.eq_ignore_ascii_case("jpeg") =>
                        {
                            Some("image/jpeg")
                        }
                        _ => None,
                    })
                    .ok_or_else(|| {
                        SceneError::GltfLoad(
                            label.clone(),
                            format!("cannot determine image MIME type for {uri:?}"),
                        )
                    })?;
                if mime != "image/png" && mime != "image/jpeg" {
                    return Err(SceneError::GltfLoad(
                        label.clone(),
                        format!("unsupported image MIME type {mime:?} for {uri:?}"),
                    ));
                }
                image.uri = Some(format!("data:{mime};base64,{}", base64::encode(bytes)));
            }
        }
    }

    let document = gltf::Document::from_json(json)
        .map_err(|e| SceneError::GltfLoad(label.clone(), e.to_string()))?;
    let buffers = gltf::import_buffers(&document, Some(base), blob)
        .map_err(|e| SceneError::GltfLoad(label.clone(), e.to_string()))?;
    validate_gltf_image_allocations(&document, &buffers, &label)?;
    let images = gltf::import_images(&document, Some(base), &buffers)
        .map_err(|e| SceneError::GltfLoad(label, e.to_string()))?;
    Ok((document, buffers, images))
}

const MAX_GLTF_MODEL_BYTES: u64 = 64 * 1024 * 1024;
const MAX_GLTF_EXTERNAL_RESOURCE_BYTES: u64 = 64 * 1024 * 1024;
const MAX_GLTF_TOTAL_RESOURCE_BYTES: u64 = 128 * 1024 * 1024;
const MAX_GLTF_IMAGE_DIMENSION: u32 = 16_384;
const MAX_GLTF_TOTAL_IMAGE_PIXELS: u64 = 32 * 1024 * 1024;
const MAX_GLTF_BUFFERS: usize = 4_096;
const MAX_GLTF_IMAGES: usize = 4_096;
const MAX_GLTF_MESHES: usize = 16_384;
const MAX_GLTF_NODES: usize = 100_000;
const MAX_GLTF_ACCESSORS: usize = 1_000_000;
const MAX_GLTF_PRIMITIVES: usize = 65_536;

fn validate_gltf_resource_counts(document: &gltf::Document, label: &str) -> Result<(), SceneError> {
    if document.buffers().take(MAX_GLTF_BUFFERS + 1).count() > MAX_GLTF_BUFFERS
        || document.images().take(MAX_GLTF_IMAGES + 1).count() > MAX_GLTF_IMAGES
        || document.meshes().take(MAX_GLTF_MESHES + 1).count() > MAX_GLTF_MESHES
        || document.nodes().take(MAX_GLTF_NODES + 1).count() > MAX_GLTF_NODES
        || document.accessors().take(MAX_GLTF_ACCESSORS + 1).count() > MAX_GLTF_ACCESSORS
    {
        return Err(SceneError::GltfLoad(
            label.into(),
            "glTF document exceeds a resource-count limit".into(),
        ));
    }
    let mut primitive_count = 0usize;
    for mesh in document.meshes() {
        primitive_count = primitive_count
            .checked_add(mesh.primitives().take(MAX_GLTF_PRIMITIVES + 1).count())
            .ok_or_else(|| {
                SceneError::GltfLoad(label.into(), "glTF primitive count overflow".into())
            })?;
        if primitive_count > MAX_GLTF_PRIMITIVES {
            return Err(SceneError::GltfLoad(
                label.into(),
                "glTF document exceeds the primitive-count limit".into(),
            ));
        }
    }
    Ok(())
}

fn validate_gltf_image_allocations(
    document: &gltf::Document,
    buffers: &[gltf::buffer::Data],
    model_label: &str,
) -> Result<(), SceneError> {
    let mut total_pixels = 0u64;
    for image in document.images() {
        let encoded = match image.source() {
            gltf::image::Source::Uri { uri, .. } => {
                let SchemeData::Bytes(bytes) = decode_data_uri_for_dimensions(uri)
                    .map_err(|error| SceneError::GltfLoad(model_label.into(), error))?
                else {
                    continue;
                };
                bytes
            }
            gltf::image::Source::View { view, .. } => {
                let buffer = buffers.get(view.buffer().index()).ok_or_else(|| {
                    SceneError::GltfLoad(
                        model_label.into(),
                        "image references a missing buffer".into(),
                    )
                })?;
                let end = view.offset().checked_add(view.length()).ok_or_else(|| {
                    SceneError::GltfLoad(
                        model_label.into(),
                        "image buffer view range overflow".into(),
                    )
                })?;
                buffer
                    .get(view.offset()..end)
                    .ok_or_else(|| {
                        SceneError::GltfLoad(
                            model_label.into(),
                            "image buffer view is out of bounds".into(),
                        )
                    })?
                    .to_vec()
            }
            gltf::image::Source::Invalid => {
                return Err(SceneError::GltfLoad(
                    model_label.into(),
                    "image source is invalid".into(),
                ));
            }
        };
        let reader = image::ImageReader::new(std::io::Cursor::new(encoded))
            .with_guessed_format()
            .map_err(|error| SceneError::GltfLoad(model_label.into(), error.to_string()))?;
        let (width, height) = reader
            .into_dimensions()
            .map_err(|error| SceneError::GltfLoad(model_label.into(), error.to_string()))?;
        let pixels = u64::from(width)
            .checked_mul(u64::from(height))
            .ok_or_else(|| {
                SceneError::GltfLoad(model_label.into(), "image dimensions overflow".into())
            })?;
        if width == 0
            || height == 0
            || width > MAX_GLTF_IMAGE_DIMENSION
            || height > MAX_GLTF_IMAGE_DIMENSION
        {
            return Err(SceneError::GltfLoad(
                model_label.into(),
                format!("image dimensions {width}x{height} exceed the 16384-pixel side limit"),
            ));
        }
        total_pixels = total_pixels.checked_add(pixels).ok_or_else(|| {
            SceneError::GltfLoad(
                model_label.into(),
                "total image pixel count overflow".into(),
            )
        })?;
        if total_pixels > MAX_GLTF_TOTAL_IMAGE_PIXELS {
            return Err(SceneError::GltfLoad(
                model_label.into(),
                "glTF images exceed the 32-megapixel total decode limit".into(),
            ));
        }
    }
    Ok(())
}

enum SchemeData {
    Bytes(Vec<u8>),
    External,
}

fn decode_data_uri_for_dimensions(uri: &str) -> Result<SchemeData, String> {
    if !uri.starts_with("data:") {
        return Ok(SchemeData::External);
    }
    let (metadata, payload) = uri
        .split_once(',')
        .ok_or_else(|| "malformed image data URI".to_string())?;
    if metadata.ends_with(";base64") {
        if payload.len() as u64 > MAX_GLTF_EXTERNAL_RESOURCE_BYTES * 2 {
            return Err("base64 image URI exceeds its encoded size limit".into());
        }
        base64::decode(payload)
            .map(SchemeData::Bytes)
            .map_err(|error| format!("invalid base64 image URI: {error}"))
    } else {
        let decoded = urlencoding::decode(payload)
            .map_err(|error| format!("invalid image data URI: {error}"))?;
        Ok(SchemeData::Bytes(decoded.into_owned().into_bytes()))
    }
}

fn add_inline_resource_size(
    uri: &str,
    kind: &str,
    total: &mut u64,
    model_label: &str,
) -> Result<(), SceneError> {
    // Counting encoded bytes is conservative and avoids allocating just to
    // estimate a data URI's decoded length.
    let size = u64::try_from(uri.len()).unwrap_or(u64::MAX);
    if size > MAX_GLTF_EXTERNAL_RESOURCE_BYTES {
        return Err(SceneError::GltfLoad(
            model_label.into(),
            format!("inline glTF {kind} exceeds the 64 MiB size limit"),
        ));
    }
    *total = total
        .checked_add(size)
        .filter(|total| *total <= MAX_GLTF_TOTAL_RESOURCE_BYTES)
        .ok_or_else(|| {
            SceneError::GltfLoad(
                model_label.into(),
                "glTF resources exceed the 128 MiB total size limit".into(),
            )
        })?;
    Ok(())
}

fn read_bounded_gltf_resource(
    path: &Path,
    total: &mut u64,
    model_label: &str,
) -> Result<Vec<u8>, SceneError> {
    let mut file = open_regular_file(path).map_err(|e| {
        SceneError::GltfLoad(
            model_label.into(),
            format!("read resource {}: {e}", path.display()),
        )
    })?;
    let metadata = file.metadata().map_err(|e| {
        SceneError::GltfLoad(
            model_label.into(),
            format!("inspect resource {}: {e}", path.display()),
        )
    })?;
    if !metadata.is_file() || metadata.len() > MAX_GLTF_EXTERNAL_RESOURCE_BYTES {
        return Err(SceneError::GltfLoad(
            model_label.into(),
            format!(
                "external resource {} is not a regular file or exceeds the 64 MiB size limit",
                path.display()
            ),
        ));
    }
    *total = total
        .checked_add(metadata.len())
        .filter(|total| *total <= MAX_GLTF_TOTAL_RESOURCE_BYTES)
        .ok_or_else(|| {
            SceneError::GltfLoad(
                model_label.into(),
                "glTF resources exceed the 128 MiB total size limit".into(),
            )
        })?;

    let mut bytes = Vec::with_capacity(metadata.len() as usize);
    file.take(MAX_GLTF_EXTERNAL_RESOURCE_BYTES + 1)
        .read_to_end(&mut bytes)
        .map_err(|e| {
            SceneError::GltfLoad(
                model_label.into(),
                format!("read resource {}: {e}", path.display()),
            )
        })?;
    if bytes.len() as u64 > MAX_GLTF_EXTERNAL_RESOURCE_BYTES {
        return Err(SceneError::GltfLoad(
            model_label.into(),
            format!(
                "external resource {} exceeded the 64 MiB size limit while reading",
                path.display()
            ),
        ));
    }
    Ok(bytes)
}

fn open_regular_file(path: &Path) -> std::io::Result<std::fs::File> {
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
    let file = options.open(path)?;
    let metadata = file.metadata()?;
    if !metadata.is_file() || metadata.file_type().is_symlink() {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "resource is not a regular, non-symlink file",
        ));
    }
    Ok(file)
}

fn read_regular_file_bounded(
    path: &Path,
    max_bytes: u64,
    model_label: &str,
) -> Result<Vec<u8>, SceneError> {
    let mut file = open_regular_file(path).map_err(|e| {
        SceneError::GltfLoad(model_label.into(), format!("read {}: {e}", path.display()))
    })?;
    let metadata = file.metadata().map_err(|e| {
        SceneError::GltfLoad(
            model_label.into(),
            format!("inspect {}: {e}", path.display()),
        )
    })?;
    if metadata.len() > max_bytes {
        return Err(SceneError::GltfLoad(
            model_label.into(),
            format!(
                "{} exceeds the {} byte size limit",
                path.display(),
                max_bytes
            ),
        ));
    }
    let mut bytes = Vec::with_capacity(metadata.len() as usize);
    file.take(max_bytes + 1)
        .read_to_end(&mut bytes)
        .map_err(|e| {
            SceneError::GltfLoad(model_label.into(), format!("read {}: {e}", path.display()))
        })?;
    if bytes.len() as u64 > max_bytes {
        return Err(SceneError::GltfLoad(
            model_label.into(),
            format!("{} exceeded its size limit while reading", path.display()),
        ));
    }
    Ok(bytes)
}

fn validate_external_uri(asset_root: &Path, uri: &str) -> Result<(), String> {
    canonical_external_path(asset_root, asset_root, uri).map(|_| ())
}

fn canonical_external_path(
    resource_base: &Path,
    allowed_root: &Path,
    uri: &str,
) -> Result<Option<std::path::PathBuf>, String> {
    if uri.starts_with("data:") {
        return Ok(None);
    }

    let file_uri_path = uri
        .strip_prefix("file://")
        .or_else(|| uri.strip_prefix("file:"));
    let decoded;
    let raw_path = if let Some(path) = file_uri_path {
        decoded =
            urlencoding::decode(path).map_err(|e| format!("invalid file URI encoding: {e}"))?;
        decoded.as_ref()
    } else if uri.contains(':') {
        // The glTF importer rejects unsupported schemes without reading from disk.
        return Ok(None);
    } else {
        decoded = urlencoding::decode(uri).map_err(|e| format!("invalid percent encoding: {e}"))?;
        decoded.as_ref()
    };

    let requested = Path::new(raw_path);
    let candidate = if requested.is_absolute() {
        requested.to_path_buf()
    } else {
        resource_base.join(requested)
    };
    let resolved = std::fs::canonicalize(&candidate)
        .map_err(|e| format!("resource cannot be resolved safely: {e}"))?;
    if !resolved.starts_with(allowed_root) {
        return Err("resource resolves outside the model directory".into());
    }
    if !resolved.is_file() {
        return Err("resource is not a regular file".into());
    }
    Ok(Some(resolved))
}

fn project_root_for(asset_dir: &Path) -> Option<&Path> {
    asset_dir
        .ancestors()
        .find(|dir| dir.join("project.fproj").is_file())
}

fn gltf_image_to_rgba8(img: &gltf::image::Data) -> Option<Vec<u8>> {
    use gltf::image::Format;
    let pixel_count = (img.width as usize).checked_mul(img.height as usize)?;
    let output_len = pixel_count.checked_mul(4)?;
    let expected_input = pixel_count.checked_mul(match img.format {
        Format::R8G8B8A8 => 4,
        Format::R8G8B8 => 3,
        Format::R8G8 => 2,
        Format::R8 => 1,
        _ => return None,
    })?;
    if img.pixels.len() != expected_input {
        return None;
    }
    let mut out = Vec::with_capacity(output_len);
    match img.format {
        Format::R8G8B8A8 => return Some(img.pixels.clone()),
        Format::R8G8B8 => {
            for chunk in img.pixels.chunks_exact(3) {
                out.extend_from_slice(&[chunk[0], chunk[1], chunk[2], 255]);
            }
        }
        Format::R8G8 => {
            for chunk in img.pixels.chunks_exact(2) {
                out.extend_from_slice(&[chunk[0], chunk[0], chunk[0], chunk[1]]);
            }
        }
        Format::R8 => {
            for &v in &img.pixels {
                out.extend_from_slice(&[v, v, v, 255]);
            }
        }
        _ => return None,
    }
    (out.len() == output_len).then_some(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    static NEXT_TEST_DIR: AtomicUsize = AtomicUsize::new(0);

    fn test_asset_dir() -> std::path::PathBuf {
        let id = NEXT_TEST_DIR.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "fengine-scene-gltf-uri-{}-{id}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn malformed_image_payload_is_rejected() {
        let image = gltf::image::Data {
            pixels: vec![1, 2, 3],
            format: gltf::image::Format::R8G8B8A8,
            width: 1,
            height: 1,
        };
        assert!(gltf_image_to_rgba8(&image).is_none());
    }

    #[test]
    fn image_conversion_checks_size_and_channels() {
        let image = gltf::image::Data {
            pixels: vec![5, 10, 15],
            format: gltf::image::Format::R8G8B8,
            width: 1,
            height: 1,
        };
        assert_eq!(gltf_image_to_rgba8(&image), Some(vec![5, 10, 15, 255]));
    }

    #[test]
    fn external_gltf_resources_must_stay_under_asset_directory() {
        let parent = test_asset_dir();
        let asset_dir = parent.join("model");
        std::fs::create_dir_all(&asset_dir).unwrap();
        let inside = asset_dir.join("mesh data.bin");
        let outside = parent.join("secret.bin");
        std::fs::write(&inside, b"mesh").unwrap();
        std::fs::write(&outside, b"secret").unwrap();
        let root = std::fs::canonicalize(&asset_dir).unwrap();

        assert!(validate_external_uri(&root, "mesh%20data.bin").is_ok());
        assert!(validate_external_uri(&root, "data:application/octet-stream;base64,AA==").is_ok());
        assert!(validate_external_uri(&root, "../secret.bin").is_err());
        assert!(validate_external_uri(&root, "%2e%2e/secret.bin").is_err());
        assert!(validate_external_uri(&root, &format!("file:{}", outside.display())).is_err());

        std::fs::remove_dir_all(parent).unwrap();
    }

    #[test]
    fn gltf_import_rejects_traversal_before_opening_resource() {
        let parent = test_asset_dir();
        let asset_dir = parent.join("model");
        std::fs::create_dir_all(&asset_dir).unwrap();
        let model_path = asset_dir.join("attack.gltf");
        std::fs::write(
            &model_path,
            r#"{
                "asset": {"version": "2.0"},
                "buffers": [{"uri": "../secret-that-does-not-exist.bin", "byteLength": 4}]
            }"#,
        )
        .unwrap();

        let err = import_gltf_safely_with_root(&model_path, &asset_dir)
            .unwrap_err()
            .to_string();
        assert!(err.contains("unsafe buffer URI"), "unexpected error: {err}");
        std::fs::remove_dir_all(parent).unwrap();
    }

    #[test]
    fn project_assets_may_reference_other_files_inside_the_project() {
        let parent = test_asset_dir();
        let model_dir = parent.join("assets/models");
        let shared_dir = parent.join("assets/shared");
        std::fs::create_dir_all(&model_dir).unwrap();
        std::fs::create_dir_all(&shared_dir).unwrap();
        std::fs::write(parent.join("project.fproj"), "{}").unwrap();
        std::fs::write(shared_dir.join("mesh.bin"), [0u8; 4]).unwrap();
        let model_path = model_dir.join("model.gltf");
        std::fs::write(
            &model_path,
            r#"{
                "asset": {"version": "2.0"},
                "buffers": [{"uri": "../shared/mesh.bin", "byteLength": 4}]
            }"#,
        )
        .unwrap();

        let (doc, buffers, images) = import_gltf_safely_with_root(&model_path, &parent).unwrap();
        assert_eq!(doc.buffers().count(), 1);
        assert_eq!(&*buffers[0], &[0u8; 4]);
        assert!(images.is_empty());

        std::fs::remove_dir_all(parent).unwrap();
    }

    #[cfg(unix)]
    #[test]
    fn external_gltf_resource_symlink_cannot_escape_asset_directory() {
        use std::os::unix::fs::symlink;

        let parent = test_asset_dir();
        let asset_dir = parent.join("model");
        std::fs::create_dir_all(&asset_dir).unwrap();
        let outside = parent.join("secret.bin");
        std::fs::write(&outside, b"secret").unwrap();
        symlink(&outside, asset_dir.join("linked.bin")).unwrap();
        let root = std::fs::canonicalize(&asset_dir).unwrap();

        assert!(validate_external_uri(&root, "linked.bin").is_err());
        std::fs::remove_dir_all(parent).unwrap();
    }
}
