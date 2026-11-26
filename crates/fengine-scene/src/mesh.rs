use std::path::Path;

use fengine_math::Vec3;

use crate::SceneError;

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct MeshVertex {
    pub pos: [f32; 3],
    pub normal: [f32; 3],
    pub uv: [f32; 2],
    pub color: [f32; 4],
}

#[derive(Debug, Clone)]
pub struct MeshData {
    pub vertices: Vec<MeshVertex>,
    pub indices: Vec<u32>,
    pub bounds_min: Vec3,
    pub bounds_max: Vec3,
    pub base_color_texture: Option<([u32; 2], Vec<u8>)>,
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
        ([0.0, 0.0, 1.0], [[-0.5, -0.5, 0.5], [0.5, -0.5, 0.5], [0.5, 0.5, 0.5], [-0.5, 0.5, 0.5]]),
        ([0.0, 0.0, -1.0], [[0.5, -0.5, -0.5], [-0.5, -0.5, -0.5], [-0.5, 0.5, -0.5], [0.5, 0.5, -0.5]]),
        ([1.0, 0.0, 0.0], [[0.5, -0.5, 0.5], [0.5, -0.5, -0.5], [0.5, 0.5, -0.5], [0.5, 0.5, 0.5]]),
        ([-1.0, 0.0, 0.0], [[-0.5, -0.5, -0.5], [-0.5, -0.5, 0.5], [-0.5, 0.5, 0.5], [-0.5, 0.5, -0.5]]),
        ([0.0, 1.0, 0.0], [[-0.5, 0.5, 0.5], [0.5, 0.5, 0.5], [0.5, 0.5, -0.5], [-0.5, 0.5, -0.5]]),
        ([0.0, -1.0, 0.0], [[-0.5, -0.5, -0.5], [0.5, -0.5, -0.5], [0.5, -0.5, 0.5], [-0.5, -0.5, 0.5]]),
    ];
    let uvs = [[0.0, 1.0], [1.0, 1.0], [1.0, 0.0], [0.0, 0.0]];

    let mut vertices = Vec::with_capacity(24);
    let mut indices = Vec::with_capacity(36);
    for (normal, corners) in faces {
        let base = vertices.len() as u32;
        for (i, pos) in corners.into_iter().enumerate() {
            vertices.push(MeshVertex {
                pos,
                normal,
                uv: uvs[i],
                color: [1.0, 1.0, 1.0, 1.0],
            });
        }
        indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
    }
    MeshData {
        vertices,
        indices,
        bounds_min: Vec3::splat(-0.5),
        bounds_max: Vec3::splat(0.5),
        base_color_texture: None,
    }
}

/// Ground plane centered at origin (10x10 units).
pub fn create_plane(size: f32) -> MeshData {
    let h = size * 0.5;
    let vertices = vec![
        MeshVertex { pos: [-h, 0.0, h], normal: [0.0, 1.0, 0.0], uv: [0.0, 1.0], color: [1.0; 4] },
        MeshVertex { pos: [h, 0.0, h], normal: [0.0, 1.0, 0.0], uv: [1.0, 1.0], color: [1.0; 4] },
        MeshVertex { pos: [h, 0.0, -h], normal: [0.0, 1.0, 0.0], uv: [1.0, 0.0], color: [1.0; 4] },
        MeshVertex { pos: [-h, 0.0, -h], normal: [0.0, 1.0, 0.0], uv: [0.0, 0.0], color: [1.0; 4] },
    ];
    let indices = vec![0, 1, 2, 0, 2, 3];
    MeshData {
        vertices,
        indices,
        bounds_min: Vec3::new(-h, -0.05, -h),
        bounds_max: Vec3::new(h, 0.05, h),
        base_color_texture: None,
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
            vertices.push(MeshVertex {
                pos: [nx * radius, ny * radius, nz * radius],
                normal: [nx, ny, nz],
                uv: [u, v],
                color: [1.0, 1.0, 1.0, 1.0],
            });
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
    }
}

/// Loads all mesh primitives from a glTF/GLB file, including PBR base colors, vertex colors, and textures.
pub fn load_gltf_meshes(path: impl AsRef<Path>) -> Result<Vec<MeshData>, SceneError> {
    let path_ref = path.as_ref();
    let (doc, buffers, images) = gltf::import(path_ref)
        .map_err(|e| SceneError::GltfLoad(path_ref.display().to_string(), e.to_string()))?;

    let mut out = Vec::new();
    for mesh in doc.meshes() {
        let mut vertices = Vec::new();
        let mut indices = Vec::new();
        let mut base_color_texture: Option<([u32; 2], Vec<u8>)> = None;

        for prim in mesh.primitives() {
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

            let base = vertices.len() as u32;
            for (idx, pos) in positions.enumerate() {
                let vc = vcolors.get(idx).copied().unwrap_or([1.0, 1.0, 1.0, 1.0]);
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
                });
            }

            if let Some(ind_reader) = reader.read_indices() {
                for i in ind_reader.into_u32() {
                    indices.push(base + i);
                }
            } else {
                let count = (vertices.len() as u32) - base;
                for i in 0..count {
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
            });
        }
    }

    Ok(out)
}

fn gltf_image_to_rgba8(img: &gltf::image::Data) -> Option<Vec<u8>> {
    use gltf::image::Format;
    let pixel_count = (img.width as usize).checked_mul(img.height as usize)?;
    let mut out = Vec::with_capacity(pixel_count * 4);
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
    Some(out)
}
