pub mod shader;

#[cfg(any(target_os = "windows", target_os = "android", target_os = "linux"))]
pub mod vulkan;

#[cfg(any(target_os = "ios", target_os = "macos"))]
pub mod metal;

use bytemuck::{Pod, Zeroable};
use thiserror::Error;

/// Reserved `u64` texture id corresponding to `egui::TextureId::User(1)` for the 3D viewport.
pub const VIEWPORT_TEXTURE_ID: u64 = 1 | (1u64 << 63);

#[derive(Debug, Error)]
pub enum RhiError {
    #[error("RHI initialization failed: {0}")]
    Init(String),
    #[error("invalid render input: {0}")]
    InvalidInput(String),
    #[error("Swapchain/surface error: {0}")]
    Surface(String),
    #[error("Shader compilation failed: {0}")]
    Shader(String),
}

pub const MAX_SCENE_SKIN_MATRICES: usize = 16_384;
pub const MAX_SCENE_MORPH_WEIGHTS: usize = 8_192;
pub const MAX_SCENE_SKIN_INFLUENCES: usize = 16;

/// Padded to `vec4` lanes to match the WGSL storage layout.
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct SceneMorphDelta {
    pub position: [f32; 4],
    pub normal: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct SceneVertex {
    pub pos: [f32; 3],
    pub normal: [f32; 3],
    pub uv: [f32; 2],
    pub color: [f32; 4],
    pub joints: [u16; MAX_SCENE_SKIN_INFLUENCES],
    pub weights: [f32; MAX_SCENE_SKIN_INFLUENCES],
}

#[derive(Clone, Debug)]
pub struct SceneMeshUpload {
    pub key: u64,
    pub vertices: Vec<SceneVertex>,
    pub indices: Vec<u32>,
    pub base_color_texture: Option<([u32; 2], Vec<u8>)>,
    pub morph_count: u32,
    /// Vertex-major: `vertices.len() * morph_count` entries.
    pub morph_deltas: Vec<SceneMorphDelta>,
}

#[derive(Clone, Debug)]
pub struct SceneDrawItem {
    pub mesh_key: u64,
    pub model: [[f32; 4]; 4],
    pub base_color: [f32; 4],
    pub metallic: f32,
    pub roughness: f32,
    pub selected: bool,
    pub bounds_min: [f32; 3],
    pub bounds_max: [f32; 3],
    pub skin_offset: u32,
    pub skin_count: u32,
    pub morph_offset: u32,
    pub morph_count: u32,
}

#[derive(Clone, Debug)]
pub struct DebugLineList {
    pub segments: Vec<([f32; 3], [f32; 3])>,
    pub color: [f32; 4],
}

#[derive(Clone, Debug)]
pub struct SceneFrameDrawData {
    pub viewport_size: [u32; 2],
    pub view_proj: [[f32; 4]; 4],
    pub camera_pos: [f32; 3],
    pub light_dir: [f32; 3],
    pub light_color: [f32; 3],
    pub point_light_pos: [f32; 3],
    pub point_light_range: f32,
    pub point_light_color: [f32; 3],
    pub show_grid: bool,
    pub clear_color: [f32; 4],
    pub meshes_to_upload: Vec<SceneMeshUpload>,
    pub items: Vec<SceneDrawItem>,
    pub debug_lines: Vec<DebugLineList>,
    pub skin_palettes: Vec<[[f32; 4]; 4]>,
    pub morph_weights: Vec<f32>,
}

impl Default for SceneFrameDrawData {
    fn default() -> Self {
        Self {
            viewport_size: [800, 600],
            view_proj: fengine_math::Mat4::IDENTITY.to_cols_array_2d(),
            camera_pos: [0.0, 2.0, 5.0],
            light_dir: [0.4, 0.8, 0.4],
            light_color: [1.0, 0.98, 0.95],
            point_light_pos: [0.0, 0.0, 0.0],
            point_light_range: 0.0,
            point_light_color: [0.0, 0.0, 0.0],
            show_grid: true,
            clear_color: [0.11, 0.12, 0.15, 1.0],
            meshes_to_upload: Vec::new(),
            items: Vec::new(),
            debug_lines: Vec::new(),
            skin_palettes: Vec::new(),
            morph_weights: Vec::new(),
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct UiVertex {
    pub pos: [f32; 2],
    pub uv: [f32; 2],
    pub color: [u8; 4],
}

pub struct UiTextureUpdate {
    pub id: u64,
    pub pos: Option<[u32; 2]>,
    pub size: [u32; 2],
    pub rgba8: Vec<u8>,
}

pub struct UiDrawMesh {
    pub clip_rect: [f32; 4],
    pub texture_id: u64,
    pub vertices: Vec<UiVertex>,
    pub indices: Vec<u32>,
}

#[derive(Default)]
pub struct UiFrameDrawData {
    pub screen_size_points: [f32; 2],
    pub pixels_per_point: f32,
    pub texture_updates: Vec<UiTextureUpdate>,
    pub textures_free: Vec<u64>,
    pub meshes: Vec<UiDrawMesh>,
}

#[cfg(any(target_os = "windows", target_os = "android", target_os = "linux"))]
pub type RhiContext = vulkan::VulkanContext;

#[cfg(any(target_os = "ios", target_os = "macos"))]
pub type RhiContext = metal::MetalContext;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scene_vertex_skinning_layout_matches_pipeline_attributes() {
        assert_eq!(std::mem::size_of::<SceneVertex>(), 144);
        assert_eq!(std::mem::offset_of!(SceneVertex, pos), 0);
        assert_eq!(std::mem::offset_of!(SceneVertex, normal), 12);
        assert_eq!(std::mem::offset_of!(SceneVertex, uv), 24);
        assert_eq!(std::mem::offset_of!(SceneVertex, color), 32);
        assert_eq!(std::mem::offset_of!(SceneVertex, joints), 48);
        assert_eq!(std::mem::offset_of!(SceneVertex, weights), 80);
        assert_eq!(std::mem::size_of::<SceneMorphDelta>(), 32);
    }
}
