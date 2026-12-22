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

/// 3D mesh vertex for forward PBR-lite rendering.
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct SceneVertex {
    pub pos: [f32; 3],
    pub normal: [f32; 3],
    pub uv: [f32; 2],
    pub color: [f32; 4],
}

/// Mesh geometry upload request (cached on GPU by `key`).
#[derive(Clone, Debug)]
pub struct SceneMeshUpload {
    pub key: u64,
    pub vertices: Vec<SceneVertex>,
    pub indices: Vec<u32>,
    pub base_color_texture: Option<([u32; 2], Vec<u8>)>,
}

/// A single 3D draw call in the scene viewport.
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
}

/// Line-segment debug polyline in world space.
#[derive(Clone, Debug)]
pub struct DebugLineList {
    pub segments: Vec<([f32; 3], [f32; 3])>,
    pub color: [f32; 4],
}

/// Frame parameters for the 3D scene viewport pass.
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
        }
    }
}

/// Backend-agnostic 2D UI vertex (matches `egui::epaint::Vertex`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct UiVertex {
    pub pos: [f32; 2],
    pub uv: [f32; 2],
    pub color: [u8; 4],
}

/// Backend-agnostic UI texture update.
pub struct UiTextureUpdate {
    pub id: u64,
    pub pos: Option<[u32; 2]>,
    pub size: [u32; 2],
    pub rgba8: Vec<u8>,
}

/// Backend-agnostic UI draw mesh.
pub struct UiDrawMesh {
    pub clip_rect: [f32; 4],
    pub texture_id: u64,
    pub vertices: Vec<UiVertex>,
    pub indices: Vec<u32>,
}

/// All UI data needed to render a single frame.
#[derive(Default)]
pub struct UiFrameDrawData {
    pub screen_size_points: [f32; 2],
    pub pixels_per_point: f32,
    pub texture_updates: Vec<UiTextureUpdate>,
    pub textures_free: Vec<u64>,
    pub meshes: Vec<UiDrawMesh>,
}

/// Platform-selected graphics context.
#[cfg(any(target_os = "windows", target_os = "android", target_os = "linux"))]
pub type RhiContext = vulkan::VulkanContext;

#[cfg(any(target_os = "ios", target_os = "macos"))]
pub type RhiContext = metal::MetalContext;
