use std::collections::HashMap;
use std::mem::size_of;

use ash::vk;
use bytemuck::{Pod, Zeroable};

use crate::shader::compile_wgsl_to_spirv;
use crate::{
    RhiError, SceneFrameDrawData, SceneMeshUpload, SceneMorphDelta, SceneVertex,
    MAX_SCENE_MORPH_WEIGHTS, MAX_SCENE_SKIN_MATRICES,
};

const SCENE_PBR_WGSL: &str = r#"
struct FrameUbo {
    view_proj: mat4x4<f32>,
    camera_pos: vec4<f32>,
    light_dir: vec4<f32>,
    light_color: vec4<f32>,
    point_light_pos_range: vec4<f32>,
    point_light_color: vec4<f32>,
};

@group(0) @binding(0)
var<uniform> frame: FrameUbo;

@group(0) @binding(1)
var<storage, read> skin_palette: array<mat4x4<f32>>;

struct MorphDelta {
    position: vec4<f32>,
    normal: vec4<f32>,
};

@group(0) @binding(2)
var<storage, read> morph_weights: array<f32>;

@group(2) @binding(0)
var<storage, read> morph_deltas: array<MorphDelta>;

@group(1) @binding(0)
var u_albedo: texture_2d<f32>;
@group(1) @binding(1)
var u_sampler: sampler;

struct PushConstants {
    model: mat4x4<f32>,
    base_color: vec4<f32>,
    metallic_roughness: vec4<f32>,
    // x = palette offset, y = palette matrix count, zw = padding
    skin_range: vec4<u32>,
    // x = morph weight offset, y = morph target count, zw = padding
    morph_range: vec4<u32>,
};

var<push_constant> pc: PushConstants;

struct VsIn {
    @location(0) pos: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) color: vec4<f32>,
    @location(4) joints0: vec4<u32>,
    @location(5) weights0: vec4<f32>,
    @location(6) joints1: vec4<u32>,
    @location(7) weights1: vec4<f32>,
    @location(8) joints2: vec4<u32>,
    @location(9) weights2: vec4<f32>,
    @location(10) joints3: vec4<u32>,
    @location(11) weights3: vec4<f32>,
};

struct VsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) world_normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) color: vec4<f32>,
};

fn accumulate_skin(
    base: u32,
    max_index: u32,
    joints: vec4<u32>,
    weights: vec4<f32>,
    current: mat4x4<f32>,
) -> mat4x4<f32> {
    var result = current;
    result = result + skin_palette[base + min(joints.x, max_index)] * weights.x;
    result = result + skin_palette[base + min(joints.y, max_index)] * weights.y;
    result = result + skin_palette[base + min(joints.z, max_index)] * weights.z;
    result = result + skin_palette[base + min(joints.w, max_index)] * weights.w;
    return result;
}

@vertex
fn vs_main(in: VsIn, @builtin(vertex_index) vertex_index: u32) -> VsOut {
    var out: VsOut;
    var morphed_pos = in.pos;
    var morphed_normal = in.normal;
    let morph_count = pc.morph_range.y;
    if (morph_count > 0u) {
        let morph_base = pc.morph_range.x;
        for (var i = 0u; i < morph_count; i = i + 1u) {
            let weight = morph_weights[morph_base + i];
            let delta = morph_deltas[vertex_index * morph_count + i];
            morphed_pos = morphed_pos + delta.position.xyz * weight;
            morphed_normal = morphed_normal + delta.normal.xyz * weight;
        }
    }
    var local_pos = vec4<f32>(morphed_pos, 1.0);
    var local_normal = vec4<f32>(morphed_normal, 0.0);
    let ones = vec4<f32>(1.0, 1.0, 1.0, 1.0);
    let weight_sum = dot(in.weights0, ones) + dot(in.weights1, ones)
        + dot(in.weights2, ones) + dot(in.weights3, ones);
    if (pc.skin_range.y > 0u && weight_sum > 0.0) {
        let base = pc.skin_range.x;
        let max_index = pc.skin_range.y - 1u;
        var skin = mat4x4<f32>(vec4<f32>(0.0), vec4<f32>(0.0), vec4<f32>(0.0), vec4<f32>(0.0));
        skin = accumulate_skin(base, max_index, in.joints0, in.weights0, skin);
        skin = accumulate_skin(base, max_index, in.joints1, in.weights1, skin);
        skin = accumulate_skin(base, max_index, in.joints2, in.weights2, skin);
        skin = accumulate_skin(base, max_index, in.joints3, in.weights3, skin);
        local_pos = skin * local_pos;
        local_normal = skin * local_normal;
    }
    let world_p = pc.model * vec4<f32>(local_pos.xyz, 1.0);
    var clip = frame.view_proj * world_p;
    clip.y = -clip.y;
    out.clip_pos = clip;
    out.world_pos = world_p.xyz;
    out.world_normal = normalize((pc.model * vec4<f32>(local_normal.xyz, 0.0)).xyz);
    out.uv = in.uv;
    out.color = in.color;
    return out;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let n = normalize(in.world_normal);
    let l = normalize(frame.light_dir.xyz);
    let v = normalize(frame.camera_pos.xyz - in.world_pos);
    let h = normalize(l + v);

    let tex_color = textureSample(u_albedo, u_sampler, in.uv);
    let albedo = pc.base_color.rgb * in.color.rgb * tex_color.rgb;
    let metallic = clamp(pc.metallic_roughness.x, 0.0, 1.0);
    let roughness = clamp(pc.metallic_roughness.y, 0.08, 1.0);

    let ndl = max(dot(n, l), 0.0);
    let ndh = max(dot(n, h), 0.0);
    let ndv = max(dot(n, v), 0.0);

    // Simplified Cook-Torrance specular + hemisphere ambient
    let f0 = mix(vec3<f32>(0.04, 0.04, 0.04), albedo, metallic);
    let fresnel = f0 + (vec3<f32>(1.0, 1.0, 1.0) - f0) * pow(1.0 - ndv, 5.0);
    let shininess = mix(128.0, 4.0, roughness * roughness);
    let spec = pow(ndh, shininess) * fresnel * (1.0 - roughness * 0.5);

    let diffuse = albedo * (1.0 - metallic) * ndl;
    let sky_factor = n.y * 0.5 + 0.5;
    let ambient = albedo * mix(vec3<f32>(0.10, 0.11, 0.14), vec3<f32>(0.28, 0.32, 0.40), sky_factor);

    var total_light = ambient + (diffuse + spec) * frame.light_color.rgb;

    // Optional Point Light contribution
    let p_range = frame.point_light_pos_range.w;
    if (p_range > 0.01) {
        let to_light = frame.point_light_pos_range.xyz - in.world_pos;
        let dist = length(to_light);
        if (dist < p_range) {
            let pl = to_light / max(dist, 0.001);
            let p_ndl = max(dot(n, pl), 0.0);
            let atten = pow(1.0 - dist / p_range, 2.0);
            let ph = normalize(pl + v);
            let p_ndh = max(dot(n, ph), 0.0);
            let p_spec = pow(p_ndh, shininess) * fresnel * (1.0 - roughness * 0.5);
            total_light = total_light + (albedo * (1.0 - metallic) * p_ndl + p_spec) * frame.point_light_color.rgb * atten;
        }
    }

    // Simple Reinhard tone mapping
    let mapped = total_light / (total_light + vec3<f32>(1.0, 1.0, 1.0));
    return vec4<f32>(mapped, pc.base_color.a);
}
"#;

const LINE_WGSL: &str = r#"
struct FrameUbo {
    view_proj: mat4x4<f32>,
    camera_pos: vec4<f32>,
    light_dir: vec4<f32>,
    light_color: vec4<f32>,
    point_light_pos_range: vec4<f32>,
    point_light_color: vec4<f32>,
};

@group(0) @binding(0)
var<uniform> frame: FrameUbo;

struct LinePush {
    model: mat4x4<f32>,
    color: vec4<f32>,
};

var<push_constant> pc: LinePush;

struct VsIn {
    @location(0) pos: vec3<f32>,
};

@vertex
fn vs_main(in: VsIn) -> @builtin(position) vec4<f32> {
    var clip = frame.view_proj * pc.model * vec4<f32>(in.pos, 1.0);
    clip.y = -clip.y;
    return clip;
}

@fragment
fn fs_main() -> @location(0) vec4<f32> {
    return pc.color;
}
"#;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct FrameUbo {
    view_proj: [[f32; 4]; 4],
    camera_pos: [f32; 4],
    light_dir: [f32; 4],
    light_color: [f32; 4],
    point_light_pos_range: [f32; 4],
    point_light_color: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct MeshPush {
    model: [[f32; 4]; 4],
    base_color: [f32; 4],
    metallic_roughness: [f32; 4],
    skin_range: [u32; 4],
    morph_range: [u32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct LinePush {
    model: [[f32; 4]; 4],
    color: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct LineVertex {
    pos: [f32; 3],
}

struct GpuTexture {
    image: vk::Image,
    mem: vk::DeviceMemory,
    view: vk::ImageView,
    ds: vk::DescriptorSet,
}

struct GpuMesh {
    vb: vk::Buffer,
    vb_mem: vk::DeviceMemory,
    ib: vk::Buffer,
    ib_mem: vk::DeviceMemory,
    index_count: u32,
    texture: Option<GpuTexture>,
    morph_buf: vk::Buffer,
    morph_mem: vk::DeviceMemory,
    morph_ds: vk::DescriptorSet,
    morph_count: u32,
}

struct OffscreenTarget {
    extent: vk::Extent2D,
    color_image: vk::Image,
    color_mem: vk::DeviceMemory,
    color_view: vk::ImageView,
    depth_image: vk::Image,
    depth_mem: vk::DeviceMemory,
    depth_view: vk::ImageView,
    framebuffer: vk::Framebuffer,
}

pub struct Scene3DVulkanPass {
    render_pass: vk::RenderPass,
    target: OffscreenTarget,
    descriptor_set_layout: vk::DescriptorSetLayout,
    descriptor_pool: vk::DescriptorPool,
    tex_descriptor_set_layout: vk::DescriptorSetLayout,
    tex_descriptor_pool: vk::DescriptorPool,
    tex_sampler: vk::Sampler,
    white_texture: GpuTexture,
    ubo_buffers: Vec<(vk::Buffer, vk::DeviceMemory, vk::DescriptorSet)>,
    skin_buffers: Vec<(vk::Buffer, vk::DeviceMemory)>,
    morph_weight_buffers: Vec<(vk::Buffer, vk::DeviceMemory)>,
    morph_descriptor_set_layout: vk::DescriptorSetLayout,
    morph_descriptor_pool: vk::DescriptorPool,
    mesh_pipeline_layout: vk::PipelineLayout,
    mesh_pipeline: vk::Pipeline,
    line_pipeline_layout: vk::PipelineLayout,
    line_pipeline: vk::Pipeline,
    meshes: HashMap<u64, GpuMesh>,
    grid_vb: (vk::Buffer, vk::DeviceMemory, u32),
    box_vb: (vk::Buffer, vk::DeviceMemory, u32),
    debug_line_vbs: Vec<Option<(vk::Buffer, vk::DeviceMemory, vk::DeviceSize)>>,
}

impl Scene3DVulkanPass {
    pub fn new(
        instance: &ash::Instance,
        physical_device: vk::PhysicalDevice,
        device: &ash::Device,
        command_pool: vk::CommandPool,
        queue: vk::Queue,
        frames_in_flight: usize,
        initial_size: [u32; 2],
    ) -> Result<Self, RhiError> {
        let render_pass = create_offscreen_render_pass(device)?;
        let extent = vk::Extent2D {
            width: initial_size[0].max(64),
            height: initial_size[1].max(64),
        };
        let target =
            create_offscreen_target(instance, physical_device, device, render_pass, extent)?;

        let ubo_bindings = [
            vk::DescriptorSetLayoutBinding::default()
                .binding(0)
                .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT),
            vk::DescriptorSetLayoutBinding::default()
                .binding(1)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::VERTEX),
            vk::DescriptorSetLayoutBinding::default()
                .binding(2)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::VERTEX),
        ];
        let dsl_info = vk::DescriptorSetLayoutCreateInfo::default().bindings(&ubo_bindings);
        let descriptor_set_layout = unsafe { device.create_descriptor_set_layout(&dsl_info, None) }
            .map_err(|e| RhiError::Init(format!("scene dsl: {e}")))?;

        let pool_sizes = [
            vk::DescriptorPoolSize {
                ty: vk::DescriptorType::UNIFORM_BUFFER,
                descriptor_count: frames_in_flight as u32,
            },
            vk::DescriptorPoolSize {
                ty: vk::DescriptorType::STORAGE_BUFFER,
                descriptor_count: (frames_in_flight * 2) as u32,
            },
        ];
        let pool_info = vk::DescriptorPoolCreateInfo::default()
            .max_sets(frames_in_flight as u32)
            .pool_sizes(&pool_sizes);
        let descriptor_pool = unsafe { device.create_descriptor_pool(&pool_info, None) }
            .map_err(|e| RhiError::Init(format!("scene dp: {e}")))?;

        let skin_buffer_size =
            (MAX_SCENE_SKIN_MATRICES * size_of::<[[f32; 4]; 4]>()) as vk::DeviceSize;
        let morph_weight_buffer_size =
            (MAX_SCENE_MORPH_WEIGHTS * size_of::<f32>()) as vk::DeviceSize;
        let mut ubo_buffers = Vec::with_capacity(frames_in_flight);
        let mut skin_buffers = Vec::with_capacity(frames_in_flight);
        let mut morph_weight_buffers = Vec::with_capacity(frames_in_flight);
        let set_layouts = [descriptor_set_layout];
        for _ in 0..frames_in_flight {
            let (buf, mem) = create_buffer(
                instance,
                physical_device,
                device,
                size_of::<FrameUbo>() as vk::DeviceSize,
                vk::BufferUsageFlags::UNIFORM_BUFFER,
                vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
            )?;
            let (skin_buf, skin_mem) = match create_buffer(
                instance,
                physical_device,
                device,
                skin_buffer_size,
                vk::BufferUsageFlags::STORAGE_BUFFER,
                vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
            ) {
                Ok(buffer) => buffer,
                Err(err) => {
                    unsafe {
                        device.destroy_buffer(buf, None);
                        device.free_memory(mem, None);
                    }
                    return Err(err);
                }
            };
            let (morph_buf, morph_mem) = match create_buffer(
                instance,
                physical_device,
                device,
                morph_weight_buffer_size,
                vk::BufferUsageFlags::STORAGE_BUFFER,
                vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
            ) {
                Ok(buffer) => buffer,
                Err(err) => {
                    unsafe {
                        device.destroy_buffer(buf, None);
                        device.free_memory(mem, None);
                        device.destroy_buffer(skin_buf, None);
                        device.free_memory(skin_mem, None);
                    }
                    return Err(err);
                }
            };
            let alloc_ds = vk::DescriptorSetAllocateInfo::default()
                .descriptor_pool(descriptor_pool)
                .set_layouts(&set_layouts);
            let ds = match unsafe { device.allocate_descriptor_sets(&alloc_ds) } {
                Ok(sets) => sets[0],
                Err(e) => {
                    unsafe {
                        device.destroy_buffer(buf, None);
                        device.free_memory(mem, None);
                        device.destroy_buffer(skin_buf, None);
                        device.free_memory(skin_mem, None);
                        device.destroy_buffer(morph_buf, None);
                        device.free_memory(morph_mem, None);
                    }
                    return Err(RhiError::Init(format!("scene alloc ds: {e}")));
                }
            };
            let buf_info = [vk::DescriptorBufferInfo::default()
                .buffer(buf)
                .offset(0)
                .range(size_of::<FrameUbo>() as vk::DeviceSize)];
            let skin_info = [vk::DescriptorBufferInfo::default()
                .buffer(skin_buf)
                .offset(0)
                .range(skin_buffer_size)];
            let morph_weight_info = [vk::DescriptorBufferInfo::default()
                .buffer(morph_buf)
                .offset(0)
                .range(morph_weight_buffer_size)];
            let writes = [
                vk::WriteDescriptorSet::default()
                    .dst_set(ds)
                    .dst_binding(0)
                    .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
                    .buffer_info(&buf_info),
                vk::WriteDescriptorSet::default()
                    .dst_set(ds)
                    .dst_binding(1)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .buffer_info(&skin_info),
                vk::WriteDescriptorSet::default()
                    .dst_set(ds)
                    .dst_binding(2)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .buffer_info(&morph_weight_info),
            ];
            unsafe { device.update_descriptor_sets(&writes, &[]) };
            ubo_buffers.push((buf, mem, ds));
            skin_buffers.push((skin_buf, skin_mem));
            morph_weight_buffers.push((morph_buf, morph_mem));
        }

        let tex_bindings = [
            vk::DescriptorSetLayoutBinding::default()
                .binding(0)
                .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::FRAGMENT),
            vk::DescriptorSetLayoutBinding::default()
                .binding(1)
                .descriptor_type(vk::DescriptorType::SAMPLER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::FRAGMENT),
        ];
        let tex_dsl_info = vk::DescriptorSetLayoutCreateInfo::default().bindings(&tex_bindings);
        let tex_descriptor_set_layout =
            unsafe { device.create_descriptor_set_layout(&tex_dsl_info, None) }
                .map_err(|e| RhiError::Init(format!("scene tex dsl: {e}")))?;

        let tex_pool_sizes = [
            vk::DescriptorPoolSize {
                ty: vk::DescriptorType::SAMPLED_IMAGE,
                descriptor_count: 256,
            },
            vk::DescriptorPoolSize {
                ty: vk::DescriptorType::SAMPLER,
                descriptor_count: 256,
            },
        ];
        let tex_pool_info = vk::DescriptorPoolCreateInfo::default()
            .max_sets(256)
            .pool_sizes(&tex_pool_sizes);
        let tex_descriptor_pool = unsafe { device.create_descriptor_pool(&tex_pool_info, None) }
            .map_err(|e| RhiError::Init(format!("scene tex dp: {e}")))?;

        let sampler_info = vk::SamplerCreateInfo::default()
            .mag_filter(vk::Filter::LINEAR)
            .min_filter(vk::Filter::LINEAR)
            .address_mode_u(vk::SamplerAddressMode::REPEAT)
            .address_mode_v(vk::SamplerAddressMode::REPEAT)
            .address_mode_w(vk::SamplerAddressMode::REPEAT);
        let tex_sampler = unsafe { device.create_sampler(&sampler_info, None) }
            .map_err(|e| RhiError::Init(format!("scene sampler: {e}")))?;

        let white_texture = create_gpu_texture(
            instance,
            physical_device,
            device,
            command_pool,
            queue,
            tex_descriptor_pool,
            tex_descriptor_set_layout,
            tex_sampler,
            1,
            1,
            &[255, 255, 255, 255],
        )?;

        let morph_binding = [vk::DescriptorSetLayoutBinding::default()
            .binding(0)
            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
            .descriptor_count(1)
            .stage_flags(vk::ShaderStageFlags::VERTEX)];
        let morph_dsl_info = vk::DescriptorSetLayoutCreateInfo::default().bindings(&morph_binding);
        let morph_descriptor_set_layout =
            unsafe { device.create_descriptor_set_layout(&morph_dsl_info, None) }
                .map_err(|e| RhiError::Init(format!("scene morph dsl: {e}")))?;
        let morph_pool_sizes = [vk::DescriptorPoolSize {
            ty: vk::DescriptorType::STORAGE_BUFFER,
            descriptor_count: 1024,
        }];
        let morph_pool_info = vk::DescriptorPoolCreateInfo::default()
            .max_sets(1024)
            .pool_sizes(&morph_pool_sizes);
        let morph_descriptor_pool =
            unsafe { device.create_descriptor_pool(&morph_pool_info, None) }
                .map_err(|e| RhiError::Init(format!("scene morph dp: {e}")))?;

        let (mesh_pipeline_layout, mesh_pipeline) = create_mesh_pipeline(
            device,
            render_pass,
            descriptor_set_layout,
            tex_descriptor_set_layout,
            morph_descriptor_set_layout,
        )?;
        let (line_pipeline_layout, line_pipeline) =
            create_line_pipeline(device, render_pass, descriptor_set_layout)?;

        let grid_vb = build_grid_vb(instance, physical_device, device)?;
        let box_vb = build_unit_box_lines_vb(instance, physical_device, device)?;

        Ok(Self {
            render_pass,
            target,
            descriptor_set_layout,
            descriptor_pool,
            tex_descriptor_set_layout,
            tex_descriptor_pool,
            tex_sampler,
            white_texture,
            ubo_buffers,
            skin_buffers,
            morph_weight_buffers,
            morph_descriptor_set_layout,
            morph_descriptor_pool,
            mesh_pipeline_layout,
            mesh_pipeline,
            line_pipeline_layout,
            line_pipeline,
            meshes: HashMap::new(),
            grid_vb,
            box_vb,
            debug_line_vbs: (0..frames_in_flight).map(|_| None).collect(),
        })
    }

    pub fn color_view(&self) -> vk::ImageView {
        self.target.color_view
    }

    pub fn extent(&self) -> vk::Extent2D {
        self.target.extent
    }

    /// Resizes offscreen target if needed. Returns `true` if recreated (caller must re-register view).
    pub fn ensure_size(
        &mut self,
        instance: &ash::Instance,
        physical_device: vk::PhysicalDevice,
        device: &ash::Device,
        width: u32,
        height: u32,
    ) -> Result<bool, RhiError> {
        let w = width.max(64);
        let h = height.max(64);
        if self.target.extent.width == w && self.target.extent.height == h {
            return Ok(false);
        }
        unsafe {
            device.device_wait_idle().map_err(|e| {
                RhiError::Surface(format!("device_wait_idle during viewport resize: {e}"))
            })?;
        }
        let new_target = create_offscreen_target(
            instance,
            physical_device,
            device,
            self.render_pass,
            vk::Extent2D {
                width: w,
                height: h,
            },
        )?;
        unsafe { destroy_offscreen_target(device, &self.target) };
        self.target = new_target;
        Ok(true)
    }

    pub fn upload_meshes(
        &mut self,
        instance: &ash::Instance,
        physical_device: vk::PhysicalDevice,
        device: &ash::Device,
        command_pool: vk::CommandPool,
        queue: vk::Queue,
        uploads: &[SceneMeshUpload],
    ) -> Result<(), RhiError> {
        for m in uploads {
            if self.meshes.contains_key(&m.key) || m.vertices.is_empty() || m.indices.is_empty() {
                continue;
            }
            if m.vertices.len() > u32::MAX as usize
                || m.indices.len() > u32::MAX as usize
                || m.indices
                    .iter()
                    .any(|&idx| idx as usize >= m.vertices.len())
            {
                return Err(RhiError::InvalidInput(format!(
                    "mesh {} has invalid or oversized vertex/index data",
                    m.key
                )));
            }
            if m.morph_count == 0 {
                if !m.morph_deltas.is_empty() {
                    return Err(RhiError::InvalidInput(format!(
                        "mesh {} has morph deltas but morph_count is zero",
                        m.key
                    )));
                }
            } else {
                let expected = m
                    .vertices
                    .len()
                    .checked_mul(m.morph_count as usize)
                    .ok_or_else(|| {
                        RhiError::InvalidInput(format!("mesh {} morph delta count overflow", m.key))
                    })?;
                if m.morph_deltas.len() != expected {
                    return Err(RhiError::InvalidInput(format!(
                        "mesh {} has {} morph deltas (expected {})",
                        m.key,
                        m.morph_deltas.len(),
                        expected
                    )));
                }
            }
            if m.morph_deltas
                .iter()
                .flat_map(|delta| delta.position.iter().chain(delta.normal.iter()))
                .any(|value| !value.is_finite())
            {
                return Err(RhiError::InvalidInput(format!(
                    "mesh {} has non-finite morph deltas",
                    m.key
                )));
            }
            if let Some(([width, height], rgba)) = &m.base_color_texture {
                let expected = (*width as usize)
                    .checked_mul(*height as usize)
                    .and_then(|pixels| pixels.checked_mul(4))
                    .ok_or_else(|| {
                        RhiError::InvalidInput(format!(
                            "mesh {} texture dimensions overflow",
                            m.key
                        ))
                    })?;
                if *width == 0 || *height == 0 || rgba.len() != expected {
                    return Err(RhiError::InvalidInput(format!(
                        "mesh {} texture has dimensions [{}, {}] and {} bytes (expected {})",
                        m.key,
                        width,
                        height,
                        rgba.len(),
                        expected
                    )));
                }
            }
            let vertex_bytes = m
                .vertices
                .len()
                .checked_mul(size_of::<SceneVertex>())
                .ok_or_else(|| {
                    RhiError::InvalidInput(format!("mesh {} vertex size overflow", m.key))
                })?;
            let index_bytes = m
                .indices
                .len()
                .checked_mul(size_of::<u32>())
                .ok_or_else(|| {
                    RhiError::InvalidInput(format!("mesh {} index size overflow", m.key))
                })?;
            let v_bytes = bytemuck::cast_slice(&m.vertices);
            let i_bytes = bytemuck::cast_slice(&m.indices);
            if v_bytes.len() != vertex_bytes || i_bytes.len() != index_bytes {
                return Err(RhiError::InvalidInput(format!(
                    "mesh {} buffer size mismatch",
                    m.key
                )));
            }
            let (vb, vb_mem) = create_host_buffer_with_data(
                instance,
                physical_device,
                device,
                v_bytes,
                vk::BufferUsageFlags::VERTEX_BUFFER,
            )?;
            let (ib, ib_mem) = match create_host_buffer_with_data(
                instance,
                physical_device,
                device,
                i_bytes,
                vk::BufferUsageFlags::INDEX_BUFFER,
            ) {
                Ok(buffer) => buffer,
                Err(err) => {
                    unsafe {
                        device.destroy_buffer(vb, None);
                        device.free_memory(vb_mem, None);
                    }
                    return Err(err);
                }
            };
            let placeholder = [SceneMorphDelta::zeroed()];
            let morph_bytes: &[u8] = if m.morph_deltas.is_empty() {
                bytemuck::cast_slice(&placeholder)
            } else {
                bytemuck::cast_slice(&m.morph_deltas)
            };
            let (morph_buf, morph_mem) = match create_host_buffer_with_data(
                instance,
                physical_device,
                device,
                morph_bytes,
                vk::BufferUsageFlags::STORAGE_BUFFER,
            ) {
                Ok(buffer) => buffer,
                Err(err) => {
                    unsafe {
                        device.destroy_buffer(vb, None);
                        device.free_memory(vb_mem, None);
                        device.destroy_buffer(ib, None);
                        device.free_memory(ib_mem, None);
                    }
                    return Err(err);
                }
            };
            let texture = if let Some(([w, h], ref rgba)) = m.base_color_texture {
                if w > 0 && h > 0 && !rgba.is_empty() {
                    match create_gpu_texture(
                        instance,
                        physical_device,
                        device,
                        command_pool,
                        queue,
                        self.tex_descriptor_pool,
                        self.tex_descriptor_set_layout,
                        self.tex_sampler,
                        w,
                        h,
                        rgba,
                    ) {
                        Ok(texture) => Some(texture),
                        Err(err) => {
                            unsafe {
                                device.destroy_buffer(vb, None);
                                device.free_memory(vb_mem, None);
                                device.destroy_buffer(ib, None);
                                device.free_memory(ib_mem, None);
                                device.destroy_buffer(morph_buf, None);
                                device.free_memory(morph_mem, None);
                            }
                            return Err(err);
                        }
                    }
                } else {
                    None
                }
            } else {
                None
            };
            let morph_ds = match create_storage_descriptor_set(
                device,
                self.morph_descriptor_pool,
                self.morph_descriptor_set_layout,
                morph_buf,
                morph_bytes.len() as vk::DeviceSize,
            ) {
                Ok(ds) => ds,
                Err(err) => {
                    unsafe {
                        device.destroy_buffer(vb, None);
                        device.free_memory(vb_mem, None);
                        device.destroy_buffer(ib, None);
                        device.free_memory(ib_mem, None);
                        device.destroy_buffer(morph_buf, None);
                        device.free_memory(morph_mem, None);
                        if let Some(tex) = texture {
                            device.destroy_image_view(tex.view, None);
                            device.destroy_image(tex.image, None);
                            device.free_memory(tex.mem, None);
                        }
                    }
                    return Err(err);
                }
            };
            self.meshes.insert(
                m.key,
                GpuMesh {
                    vb,
                    vb_mem,
                    ib,
                    ib_mem,
                    index_count: u32::try_from(m.indices.len()).map_err(|_| {
                        RhiError::InvalidInput(format!("mesh {} has too many indices", m.key))
                    })?,
                    texture,
                    morph_buf,
                    morph_mem,
                    morph_ds,
                    morph_count: m.morph_count,
                },
            );
        }
        Ok(())
    }

    pub fn record_commands(
        &mut self,
        instance: &ash::Instance,
        physical_device: vk::PhysicalDevice,
        device: &ash::Device,
        cmd: vk::CommandBuffer,
        frame_idx: usize,
        scene: &SceneFrameDrawData,
    ) -> Result<(), RhiError> {
        if frame_idx >= self.ubo_buffers.len() || frame_idx >= self.debug_line_vbs.len() {
            return Err(RhiError::InvalidInput(format!(
                "scene frame index {frame_idx} is outside the configured frames in flight"
            )));
        }
        self.validate_draw_data(frame_idx, scene)?;
        let (ubo_buf, ubo_mem, ubo_ds) = self.ubo_buffers[frame_idx];
        let _ = ubo_buf;
        let ubo_data = FrameUbo {
            view_proj: scene.view_proj,
            camera_pos: [
                scene.camera_pos[0],
                scene.camera_pos[1],
                scene.camera_pos[2],
                1.0,
            ],
            light_dir: [
                scene.light_dir[0],
                scene.light_dir[1],
                scene.light_dir[2],
                0.0,
            ],
            light_color: [
                scene.light_color[0],
                scene.light_color[1],
                scene.light_color[2],
                1.0,
            ],
            point_light_pos_range: [
                scene.point_light_pos[0],
                scene.point_light_pos[1],
                scene.point_light_pos[2],
                scene.point_light_range,
            ],
            point_light_color: [
                scene.point_light_color[0],
                scene.point_light_color[1],
                scene.point_light_color[2],
                1.0,
            ],
        };
        unsafe {
            let ptr = device
                .map_memory(
                    ubo_mem,
                    0,
                    size_of::<FrameUbo>() as vk::DeviceSize,
                    vk::MemoryMapFlags::empty(),
                )
                .map_err(|e| RhiError::Surface(format!("map ubo: {e}")))?;
            std::ptr::copy_nonoverlapping(
                bytemuck::bytes_of(&ubo_data).as_ptr(),
                ptr as *mut u8,
                size_of::<FrameUbo>(),
            );
            device.unmap_memory(ubo_mem);
        }
        if !scene.skin_palettes.is_empty() {
            let (skin_buf, skin_mem) = self.skin_buffers[frame_idx];
            let _ = skin_buf;
            let palette_bytes = bytemuck::cast_slice(&scene.skin_palettes);
            let byte_len = palette_bytes.len() as vk::DeviceSize;
            unsafe {
                let ptr = device
                    .map_memory(skin_mem, 0, byte_len, vk::MemoryMapFlags::empty())
                    .map_err(|e| RhiError::Surface(format!("map skin palette: {e}")))?;
                std::ptr::copy_nonoverlapping(
                    palette_bytes.as_ptr(),
                    ptr as *mut u8,
                    byte_len as usize,
                );
                device.unmap_memory(skin_mem);
            }
        }
        if !scene.morph_weights.is_empty() {
            let (_morph_buf, morph_mem) = self.morph_weight_buffers[frame_idx];
            let weight_bytes = bytemuck::cast_slice(&scene.morph_weights);
            let byte_len = weight_bytes.len() as vk::DeviceSize;
            unsafe {
                let ptr = device
                    .map_memory(morph_mem, 0, byte_len, vk::MemoryMapFlags::empty())
                    .map_err(|e| RhiError::Surface(format!("map morph weights: {e}")))?;
                std::ptr::copy_nonoverlapping(
                    weight_bytes.as_ptr(),
                    ptr as *mut u8,
                    byte_len as usize,
                );
                device.unmap_memory(morph_mem);
            }
        }

        let clear_values = [
            vk::ClearValue {
                color: vk::ClearColorValue {
                    float32: scene.clear_color,
                },
            },
            vk::ClearValue {
                depth_stencil: vk::ClearDepthStencilValue {
                    depth: 1.0,
                    stencil: 0,
                },
            },
        ];

        let rp_begin = vk::RenderPassBeginInfo::default()
            .render_pass(self.render_pass)
            .framebuffer(self.target.framebuffer)
            .render_area(vk::Rect2D {
                offset: vk::Offset2D { x: 0, y: 0 },
                extent: self.target.extent,
            })
            .clear_values(&clear_values);

        unsafe {
            device.cmd_begin_render_pass(cmd, &rp_begin, vk::SubpassContents::INLINE);

            let viewport = vk::Viewport {
                x: 0.0,
                y: 0.0,
                width: self.target.extent.width as f32,
                height: self.target.extent.height as f32,
                min_depth: 0.0,
                max_depth: 1.0,
            };
            let scissor = vk::Rect2D {
                offset: vk::Offset2D { x: 0, y: 0 },
                extent: self.target.extent,
            };
            device.cmd_set_viewport(cmd, 0, &[viewport]);
            device.cmd_set_scissor(cmd, 0, &[scissor]);

            // 1. Draw meshes
            device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, self.mesh_pipeline);
            device.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::GRAPHICS,
                self.mesh_pipeline_layout,
                0,
                &[ubo_ds],
                &[],
            );

            for item in &scene.items {
                if let Some(gpu_mesh) = self.meshes.get(&item.mesh_key) {
                    let tex_ds = gpu_mesh
                        .texture
                        .as_ref()
                        .map(|t| t.ds)
                        .unwrap_or(self.white_texture.ds);
                    device.cmd_bind_descriptor_sets(
                        cmd,
                        vk::PipelineBindPoint::GRAPHICS,
                        self.mesh_pipeline_layout,
                        1,
                        &[tex_ds],
                        &[],
                    );
                    device.cmd_bind_descriptor_sets(
                        cmd,
                        vk::PipelineBindPoint::GRAPHICS,
                        self.mesh_pipeline_layout,
                        2,
                        &[gpu_mesh.morph_ds],
                        &[],
                    );
                    let push = MeshPush {
                        model: item.model,
                        base_color: item.base_color,
                        metallic_roughness: [item.metallic, item.roughness, 0.0, 0.0],
                        skin_range: [item.skin_offset, item.skin_count, 0, 0],
                        morph_range: [
                            item.morph_offset,
                            if item.morph_count > 0 {
                                gpu_mesh.morph_count
                            } else {
                                0
                            },
                            0,
                            0,
                        ],
                    };
                    device.cmd_push_constants(
                        cmd,
                        self.mesh_pipeline_layout,
                        vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT,
                        0,
                        bytemuck::bytes_of(&push),
                    );
                    device.cmd_bind_vertex_buffers(cmd, 0, &[gpu_mesh.vb], &[0]);
                    device.cmd_bind_index_buffer(cmd, gpu_mesh.ib, 0, vk::IndexType::UINT32);
                    device.cmd_draw_indexed(cmd, gpu_mesh.index_count, 1, 0, 0, 0);
                }
            }

            // 2. Draw Grid & Selection AABB lines
            device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, self.line_pipeline);
            device.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::GRAPHICS,
                self.line_pipeline_layout,
                0,
                &[ubo_ds],
                &[],
            );

            if scene.show_grid {
                let push = LinePush {
                    model: fengine_math::Mat4::IDENTITY.to_cols_array_2d(),
                    color: [0.30, 0.33, 0.38, 1.0],
                };
                device.cmd_push_constants(
                    cmd,
                    self.line_pipeline_layout,
                    vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT,
                    0,
                    bytemuck::bytes_of(&push),
                );
                device.cmd_bind_vertex_buffers(cmd, 0, &[self.grid_vb.0], &[0]);
                device.cmd_draw(cmd, self.grid_vb.2, 1, 0, 0);
            }

            for item in &scene.items {
                if !item.selected {
                    continue;
                }
                let bmin = fengine_math::Vec3::from_array(item.bounds_min);
                let bmax = fengine_math::Vec3::from_array(item.bounds_max);
                let center = (bmin + bmax) * 0.5;
                let size = (bmax - bmin) * 1.02;
                let local_box = fengine_math::Mat4::from_translation(center)
                    * fengine_math::Mat4::from_scale(size);
                let world_box = fengine_math::Mat4::from_cols_array_2d(&item.model) * local_box;

                let push = LinePush {
                    model: world_box.to_cols_array_2d(),
                    color: [1.0, 0.65, 0.12, 1.0],
                };
                device.cmd_push_constants(
                    cmd,
                    self.line_pipeline_layout,
                    vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT,
                    0,
                    bytemuck::bytes_of(&push),
                );
                device.cmd_bind_vertex_buffers(cmd, 0, &[self.box_vb.0], &[0]);
                device.cmd_draw(cmd, self.box_vb.2, 1, 0, 0);
            }

            // 3. Draw dynamic debug lines (e.g. physics trajectory prediction)
            if !scene.debug_lines.is_empty() {
                let mut all_verts: Vec<LineVertex> = Vec::new();
                let mut ranges: Vec<(u32, u32, [f32; 4])> =
                    Vec::with_capacity(scene.debug_lines.len());
                for list in &scene.debug_lines {
                    let first = u32::try_from(all_verts.len()).map_err(|_| {
                        RhiError::InvalidInput("debug line vertex count overflow".into())
                    })?;
                    for &(a, b) in &list.segments {
                        if a.iter().chain(b.iter()).any(|v| !v.is_finite()) {
                            return Err(RhiError::InvalidInput(
                                "debug line contains non-finite coordinates".into(),
                            ));
                        }
                        all_verts.push(LineVertex { pos: a });
                        all_verts.push(LineVertex { pos: b });
                    }
                    let end = u32::try_from(all_verts.len()).map_err(|_| {
                        RhiError::InvalidInput("debug line vertex count overflow".into())
                    })?;
                    let count = end - first;
                    if count > 0 {
                        ranges.push((first, count, list.color));
                    }
                }

                if !all_verts.is_empty() {
                    let needed = (all_verts.len() * size_of::<LineVertex>()) as vk::DeviceSize;
                    let needs_alloc = match self.debug_line_vbs[frame_idx] {
                        Some((_, _, cap)) => cap < needed,
                        None => true,
                    };
                    if needs_alloc {
                        if let Some((old_b, old_m, _)) = self.debug_line_vbs[frame_idx].take() {
                            device.destroy_buffer(old_b, None);
                            device.free_memory(old_m, None);
                        }
                        let cap =
                            needed
                                .max(1024)
                                .checked_next_power_of_two()
                                .ok_or_else(|| {
                                    RhiError::InvalidInput("debug line buffer is too large".into())
                                })?;
                        let (b, m) = create_buffer(
                            instance,
                            physical_device,
                            device,
                            cap,
                            vk::BufferUsageFlags::VERTEX_BUFFER,
                            vk::MemoryPropertyFlags::HOST_VISIBLE
                                | vk::MemoryPropertyFlags::HOST_COHERENT,
                        )?;
                        self.debug_line_vbs[frame_idx] = Some((b, m, cap));
                    }

                    let (vb, vb_mem, _) = self.debug_line_vbs[frame_idx].ok_or_else(|| {
                        RhiError::Surface("debug line buffer allocation failed".into())
                    })?;
                    let ptr = device
                        .map_memory(vb_mem, 0, needed, vk::MemoryMapFlags::empty())
                        .map_err(|e| RhiError::Surface(format!("map debug_lines: {e}")))?;
                    std::ptr::copy_nonoverlapping(
                        bytemuck::cast_slice(&all_verts).as_ptr(),
                        ptr as *mut u8,
                        needed as usize,
                    );
                    device.unmap_memory(vb_mem);

                    device.cmd_bind_vertex_buffers(cmd, 0, &[vb], &[0]);
                    for (first, count, color) in ranges {
                        let push = LinePush {
                            model: fengine_math::Mat4::IDENTITY.to_cols_array_2d(),
                            color,
                        };
                        device.cmd_push_constants(
                            cmd,
                            self.line_pipeline_layout,
                            vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT,
                            0,
                            bytemuck::bytes_of(&push),
                        );
                        device.cmd_draw(cmd, count, 1, first, 0);
                    }
                }
            }

            device.cmd_end_render_pass(cmd);
        }

        Ok(())
    }

    pub fn validate_draw_data(
        &self,
        frame_idx: usize,
        scene: &SceneFrameDrawData,
    ) -> Result<(), RhiError> {
        if frame_idx >= self.ubo_buffers.len() || frame_idx >= self.debug_line_vbs.len() {
            return Err(RhiError::InvalidInput(format!(
                "scene frame index {frame_idx} is outside the configured frames in flight"
            )));
        }
        if scene.view_proj.iter().flatten().any(|v| !v.is_finite())
            || scene.camera_pos.iter().any(|v| !v.is_finite())
            || scene.light_dir.iter().any(|v| !v.is_finite())
            || scene.light_color.iter().any(|v| !v.is_finite())
            || scene.point_light_pos.iter().any(|v| !v.is_finite())
            || !scene.point_light_range.is_finite()
            || scene.point_light_color.iter().any(|v| !v.is_finite())
            || scene.clear_color.iter().any(|v| !v.is_finite())
        {
            return Err(RhiError::InvalidInput(
                "scene frame contains non-finite values".into(),
            ));
        }
        if scene.skin_palettes.len() > MAX_SCENE_SKIN_MATRICES {
            return Err(RhiError::InvalidInput(format!(
                "scene skin palette has {} matrices (limit {MAX_SCENE_SKIN_MATRICES})",
                scene.skin_palettes.len()
            )));
        }
        if scene
            .skin_palettes
            .iter()
            .flatten()
            .flatten()
            .any(|v| !v.is_finite())
        {
            return Err(RhiError::InvalidInput(
                "scene skin palette contains non-finite values".into(),
            ));
        }
        if scene.morph_weights.len() > MAX_SCENE_MORPH_WEIGHTS {
            return Err(RhiError::InvalidInput(format!(
                "scene morph weights count is {} (limit {MAX_SCENE_MORPH_WEIGHTS})",
                scene.morph_weights.len()
            )));
        }
        if scene.morph_weights.iter().any(|v| !v.is_finite()) {
            return Err(RhiError::InvalidInput(
                "scene morph weights contain non-finite values".into(),
            ));
        }
        for item in &scene.items {
            if item.model.iter().flatten().any(|v| !v.is_finite())
                || item.base_color.iter().any(|v| !v.is_finite())
                || !item.metallic.is_finite()
                || !item.roughness.is_finite()
                || item.bounds_min.iter().any(|v| !v.is_finite())
                || item.bounds_max.iter().any(|v| !v.is_finite())
            {
                return Err(RhiError::InvalidInput(format!(
                    "scene draw item for mesh {} contains non-finite values",
                    item.mesh_key
                )));
            }
            if item
                .bounds_min
                .iter()
                .zip(item.bounds_max.iter())
                .any(|(min, max)| min > max)
            {
                return Err(RhiError::InvalidInput(format!(
                    "scene draw item for mesh {} has inverted bounds",
                    item.mesh_key
                )));
            }
            if item.skin_count > 0 {
                let end = item
                    .skin_offset
                    .checked_add(item.skin_count)
                    .map(|end| end as usize)
                    .ok_or_else(|| {
                        RhiError::InvalidInput(format!(
                            "scene draw item for mesh {} has an overflowing skin palette range",
                            item.mesh_key
                        ))
                    })?;
                if end > scene.skin_palettes.len() {
                    return Err(RhiError::InvalidInput(format!(
                        "scene draw item for mesh {} references skin palette range {}..{} of {}",
                        item.mesh_key,
                        item.skin_offset,
                        end,
                        scene.skin_palettes.len()
                    )));
                }
            }
            if item.morph_count > 0 {
                let Some(mesh) = self.meshes.get(&item.mesh_key) else {
                    return Err(RhiError::InvalidInput(format!(
                        "scene draw item for mesh {} references an unloaded mesh",
                        item.mesh_key
                    )));
                };
                if mesh.morph_count != item.morph_count {
                    return Err(RhiError::InvalidInput(format!(
                        "scene draw item for mesh {} has morph_count {} but the mesh has {}",
                        item.mesh_key, item.morph_count, mesh.morph_count
                    )));
                }
                let end = item
                    .morph_offset
                    .checked_add(item.morph_count)
                    .map(|end| end as usize)
                    .ok_or_else(|| {
                        RhiError::InvalidInput(format!(
                            "scene draw item for mesh {} has an overflowing morph weight range",
                            item.mesh_key
                        ))
                    })?;
                if end > scene.morph_weights.len() {
                    return Err(RhiError::InvalidInput(format!(
                        "scene draw item for mesh {} references morph weights {}..{} of {}",
                        item.mesh_key,
                        item.morph_offset,
                        end,
                        scene.morph_weights.len()
                    )));
                }
            }
        }
        let debug_vertex_count = scene
            .debug_lines
            .iter()
            .try_fold(0usize, |count, list| {
                if list.color.iter().any(|v| !v.is_finite()) {
                    return None;
                }
                if list
                    .segments
                    .iter()
                    .flat_map(|(a, b)| a.iter().chain(b.iter()))
                    .any(|v| !v.is_finite())
                {
                    return None;
                }
                count.checked_add(list.segments.len().checked_mul(2)?)
            })
            .ok_or_else(|| RhiError::InvalidInput("invalid or oversized debug line data".into()))?;
        if debug_vertex_count > u32::MAX as usize
            || debug_vertex_count
                .checked_mul(size_of::<LineVertex>())
                .is_none()
        {
            return Err(RhiError::InvalidInput(
                "debug line data exceeds Vulkan limits".into(),
            ));
        }
        Ok(())
    }

    pub fn destroy(&mut self, device: &ash::Device) {
        unsafe {
            for (b, m, _) in self.debug_line_vbs.drain(..).flatten() {
                device.destroy_buffer(b, None);
                device.free_memory(m, None);
            }
            device.destroy_buffer(self.grid_vb.0, None);
            device.free_memory(self.grid_vb.1, None);
            device.destroy_buffer(self.box_vb.0, None);
            device.free_memory(self.box_vb.1, None);
            for (_, m) in self.meshes.drain() {
                if let Some(tex) = m.texture {
                    device.destroy_image_view(tex.view, None);
                    device.destroy_image(tex.image, None);
                    device.free_memory(tex.mem, None);
                }
                device.destroy_buffer(m.vb, None);
                device.free_memory(m.vb_mem, None);
                device.destroy_buffer(m.ib, None);
                device.free_memory(m.ib_mem, None);
                device.destroy_buffer(m.morph_buf, None);
                device.free_memory(m.morph_mem, None);
            }
            device.destroy_descriptor_pool(self.morph_descriptor_pool, None);
            device.destroy_descriptor_set_layout(self.morph_descriptor_set_layout, None);
            device.destroy_descriptor_pool(self.tex_descriptor_pool, None);
            device.destroy_image_view(self.white_texture.view, None);
            device.destroy_image(self.white_texture.image, None);
            device.free_memory(self.white_texture.mem, None);
            device.destroy_sampler(self.tex_sampler, None);
            device.destroy_descriptor_set_layout(self.tex_descriptor_set_layout, None);
            for (buf, mem, _) in self.ubo_buffers.drain(..) {
                device.destroy_buffer(buf, None);
                device.free_memory(mem, None);
            }
            for (buf, mem) in self.skin_buffers.drain(..) {
                device.destroy_buffer(buf, None);
                device.free_memory(mem, None);
            }
            for (buf, mem) in self.morph_weight_buffers.drain(..) {
                device.destroy_buffer(buf, None);
                device.free_memory(mem, None);
            }
            device.destroy_pipeline(self.mesh_pipeline, None);
            device.destroy_pipeline_layout(self.mesh_pipeline_layout, None);
            device.destroy_pipeline(self.line_pipeline, None);
            device.destroy_pipeline_layout(self.line_pipeline_layout, None);
            device.destroy_descriptor_pool(self.descriptor_pool, None);
            device.destroy_descriptor_set_layout(self.descriptor_set_layout, None);
            destroy_offscreen_target(device, &self.target);
            device.destroy_render_pass(self.render_pass, None);
        }
    }
}

fn create_offscreen_render_pass(device: &ash::Device) -> Result<vk::RenderPass, RhiError> {
    let attachments = [
        vk::AttachmentDescription::default()
            .format(vk::Format::R8G8B8A8_UNORM)
            .samples(vk::SampleCountFlags::TYPE_1)
            .load_op(vk::AttachmentLoadOp::CLEAR)
            .store_op(vk::AttachmentStoreOp::STORE)
            .stencil_load_op(vk::AttachmentLoadOp::DONT_CARE)
            .stencil_store_op(vk::AttachmentStoreOp::DONT_CARE)
            .initial_layout(vk::ImageLayout::UNDEFINED)
            .final_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL),
        vk::AttachmentDescription::default()
            .format(vk::Format::D32_SFLOAT)
            .samples(vk::SampleCountFlags::TYPE_1)
            .load_op(vk::AttachmentLoadOp::CLEAR)
            .store_op(vk::AttachmentStoreOp::DONT_CARE)
            .stencil_load_op(vk::AttachmentLoadOp::DONT_CARE)
            .stencil_store_op(vk::AttachmentStoreOp::DONT_CARE)
            .initial_layout(vk::ImageLayout::UNDEFINED)
            .final_layout(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL),
    ];

    let color_ref = [vk::AttachmentReference::default()
        .attachment(0)
        .layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)];
    let depth_ref = vk::AttachmentReference::default()
        .attachment(1)
        .layout(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL);

    let subpass = [vk::SubpassDescription::default()
        .pipeline_bind_point(vk::PipelineBindPoint::GRAPHICS)
        .color_attachments(&color_ref)
        .depth_stencil_attachment(&depth_ref)];

    let deps = [
        vk::SubpassDependency::default()
            .src_subpass(vk::SUBPASS_EXTERNAL)
            .dst_subpass(0)
            .src_stage_mask(vk::PipelineStageFlags::FRAGMENT_SHADER)
            .dst_stage_mask(vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT)
            .src_access_mask(vk::AccessFlags::SHADER_READ)
            .dst_access_mask(vk::AccessFlags::COLOR_ATTACHMENT_WRITE),
        vk::SubpassDependency::default()
            .src_subpass(0)
            .dst_subpass(vk::SUBPASS_EXTERNAL)
            .src_stage_mask(vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT)
            .dst_stage_mask(vk::PipelineStageFlags::FRAGMENT_SHADER)
            .src_access_mask(vk::AccessFlags::COLOR_ATTACHMENT_WRITE)
            .dst_access_mask(vk::AccessFlags::SHADER_READ),
    ];

    let info = vk::RenderPassCreateInfo::default()
        .attachments(&attachments)
        .subpasses(&subpass)
        .dependencies(&deps);

    unsafe { device.create_render_pass(&info, None) }
        .map_err(|e| RhiError::Init(format!("scene render_pass: {e}")))
}

fn create_offscreen_target(
    instance: &ash::Instance,
    physical_device: vk::PhysicalDevice,
    device: &ash::Device,
    render_pass: vk::RenderPass,
    extent: vk::Extent2D,
) -> Result<OffscreenTarget, RhiError> {
    let (color_image, color_mem) = create_image(
        instance,
        physical_device,
        device,
        extent,
        vk::Format::R8G8B8A8_UNORM,
        vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::SAMPLED,
    )?;
    let color_view = create_image_view(
        device,
        color_image,
        vk::Format::R8G8B8A8_UNORM,
        vk::ImageAspectFlags::COLOR,
    )?;

    let (depth_image, depth_mem) = create_image(
        instance,
        physical_device,
        device,
        extent,
        vk::Format::D32_SFLOAT,
        vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT,
    )?;
    let depth_view = create_image_view(
        device,
        depth_image,
        vk::Format::D32_SFLOAT,
        vk::ImageAspectFlags::DEPTH,
    )?;

    let attachments = [color_view, depth_view];
    let fb_info = vk::FramebufferCreateInfo::default()
        .render_pass(render_pass)
        .attachments(&attachments)
        .width(extent.width)
        .height(extent.height)
        .layers(1);
    let framebuffer = unsafe { device.create_framebuffer(&fb_info, None) }
        .map_err(|e| RhiError::Init(format!("scene fb: {e}")))?;

    Ok(OffscreenTarget {
        extent,
        color_image,
        color_mem,
        color_view,
        depth_image,
        depth_mem,
        depth_view,
        framebuffer,
    })
}

unsafe fn destroy_offscreen_target(device: &ash::Device, target: &OffscreenTarget) {
    device.destroy_framebuffer(target.framebuffer, None);
    device.destroy_image_view(target.color_view, None);
    device.destroy_image(target.color_image, None);
    device.free_memory(target.color_mem, None);
    device.destroy_image_view(target.depth_view, None);
    device.destroy_image(target.depth_image, None);
    device.free_memory(target.depth_mem, None);
}

fn create_mesh_pipeline(
    device: &ash::Device,
    render_pass: vk::RenderPass,
    dsl: vk::DescriptorSetLayout,
    tex_dsl: vk::DescriptorSetLayout,
    morph_dsl: vk::DescriptorSetLayout,
) -> Result<(vk::PipelineLayout, vk::Pipeline), RhiError> {
    let spirv = compile_wgsl_to_spirv(SCENE_PBR_WGSL, "scene_pbr")?;
    let sm_info = vk::ShaderModuleCreateInfo::default().code(&spirv);
    let shader = unsafe { device.create_shader_module(&sm_info, None) }
        .map_err(|e| RhiError::Init(format!("scene shader: {e}")))?;

    let push_ranges = [vk::PushConstantRange::default()
        .stage_flags(vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT)
        .offset(0)
        .size(size_of::<MeshPush>() as u32)];
    let set_layouts = [dsl, tex_dsl, morph_dsl];
    let layout_info = vk::PipelineLayoutCreateInfo::default()
        .set_layouts(&set_layouts)
        .push_constant_ranges(&push_ranges);
    let layout = unsafe { device.create_pipeline_layout(&layout_info, None) }
        .map_err(|e| RhiError::Init(format!("scene layout: {e}")))?;

    let stages = [
        vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::VERTEX)
            .module(shader)
            .name(c"vs_main"),
        vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::FRAGMENT)
            .module(shader)
            .name(c"fs_main"),
    ];
    let binding_desc = [vk::VertexInputBindingDescription::default()
        .binding(0)
        .stride(size_of::<SceneVertex>() as u32)
        .input_rate(vk::VertexInputRate::VERTEX)];
    let attr_desc = [
        vk::VertexInputAttributeDescription::default()
            .binding(0)
            .location(0)
            .format(vk::Format::R32G32B32_SFLOAT)
            .offset(0),
        vk::VertexInputAttributeDescription::default()
            .binding(0)
            .location(1)
            .format(vk::Format::R32G32B32_SFLOAT)
            .offset(12),
        vk::VertexInputAttributeDescription::default()
            .binding(0)
            .location(2)
            .format(vk::Format::R32G32_SFLOAT)
            .offset(24),
        vk::VertexInputAttributeDescription::default()
            .binding(0)
            .location(3)
            .format(vk::Format::R32G32B32A32_SFLOAT)
            .offset(32),
        vk::VertexInputAttributeDescription::default()
            .binding(0)
            .location(4)
            .format(vk::Format::R16G16B16A16_UINT)
            .offset(48),
        vk::VertexInputAttributeDescription::default()
            .binding(0)
            .location(5)
            .format(vk::Format::R32G32B32A32_SFLOAT)
            .offset(80),
        vk::VertexInputAttributeDescription::default()
            .binding(0)
            .location(6)
            .format(vk::Format::R16G16B16A16_UINT)
            .offset(56),
        vk::VertexInputAttributeDescription::default()
            .binding(0)
            .location(7)
            .format(vk::Format::R32G32B32A32_SFLOAT)
            .offset(96),
        vk::VertexInputAttributeDescription::default()
            .binding(0)
            .location(8)
            .format(vk::Format::R16G16B16A16_UINT)
            .offset(64),
        vk::VertexInputAttributeDescription::default()
            .binding(0)
            .location(9)
            .format(vk::Format::R32G32B32A32_SFLOAT)
            .offset(112),
        vk::VertexInputAttributeDescription::default()
            .binding(0)
            .location(10)
            .format(vk::Format::R16G16B16A16_UINT)
            .offset(72),
        vk::VertexInputAttributeDescription::default()
            .binding(0)
            .location(11)
            .format(vk::Format::R32G32B32A32_SFLOAT)
            .offset(128),
    ];

    let vertex_input = vk::PipelineVertexInputStateCreateInfo::default()
        .vertex_binding_descriptions(&binding_desc)
        .vertex_attribute_descriptions(&attr_desc);
    let input_assembly = vk::PipelineInputAssemblyStateCreateInfo::default()
        .topology(vk::PrimitiveTopology::TRIANGLE_LIST);
    let viewport_state = vk::PipelineViewportStateCreateInfo::default()
        .viewport_count(1)
        .scissor_count(1);
    let rasterizer = vk::PipelineRasterizationStateCreateInfo::default()
        .polygon_mode(vk::PolygonMode::FILL)
        .cull_mode(vk::CullModeFlags::BACK)
        .front_face(vk::FrontFace::CLOCKWISE)
        .line_width(1.0);
    let multisample = vk::PipelineMultisampleStateCreateInfo::default()
        .rasterization_samples(vk::SampleCountFlags::TYPE_1);
    let depth_stencil = vk::PipelineDepthStencilStateCreateInfo::default()
        .depth_test_enable(true)
        .depth_write_enable(true)
        .depth_compare_op(vk::CompareOp::LESS);
    let blend_att = [vk::PipelineColorBlendAttachmentState::default()
        .blend_enable(false)
        .color_write_mask(vk::ColorComponentFlags::RGBA)];
    let color_blend = vk::PipelineColorBlendStateCreateInfo::default().attachments(&blend_att);
    let dyn_states = [vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR];
    let dyn_state = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dyn_states);

    let info = [vk::GraphicsPipelineCreateInfo::default()
        .stages(&stages)
        .vertex_input_state(&vertex_input)
        .input_assembly_state(&input_assembly)
        .viewport_state(&viewport_state)
        .rasterization_state(&rasterizer)
        .multisample_state(&multisample)
        .depth_stencil_state(&depth_stencil)
        .color_blend_state(&color_blend)
        .dynamic_state(&dyn_state)
        .layout(layout)
        .render_pass(render_pass)
        .subpass(0)];

    let pipeline =
        unsafe { device.create_graphics_pipelines(vk::PipelineCache::null(), &info, None) }
            .map_err(|(_, e)| RhiError::Init(format!("scene mesh pipeline: {e}")))?[0];
    unsafe { device.destroy_shader_module(shader, None) };
    Ok((layout, pipeline))
}

fn create_line_pipeline(
    device: &ash::Device,
    render_pass: vk::RenderPass,
    dsl: vk::DescriptorSetLayout,
) -> Result<(vk::PipelineLayout, vk::Pipeline), RhiError> {
    let spirv = compile_wgsl_to_spirv(LINE_WGSL, "scene_lines")?;
    let sm_info = vk::ShaderModuleCreateInfo::default().code(&spirv);
    let shader = unsafe { device.create_shader_module(&sm_info, None) }
        .map_err(|e| RhiError::Init(format!("line shader: {e}")))?;

    let push_ranges = [vk::PushConstantRange::default()
        .stage_flags(vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT)
        .offset(0)
        .size(size_of::<LinePush>() as u32)];
    let set_layouts = [dsl];
    let layout_info = vk::PipelineLayoutCreateInfo::default()
        .set_layouts(&set_layouts)
        .push_constant_ranges(&push_ranges);
    let layout = unsafe { device.create_pipeline_layout(&layout_info, None) }
        .map_err(|e| RhiError::Init(format!("line layout: {e}")))?;

    let stages = [
        vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::VERTEX)
            .module(shader)
            .name(c"vs_main"),
        vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::FRAGMENT)
            .module(shader)
            .name(c"fs_main"),
    ];
    let binding_desc = [vk::VertexInputBindingDescription::default()
        .binding(0)
        .stride(size_of::<LineVertex>() as u32)
        .input_rate(vk::VertexInputRate::VERTEX)];
    let attr_desc = [vk::VertexInputAttributeDescription::default()
        .binding(0)
        .location(0)
        .format(vk::Format::R32G32B32_SFLOAT)
        .offset(0)];

    let vertex_input = vk::PipelineVertexInputStateCreateInfo::default()
        .vertex_binding_descriptions(&binding_desc)
        .vertex_attribute_descriptions(&attr_desc);
    let input_assembly = vk::PipelineInputAssemblyStateCreateInfo::default()
        .topology(vk::PrimitiveTopology::LINE_LIST);
    let viewport_state = vk::PipelineViewportStateCreateInfo::default()
        .viewport_count(1)
        .scissor_count(1);
    let rasterizer = vk::PipelineRasterizationStateCreateInfo::default()
        .polygon_mode(vk::PolygonMode::LINE)
        .cull_mode(vk::CullModeFlags::NONE)
        .line_width(1.0);
    let multisample = vk::PipelineMultisampleStateCreateInfo::default()
        .rasterization_samples(vk::SampleCountFlags::TYPE_1);
    let depth_stencil = vk::PipelineDepthStencilStateCreateInfo::default()
        .depth_test_enable(true)
        .depth_write_enable(false)
        .depth_compare_op(vk::CompareOp::LESS_OR_EQUAL);
    let blend_att = [vk::PipelineColorBlendAttachmentState::default()
        .blend_enable(false)
        .color_write_mask(vk::ColorComponentFlags::RGBA)];
    let color_blend = vk::PipelineColorBlendStateCreateInfo::default().attachments(&blend_att);
    let dyn_states = [vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR];
    let dyn_state = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dyn_states);

    let info = [vk::GraphicsPipelineCreateInfo::default()
        .stages(&stages)
        .vertex_input_state(&vertex_input)
        .input_assembly_state(&input_assembly)
        .viewport_state(&viewport_state)
        .rasterization_state(&rasterizer)
        .multisample_state(&multisample)
        .depth_stencil_state(&depth_stencil)
        .color_blend_state(&color_blend)
        .dynamic_state(&dyn_state)
        .layout(layout)
        .render_pass(render_pass)
        .subpass(0)];

    let pipeline =
        unsafe { device.create_graphics_pipelines(vk::PipelineCache::null(), &info, None) }
            .map_err(|(_, e)| RhiError::Init(format!("line pipeline: {e}")))?[0];
    unsafe { device.destroy_shader_module(shader, None) };
    Ok((layout, pipeline))
}

fn build_grid_vb(
    instance: &ash::Instance,
    physical_device: vk::PhysicalDevice,
    device: &ash::Device,
) -> Result<(vk::Buffer, vk::DeviceMemory, u32), RhiError> {
    let mut verts = Vec::new();
    let half = 20i32;
    let ext = half as f32;
    for i in -half..=half {
        let p = i as f32;
        verts.push(LineVertex {
            pos: [p, 0.0, -ext],
        });
        verts.push(LineVertex { pos: [p, 0.0, ext] });
        verts.push(LineVertex {
            pos: [-ext, 0.0, p],
        });
        verts.push(LineVertex { pos: [ext, 0.0, p] });
    }
    let (buf, mem) = create_host_buffer_with_data(
        instance,
        physical_device,
        device,
        bytemuck::cast_slice(&verts),
        vk::BufferUsageFlags::VERTEX_BUFFER,
    )?;
    Ok((buf, mem, verts.len() as u32))
}

fn build_unit_box_lines_vb(
    instance: &ash::Instance,
    physical_device: vk::PhysicalDevice,
    device: &ash::Device,
) -> Result<(vk::Buffer, vk::DeviceMemory, u32), RhiError> {
    let p = [
        [-0.5, -0.5, -0.5],
        [0.5, -0.5, -0.5],
        [0.5, 0.5, -0.5],
        [-0.5, 0.5, -0.5],
        [-0.5, -0.5, 0.5],
        [0.5, -0.5, 0.5],
        [0.5, 0.5, 0.5],
        [-0.5, 0.5, 0.5],
    ];
    let edges = [
        (0, 1),
        (1, 2),
        (2, 3),
        (3, 0),
        (4, 5),
        (5, 6),
        (6, 7),
        (7, 4),
        (0, 4),
        (1, 5),
        (2, 6),
        (3, 7),
    ];
    let mut verts = Vec::with_capacity(24);
    for (a, b) in edges {
        verts.push(LineVertex { pos: p[a] });
        verts.push(LineVertex { pos: p[b] });
    }
    let (buf, mem) = create_host_buffer_with_data(
        instance,
        physical_device,
        device,
        bytemuck::cast_slice(&verts),
        vk::BufferUsageFlags::VERTEX_BUFFER,
    )?;
    Ok((buf, mem, verts.len() as u32))
}

fn create_image(
    instance: &ash::Instance,
    physical_device: vk::PhysicalDevice,
    device: &ash::Device,
    extent: vk::Extent2D,
    format: vk::Format,
    usage: vk::ImageUsageFlags,
) -> Result<(vk::Image, vk::DeviceMemory), RhiError> {
    let info = vk::ImageCreateInfo::default()
        .image_type(vk::ImageType::TYPE_2D)
        .format(format)
        .extent(vk::Extent3D {
            width: extent.width,
            height: extent.height,
            depth: 1,
        })
        .mip_levels(1)
        .array_layers(1)
        .samples(vk::SampleCountFlags::TYPE_1)
        .tiling(vk::ImageTiling::OPTIMAL)
        .usage(usage)
        .initial_layout(vk::ImageLayout::UNDEFINED);
    let image = unsafe { device.create_image(&info, None) }
        .map_err(|e| RhiError::Init(format!("create_image offscreen: {e}")))?;
    let req = unsafe { device.get_image_memory_requirements(image) };
    let mem_idx = find_memory_type(
        instance,
        physical_device,
        req.memory_type_bits,
        vk::MemoryPropertyFlags::DEVICE_LOCAL,
    )?;
    let alloc = vk::MemoryAllocateInfo::default()
        .allocation_size(req.size)
        .memory_type_index(mem_idx);
    let mem = unsafe { device.allocate_memory(&alloc, None) }
        .map_err(|e| RhiError::Init(format!("alloc offscreen: {e}")))?;
    unsafe { device.bind_image_memory(image, mem, 0) }
        .map_err(|e| RhiError::Init(format!("bind offscreen: {e}")))?;
    Ok((image, mem))
}

fn create_image_view(
    device: &ash::Device,
    image: vk::Image,
    format: vk::Format,
    aspect: vk::ImageAspectFlags,
) -> Result<vk::ImageView, RhiError> {
    let info = vk::ImageViewCreateInfo::default()
        .image(image)
        .view_type(vk::ImageViewType::TYPE_2D)
        .format(format)
        .subresource_range(vk::ImageSubresourceRange {
            aspect_mask: aspect,
            base_mip_level: 0,
            level_count: 1,
            base_array_layer: 0,
            layer_count: 1,
        });
    unsafe { device.create_image_view(&info, None) }
        .map_err(|e| RhiError::Init(format!("create_image_view offscreen: {e}")))
}

fn create_host_buffer_with_data(
    instance: &ash::Instance,
    physical_device: vk::PhysicalDevice,
    device: &ash::Device,
    data: &[u8],
    usage: vk::BufferUsageFlags,
) -> Result<(vk::Buffer, vk::DeviceMemory), RhiError> {
    let (buf, mem) = create_buffer(
        instance,
        physical_device,
        device,
        data.len() as vk::DeviceSize,
        usage,
        vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
    )?;
    unsafe {
        let ptr = match device.map_memory(
            mem,
            0,
            data.len() as vk::DeviceSize,
            vk::MemoryMapFlags::empty(),
        ) {
            Ok(ptr) => ptr,
            Err(e) => {
                device.destroy_buffer(buf, None);
                device.free_memory(mem, None);
                return Err(RhiError::Init(format!("map buffer: {e}")));
            }
        };
        std::ptr::copy_nonoverlapping(data.as_ptr(), ptr as *mut u8, data.len());
        device.unmap_memory(mem);
    }
    Ok((buf, mem))
}

fn create_buffer(
    instance: &ash::Instance,
    physical_device: vk::PhysicalDevice,
    device: &ash::Device,
    size: vk::DeviceSize,
    usage: vk::BufferUsageFlags,
    props: vk::MemoryPropertyFlags,
) -> Result<(vk::Buffer, vk::DeviceMemory), RhiError> {
    let info = vk::BufferCreateInfo::default()
        .size(size.max(16))
        .usage(usage)
        .sharing_mode(vk::SharingMode::EXCLUSIVE);
    let buffer = unsafe { device.create_buffer(&info, None) }
        .map_err(|e| RhiError::Init(format!("create_buffer: {e}")))?;
    let req = unsafe { device.get_buffer_memory_requirements(buffer) };
    let mem_idx = find_memory_type(instance, physical_device, req.memory_type_bits, props)?;
    let alloc = vk::MemoryAllocateInfo::default()
        .allocation_size(req.size)
        .memory_type_index(mem_idx);
    let mem = unsafe { device.allocate_memory(&alloc, None) }
        .map_err(|e| RhiError::Init(format!("alloc buffer: {e}")))?;
    unsafe { device.bind_buffer_memory(buffer, mem, 0) }
        .map_err(|e| RhiError::Init(format!("bind buffer: {e}")))?;
    Ok((buffer, mem))
}

fn create_gpu_texture(
    instance: &ash::Instance,
    physical_device: vk::PhysicalDevice,
    device: &ash::Device,
    command_pool: vk::CommandPool,
    queue: vk::Queue,
    pool: vk::DescriptorPool,
    dsl: vk::DescriptorSetLayout,
    sampler: vk::Sampler,
    width: u32,
    height: u32,
    rgba8: &[u8],
) -> Result<GpuTexture, RhiError> {
    let extent = vk::Extent2D { width, height };
    let (image, mem) = create_image(
        instance,
        physical_device,
        device,
        extent,
        vk::Format::R8G8B8A8_SRGB,
        vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST,
    )?;

    let (staging_buf, staging_mem) = create_host_buffer_with_data(
        instance,
        physical_device,
        device,
        rgba8,
        vk::BufferUsageFlags::TRANSFER_SRC,
    )?;

    let alloc_info = vk::CommandBufferAllocateInfo::default()
        .level(vk::CommandBufferLevel::PRIMARY)
        .command_pool(command_pool)
        .command_buffer_count(1);
    let cmd = unsafe { device.allocate_command_buffers(&alloc_info) }
        .map_err(|e| RhiError::Init(format!("alloc tex cmd: {e}")))?[0];
    let begin_info =
        vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
    unsafe {
        device
            .begin_command_buffer(cmd, &begin_info)
            .map_err(|e| RhiError::Init(format!("begin tex cmd: {e}")))?;
        let to_dst = vk::ImageMemoryBarrier::default()
            .old_layout(vk::ImageLayout::UNDEFINED)
            .new_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .image(image)
            .subresource_range(vk::ImageSubresourceRange {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                base_mip_level: 0,
                level_count: 1,
                base_array_layer: 0,
                layer_count: 1,
            })
            .src_access_mask(vk::AccessFlags::empty())
            .dst_access_mask(vk::AccessFlags::TRANSFER_WRITE);
        device.cmd_pipeline_barrier(
            cmd,
            vk::PipelineStageFlags::TOP_OF_PIPE,
            vk::PipelineStageFlags::TRANSFER,
            vk::DependencyFlags::empty(),
            &[],
            &[],
            &[to_dst],
        );
        let region = vk::BufferImageCopy::default()
            .image_subresource(vk::ImageSubresourceLayers {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                mip_level: 0,
                base_array_layer: 0,
                layer_count: 1,
            })
            .image_extent(vk::Extent3D {
                width,
                height,
                depth: 1,
            });
        device.cmd_copy_buffer_to_image(
            cmd,
            staging_buf,
            image,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            &[region],
        );
        let to_shader = vk::ImageMemoryBarrier::default()
            .old_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
            .new_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .image(image)
            .subresource_range(vk::ImageSubresourceRange {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                base_mip_level: 0,
                level_count: 1,
                base_array_layer: 0,
                layer_count: 1,
            })
            .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
            .dst_access_mask(vk::AccessFlags::SHADER_READ);
        device.cmd_pipeline_barrier(
            cmd,
            vk::PipelineStageFlags::TRANSFER,
            vk::PipelineStageFlags::FRAGMENT_SHADER,
            vk::DependencyFlags::empty(),
            &[],
            &[],
            &[to_shader],
        );
        device
            .end_command_buffer(cmd)
            .map_err(|e| RhiError::Init(format!("end tex cmd: {e}")))?;
        let cmds = [cmd];
        let submit = [vk::SubmitInfo::default().command_buffers(&cmds)];
        device
            .queue_submit(queue, &submit, vk::Fence::null())
            .map_err(|e| RhiError::Init(format!("submit tex cmd: {e}")))?;
        device
            .queue_wait_idle(queue)
            .map_err(|e| RhiError::Init(format!("wait tex cmd: {e}")))?;
        device.free_command_buffers(command_pool, &[cmd]);
        device.destroy_buffer(staging_buf, None);
        device.free_memory(staging_mem, None);
    }

    let view = create_image_view(
        device,
        image,
        vk::Format::R8G8B8A8_SRGB,
        vk::ImageAspectFlags::COLOR,
    )?;

    let set_layouts = [dsl];
    let alloc_ds = vk::DescriptorSetAllocateInfo::default()
        .descriptor_pool(pool)
        .set_layouts(&set_layouts);
    let ds = unsafe { device.allocate_descriptor_sets(&alloc_ds) }
        .map_err(|e| RhiError::Init(format!("alloc tex ds: {e}")))?[0];

    let img_info = [vk::DescriptorImageInfo::default()
        .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
        .image_view(view)];
    let samp_info = [vk::DescriptorImageInfo::default().sampler(sampler)];
    let writes = [
        vk::WriteDescriptorSet::default()
            .dst_set(ds)
            .dst_binding(0)
            .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
            .image_info(&img_info),
        vk::WriteDescriptorSet::default()
            .dst_set(ds)
            .dst_binding(1)
            .descriptor_type(vk::DescriptorType::SAMPLER)
            .image_info(&samp_info),
    ];
    unsafe { device.update_descriptor_sets(&writes, &[]) };

    Ok(GpuTexture {
        image,
        mem,
        view,
        ds,
    })
}

fn create_storage_descriptor_set(
    device: &ash::Device,
    pool: vk::DescriptorPool,
    layout: vk::DescriptorSetLayout,
    buffer: vk::Buffer,
    range: vk::DeviceSize,
) -> Result<vk::DescriptorSet, RhiError> {
    let set_layouts = [layout];
    let alloc_ds = vk::DescriptorSetAllocateInfo::default()
        .descriptor_pool(pool)
        .set_layouts(&set_layouts);
    let ds = unsafe { device.allocate_descriptor_sets(&alloc_ds) }
        .map_err(|e| RhiError::Init(format!("scene storage ds: {e}")))?[0];
    let info = [vk::DescriptorBufferInfo::default()
        .buffer(buffer)
        .offset(0)
        .range(range)];
    let writes = [vk::WriteDescriptorSet::default()
        .dst_set(ds)
        .dst_binding(0)
        .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
        .buffer_info(&info)];
    unsafe { device.update_descriptor_sets(&writes, &[]) };
    Ok(ds)
}

fn find_memory_type(
    instance: &ash::Instance,
    physical_device: vk::PhysicalDevice,
    type_filter: u32,
    properties: vk::MemoryPropertyFlags,
) -> Result<u32, RhiError> {
    let mem_props = unsafe { instance.get_physical_device_memory_properties(physical_device) };
    for i in 0..mem_props.memory_type_count {
        if (type_filter & (1 << i)) != 0
            && mem_props.memory_types[i as usize]
                .property_flags
                .contains(properties)
        {
            return Ok(i);
        }
    }
    Err(RhiError::Init("No suitable Vulkan memory type".to_string()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scene_shaders_compile_with_skinning() {
        compile_wgsl_to_spirv(SCENE_PBR_WGSL, "scene_pbr").unwrap();
        compile_wgsl_to_spirv(LINE_WGSL, "scene_lines").unwrap();
    }
}
