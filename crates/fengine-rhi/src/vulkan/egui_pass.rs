use std::collections::HashMap;
use std::mem::size_of;

use ash::vk;

use crate::shader::compile_wgsl_to_spirv;
use crate::{RhiError, UiFrameDrawData, UiTextureUpdate, UiVertex};

const EGUI_WGSL: &str = r#"
struct PushConstants {
    screen_size: vec2<f32>,
};

var<push_constant> pc: PushConstants;

@group(0) @binding(0)
var u_texture: texture_2d<f32>;
@group(0) @binding(1)
var u_sampler: sampler;

struct VsIn {
    @location(0) pos: vec2<f32>,
    @location(1) uv: vec2<f32>,
    @location(2) color: vec4<f32>,
};

struct VsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) color: vec4<f32>,
};

@vertex
fn vs_main(in: VsIn) -> VsOut {
    var out: VsOut;
    let ndc = vec2<f32>(
        2.0 * in.pos.x / pc.screen_size.x - 1.0,
        2.0 * in.pos.y / pc.screen_size.y - 1.0
    );
    out.clip_pos = vec4<f32>(ndc, 0.0, 1.0);
    out.uv = in.uv;
    out.color = in.color;
    return out;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let tex = textureSample(u_texture, u_sampler, in.uv);
    return in.color * tex;
}
"#;

struct GpuTexture {
    image: vk::Image,
    memory: vk::DeviceMemory,
    view: vk::ImageView,
    descriptor_set: vk::DescriptorSet,
    size: [u32; 2],
    rgba8: Vec<u8>,
}

struct GpuBuffer {
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    size: vk::DeviceSize,
}

pub struct EguiVulkanPass {
    descriptor_set_layout: vk::DescriptorSetLayout,
    descriptor_pool: vk::DescriptorPool,
    pipeline_layout: vk::PipelineLayout,
    pipeline: vk::Pipeline,
    sampler: vk::Sampler,
    textures: HashMap<u64, GpuTexture>,
    vertex_buffers: Vec<Option<GpuBuffer>>,
    index_buffers: Vec<Option<GpuBuffer>>,
}

impl EguiVulkanPass {
    pub fn new(
        instance: &ash::Instance,
        physical_device: vk::PhysicalDevice,
        device: &ash::Device,
        render_pass: vk::RenderPass,
        frames_in_flight: usize,
    ) -> Result<Self, RhiError> {
        let _ = (instance, physical_device);

        let spirv = compile_wgsl_to_spirv(EGUI_WGSL, "egui")?;
        let shader_info = vk::ShaderModuleCreateInfo::default().code(&spirv);
        let shader_module = unsafe { device.create_shader_module(&shader_info, None) }
            .map_err(|e| RhiError::Init(format!("create_shader_module: {e}")))?;

        let bindings = [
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
        let dsl_info = vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings);
        let descriptor_set_layout = unsafe { device.create_descriptor_set_layout(&dsl_info, None) }
            .map_err(|e| RhiError::Init(format!("create_descriptor_set_layout: {e}")))?;

        let pool_sizes = [
            vk::DescriptorPoolSize {
                ty: vk::DescriptorType::SAMPLED_IMAGE,
                descriptor_count: 64,
            },
            vk::DescriptorPoolSize {
                ty: vk::DescriptorType::SAMPLER,
                descriptor_count: 64,
            },
        ];
        let pool_info = vk::DescriptorPoolCreateInfo::default()
            .flags(vk::DescriptorPoolCreateFlags::FREE_DESCRIPTOR_SET)
            .max_sets(64)
            .pool_sizes(&pool_sizes);
        let descriptor_pool = unsafe { device.create_descriptor_pool(&pool_info, None) }
            .map_err(|e| RhiError::Init(format!("create_descriptor_pool: {e}")))?;

        let push_range = vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::VERTEX)
            .offset(0)
            .size(size_of::<[f32; 2]>() as u32);

        let set_layouts = [descriptor_set_layout];
        let push_ranges = [push_range];
        let layout_info = vk::PipelineLayoutCreateInfo::default()
            .set_layouts(&set_layouts)
            .push_constant_ranges(&push_ranges);
        let pipeline_layout = unsafe { device.create_pipeline_layout(&layout_info, None) }
            .map_err(|e| RhiError::Init(format!("create_pipeline_layout: {e}")))?;

        let vs_entry = c"vs_main";
        let fs_entry = c"fs_main";
        let stages = [
            vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::VERTEX)
                .module(shader_module)
                .name(vs_entry),
            vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::FRAGMENT)
                .module(shader_module)
                .name(fs_entry),
        ];

        let binding_desc = [vk::VertexInputBindingDescription::default()
            .binding(0)
            .stride(size_of::<UiVertex>() as u32)
            .input_rate(vk::VertexInputRate::VERTEX)];

        let attr_desc = [
            vk::VertexInputAttributeDescription::default()
                .binding(0)
                .location(0)
                .format(vk::Format::R32G32_SFLOAT)
                .offset(0),
            vk::VertexInputAttributeDescription::default()
                .binding(0)
                .location(1)
                .format(vk::Format::R32G32_SFLOAT)
                .offset(8),
            vk::VertexInputAttributeDescription::default()
                .binding(0)
                .location(2)
                .format(vk::Format::R8G8B8A8_UNORM)
                .offset(16),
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
            .cull_mode(vk::CullModeFlags::NONE)
            .front_face(vk::FrontFace::COUNTER_CLOCKWISE)
            .line_width(1.0);

        let multisample = vk::PipelineMultisampleStateCreateInfo::default()
            .rasterization_samples(vk::SampleCountFlags::TYPE_1);

        let blend_attachment = [vk::PipelineColorBlendAttachmentState::default()
            .blend_enable(true)
            .src_color_blend_factor(vk::BlendFactor::ONE)
            .dst_color_blend_factor(vk::BlendFactor::ONE_MINUS_SRC_ALPHA)
            .color_blend_op(vk::BlendOp::ADD)
            .src_alpha_blend_factor(vk::BlendFactor::ONE_MINUS_DST_ALPHA)
            .dst_alpha_blend_factor(vk::BlendFactor::ONE)
            .alpha_blend_op(vk::BlendOp::ADD)
            .color_write_mask(vk::ColorComponentFlags::RGBA)];
        let color_blend =
            vk::PipelineColorBlendStateCreateInfo::default().attachments(&blend_attachment);

        let dynamic_states = [vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR];
        let dynamic_state =
            vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dynamic_states);

        let pipeline_info = [vk::GraphicsPipelineCreateInfo::default()
            .stages(&stages)
            .vertex_input_state(&vertex_input)
            .input_assembly_state(&input_assembly)
            .viewport_state(&viewport_state)
            .rasterization_state(&rasterizer)
            .multisample_state(&multisample)
            .color_blend_state(&color_blend)
            .dynamic_state(&dynamic_state)
            .layout(pipeline_layout)
            .render_pass(render_pass)
            .subpass(0)];

        let pipeline = unsafe {
            device.create_graphics_pipelines(vk::PipelineCache::null(), &pipeline_info, None)
        }
        .map_err(|(_, e)| RhiError::Init(format!("create_graphics_pipelines: {e}")))?[0];

        unsafe {
            device.destroy_shader_module(shader_module, None);
        }

        let sampler_info = vk::SamplerCreateInfo::default()
            .mag_filter(vk::Filter::LINEAR)
            .min_filter(vk::Filter::LINEAR)
            .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_EDGE)
            .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE)
            .address_mode_w(vk::SamplerAddressMode::CLAMP_TO_EDGE);
        let sampler = unsafe { device.create_sampler(&sampler_info, None) }
            .map_err(|e| RhiError::Init(format!("create_sampler: {e}")))?;

        Ok(Self {
            descriptor_set_layout,
            descriptor_pool,
            pipeline_layout,
            pipeline,
            sampler,
            textures: HashMap::new(),
            vertex_buffers: (0..frames_in_flight).map(|_| None).collect(),
            index_buffers: (0..frames_in_flight).map(|_| None).collect(),
        })
    }

    pub fn update_textures(
        &mut self,
        instance: &ash::Instance,
        physical_device: vk::PhysicalDevice,
        device: &ash::Device,
        command_pool: vk::CommandPool,
        queue: vk::Queue,
        updates: &[UiTextureUpdate],
        frees: &[u64],
    ) -> Result<(), RhiError> {
        // Validate the byte ranges before freeing any existing textures. Texture data comes
        // from UI integrations and is later consumed by Vulkan copy commands.
        for update in updates {
            let expected = rgba8_len(update.size).ok_or_else(|| {
                RhiError::InvalidInput(format!("texture {} dimensions overflow", update.id))
            })?;
            if update.size[0] == 0 || update.size[1] == 0 || update.rgba8.len() != expected {
                return Err(RhiError::InvalidInput(format!(
                    "texture {} has dimensions {:?} but {} RGBA bytes (expected {})",
                    update.id,
                    update.size,
                    update.rgba8.len(),
                    expected
                )));
            }
        }
        if !frees.is_empty() || updates.iter().any(|u| self.textures.contains_key(&u.id)) {
            unsafe {
                device
                    .device_wait_idle()
                    .map_err(|e| RhiError::Surface(format!("device_wait_idle: {e}")))?;
            }
        }
        for tex_id in frees {
            if let Some(tex) = self.textures.remove(tex_id) {
                unsafe {
                    let _ =
                        device.free_descriptor_sets(self.descriptor_pool, &[tex.descriptor_set]);
                    if tex.image != vk::Image::null() {
                        device.destroy_image_view(tex.view, None);
                        device.destroy_image(tex.image, None);
                        device.free_memory(tex.memory, None);
                    }
                }
            }
        }

        for upd in updates {
            self.apply_texture_update(instance, physical_device, device, command_pool, queue, upd)?;
        }
        Ok(())
    }

    /// Registers or updates an external `vk::ImageView` (e.g., offscreen 3D viewport) for `egui` sampling.
    pub fn register_external_image(
        &mut self,
        device: &ash::Device,
        id: u64,
        view: vk::ImageView,
        size: [u32; 2],
    ) -> Result<(), RhiError> {
        if view == vk::ImageView::null() || size[0] == 0 || size[1] == 0 {
            return Err(RhiError::InvalidInput(
                "external texture view and dimensions must be non-zero".into(),
            ));
        }
        if self.textures.contains_key(&id) {
            unsafe {
                device
                    .device_wait_idle()
                    .map_err(|e| RhiError::Surface(format!("device_wait_idle: {e}")))?;
            }
        }
        if let Some(old) = self.textures.remove(&id) {
            unsafe {
                let _ = device.free_descriptor_sets(self.descriptor_pool, &[old.descriptor_set]);
                // External images are owned by the caller, only free descriptor_set if image is null.
                if old.image != vk::Image::null() {
                    device.destroy_image_view(old.view, None);
                    device.destroy_image(old.image, None);
                    device.free_memory(old.memory, None);
                }
            }
        }

        let set_layouts = [self.descriptor_set_layout];
        let alloc_ds = vk::DescriptorSetAllocateInfo::default()
            .descriptor_pool(self.descriptor_pool)
            .set_layouts(&set_layouts);
        let descriptor_set = unsafe { device.allocate_descriptor_sets(&alloc_ds) }
            .map_err(|e| RhiError::Init(format!("allocate_descriptor_sets external: {e}")))?[0];

        let img_info = [vk::DescriptorImageInfo::default()
            .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
            .image_view(view)];
        let samp_info = [vk::DescriptorImageInfo::default().sampler(self.sampler)];
        let writes = [
            vk::WriteDescriptorSet::default()
                .dst_set(descriptor_set)
                .dst_binding(0)
                .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                .image_info(&img_info),
            vk::WriteDescriptorSet::default()
                .dst_set(descriptor_set)
                .dst_binding(1)
                .descriptor_type(vk::DescriptorType::SAMPLER)
                .image_info(&samp_info),
        ];
        unsafe { device.update_descriptor_sets(&writes, &[]) };

        self.textures.insert(
            id,
            GpuTexture {
                image: vk::Image::null(),
                memory: vk::DeviceMemory::null(),
                view,
                descriptor_set,
                size,
                rgba8: Vec::new(),
            },
        );
        Ok(())
    }

    fn apply_texture_update(
        &mut self,
        instance: &ash::Instance,
        physical_device: vk::PhysicalDevice,
        device: &ash::Device,
        command_pool: vk::CommandPool,
        queue: vk::Queue,
        upd: &UiTextureUpdate,
    ) -> Result<(), RhiError> {
        let mut new_rgba: Vec<u8>;
        let target_size: [u32; 2];

        if let Some(pos) = upd.pos {
            if let Some(existing) = self.textures.get(&upd.id) {
                let expected = rgba8_len(existing.size).ok_or_else(|| {
                    RhiError::InvalidInput(format!("texture {} dimensions overflow", upd.id))
                })?;
                if existing.image == vk::Image::null() || existing.rgba8.len() != expected {
                    return Err(RhiError::InvalidInput(format!(
                        "texture {} cannot receive a partial update",
                        upd.id
                    )));
                }
                target_size = existing.size;
                new_rgba = existing.rgba8.clone();
                let [ox, oy] = pos;
                let [pw, ph] = upd.size;
                let right = ox.checked_add(pw).ok_or_else(|| {
                    RhiError::InvalidInput(format!("texture {} update x range overflows", upd.id))
                })?;
                let bottom = oy.checked_add(ph).ok_or_else(|| {
                    RhiError::InvalidInput(format!("texture {} update y range overflows", upd.id))
                })?;
                if right > target_size[0] || bottom > target_size[1] {
                    return Err(RhiError::InvalidInput(format!(
                        "texture {} partial update {:?}+{:?} exceeds {:?}",
                        upd.id, pos, upd.size, target_size
                    )));
                }
                let full_w = target_size[0];
                for y in 0..ph {
                    for x in 0..pw {
                        let dst_idx = ((oy as usize + y as usize) * full_w as usize
                            + ox as usize
                            + x as usize)
                            * 4;
                        let src_idx = (y as usize * pw as usize + x as usize) * 4;
                        new_rgba[dst_idx..dst_idx + 4]
                            .copy_from_slice(&upd.rgba8[src_idx..src_idx + 4]);
                    }
                }
            } else {
                return Ok(());
            }
        } else {
            target_size = upd.size;
            new_rgba = upd.rgba8.clone();
        }

        if let Some(old) = self.textures.remove(&upd.id) {
            unsafe {
                let _ = device.free_descriptor_sets(self.descriptor_pool, &[old.descriptor_set]);
                if old.image != vk::Image::null() {
                    device.destroy_image_view(old.view, None);
                    device.destroy_image(old.image, None);
                    device.free_memory(old.memory, None);
                }
            }
        }

        let [w, h] = target_size;
        if w == 0 || h == 0 {
            return Err(RhiError::InvalidInput(format!(
                "texture {} has zero dimensions",
                upd.id
            )));
        }

        let image_info = vk::ImageCreateInfo::default()
            .image_type(vk::ImageType::TYPE_2D)
            .format(vk::Format::R8G8B8A8_SRGB)
            .extent(vk::Extent3D {
                width: w,
                height: h,
                depth: 1,
            })
            .mip_levels(1)
            .array_layers(1)
            .samples(vk::SampleCountFlags::TYPE_1)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST)
            .initial_layout(vk::ImageLayout::UNDEFINED);

        let image = unsafe { device.create_image(&image_info, None) }
            .map_err(|e| RhiError::Init(format!("create_image: {e}")))?;
        let req = unsafe { device.get_image_memory_requirements(image) };
        let mem_idx = match find_memory_type(
            instance,
            physical_device,
            req.memory_type_bits,
            vk::MemoryPropertyFlags::DEVICE_LOCAL,
        ) {
            Ok(idx) => idx,
            Err(err) => {
                unsafe { device.destroy_image(image, None) };
                return Err(err);
            }
        };
        let alloc_info = vk::MemoryAllocateInfo::default()
            .allocation_size(req.size)
            .memory_type_index(mem_idx);
        let memory = match unsafe { device.allocate_memory(&alloc_info, None) } {
            Ok(memory) => memory,
            Err(e) => {
                unsafe { device.destroy_image(image, None) };
                return Err(RhiError::Init(format!("allocate_memory image: {e}")));
            }
        };
        if let Err(e) = unsafe { device.bind_image_memory(image, memory, 0) } {
            unsafe {
                device.free_memory(memory, None);
                device.destroy_image(image, None);
            }
            return Err(RhiError::Init(format!("bind_image_memory: {e}")));
        }

        // Upload via staging buffer
        let staging = match create_buffer(
            instance,
            physical_device,
            device,
            new_rgba.len() as vk::DeviceSize,
            vk::BufferUsageFlags::TRANSFER_SRC,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
        ) {
            Ok(staging) => staging,
            Err(err) => {
                unsafe {
                    device.destroy_image(image, None);
                    device.free_memory(memory, None);
                }
                return Err(err);
            }
        };
        unsafe {
            let ptr = match device.map_memory(
                staging.memory,
                0,
                staging.size,
                vk::MemoryMapFlags::empty(),
            ) {
                Ok(ptr) => ptr,
                Err(e) => {
                    device.destroy_buffer(staging.buffer, None);
                    device.free_memory(staging.memory, None);
                    device.destroy_image(image, None);
                    device.free_memory(memory, None);
                    return Err(RhiError::Init(format!("map_memory staging: {e}")));
                }
            };
            std::ptr::copy_nonoverlapping(new_rgba.as_ptr(), ptr as *mut u8, new_rgba.len());
            device.unmap_memory(staging.memory);
        }

        if let Err(err) =
            upload_image_data(device, command_pool, queue, staging.buffer, image, w, h)
        {
            unsafe {
                device.destroy_buffer(staging.buffer, None);
                device.free_memory(staging.memory, None);
                device.destroy_image(image, None);
                device.free_memory(memory, None);
            }
            return Err(err);
        }

        unsafe {
            device.destroy_buffer(staging.buffer, None);
            device.free_memory(staging.memory, None);
        }

        let view_info = vk::ImageViewCreateInfo::default()
            .image(image)
            .view_type(vk::ImageViewType::TYPE_2D)
            .format(vk::Format::R8G8B8A8_SRGB)
            .subresource_range(vk::ImageSubresourceRange {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                base_mip_level: 0,
                level_count: 1,
                base_array_layer: 0,
                layer_count: 1,
            });
        let view = match unsafe { device.create_image_view(&view_info, None) } {
            Ok(view) => view,
            Err(e) => {
                unsafe {
                    device.destroy_image(image, None);
                    device.free_memory(memory, None);
                }
                return Err(RhiError::Init(format!("create_image_view: {e}")));
            }
        };

        let set_layouts = [self.descriptor_set_layout];
        let alloc_ds = vk::DescriptorSetAllocateInfo::default()
            .descriptor_pool(self.descriptor_pool)
            .set_layouts(&set_layouts);
        let descriptor_set = match unsafe { device.allocate_descriptor_sets(&alloc_ds) } {
            Ok(sets) => sets[0],
            Err(e) => {
                unsafe {
                    device.destroy_image_view(view, None);
                    device.destroy_image(image, None);
                    device.free_memory(memory, None);
                }
                return Err(RhiError::Init(format!("allocate_descriptor_sets: {e}")));
            }
        };

        let img_info = [vk::DescriptorImageInfo::default()
            .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
            .image_view(view)];
        let samp_info = [vk::DescriptorImageInfo::default().sampler(self.sampler)];
        let writes = [
            vk::WriteDescriptorSet::default()
                .dst_set(descriptor_set)
                .dst_binding(0)
                .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                .image_info(&img_info),
            vk::WriteDescriptorSet::default()
                .dst_set(descriptor_set)
                .dst_binding(1)
                .descriptor_type(vk::DescriptorType::SAMPLER)
                .image_info(&samp_info),
        ];
        unsafe { device.update_descriptor_sets(&writes, &[]) };

        self.textures.insert(
            upd.id,
            GpuTexture {
                image,
                memory,
                view,
                descriptor_set,
                size: target_size,
                rgba8: new_rgba,
            },
        );
        Ok(())
    }

    pub fn record_commands(
        &mut self,
        instance: &ash::Instance,
        physical_device: vk::PhysicalDevice,
        device: &ash::Device,
        cmd: vk::CommandBuffer,
        frame_idx: usize,
        extent: vk::Extent2D,
        ui: &UiFrameDrawData,
    ) -> Result<(), RhiError> {
        self.validate_draw_data(frame_idx, ui)?;
        if ui.meshes.is_empty() {
            return Ok(());
        }

        let mut all_vertices: Vec<UiVertex> = Vec::new();
        let mut all_indices: Vec<u32> = Vec::new();
        for mesh in &ui.meshes {
            all_vertices.extend_from_slice(&mesh.vertices);
            all_indices.extend_from_slice(&mesh.indices);
        }
        if all_vertices.is_empty() || all_indices.is_empty() {
            return Ok(());
        }

        let v_bytes = all_vertices
            .len()
            .checked_mul(size_of::<UiVertex>())
            .ok_or_else(|| RhiError::InvalidInput("UI vertex buffer size overflow".into()))?
            as vk::DeviceSize;
        let i_bytes = all_indices
            .len()
            .checked_mul(size_of::<u32>())
            .ok_or_else(|| RhiError::InvalidInput("UI index buffer size overflow".into()))?
            as vk::DeviceSize;

        ensure_host_buffer(
            instance,
            physical_device,
            device,
            &mut self.vertex_buffers[frame_idx],
            v_bytes,
            vk::BufferUsageFlags::VERTEX_BUFFER,
        )?;
        ensure_host_buffer(
            instance,
            physical_device,
            device,
            &mut self.index_buffers[frame_idx],
            i_bytes,
            vk::BufferUsageFlags::INDEX_BUFFER,
        )?;

        let vb = self.vertex_buffers[frame_idx].as_ref().unwrap();
        let ib = self.index_buffers[frame_idx].as_ref().unwrap();

        unsafe {
            let v_ptr = device
                .map_memory(vb.memory, 0, v_bytes, vk::MemoryMapFlags::empty())
                .map_err(|e| RhiError::Init(format!("map vertex buffer: {e}")))?;
            std::ptr::copy_nonoverlapping(
                bytemuck::cast_slice(&all_vertices).as_ptr(),
                v_ptr as *mut u8,
                v_bytes as usize,
            );
            device.unmap_memory(vb.memory);

            let i_ptr = device
                .map_memory(ib.memory, 0, i_bytes, vk::MemoryMapFlags::empty())
                .map_err(|e| RhiError::Init(format!("map index buffer: {e}")))?;
            std::ptr::copy_nonoverlapping(
                bytemuck::cast_slice(&all_indices).as_ptr(),
                i_ptr as *mut u8,
                i_bytes as usize,
            );
            device.unmap_memory(ib.memory);

            device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, self.pipeline);
            let viewport = vk::Viewport {
                x: 0.0,
                y: 0.0,
                width: extent.width as f32,
                height: extent.height as f32,
                min_depth: 0.0,
                max_depth: 1.0,
            };
            device.cmd_set_viewport(cmd, 0, &[viewport]);

            let pc_bytes = bytemuck::bytes_of(&ui.screen_size_points);
            device.cmd_push_constants(
                cmd,
                self.pipeline_layout,
                vk::ShaderStageFlags::VERTEX,
                0,
                pc_bytes,
            );
            device.cmd_bind_vertex_buffers(cmd, 0, &[vb.buffer], &[0]);
            device.cmd_bind_index_buffer(cmd, ib.buffer, 0, vk::IndexType::UINT32);

            let mut v_offset: i32 = 0;
            let mut i_offset: u32 = 0;

            for mesh in &ui.meshes {
                if let Some(tex) = self.textures.get(&mesh.texture_id) {
                    let min_x = mesh.clip_rect[0].max(0.0).min(extent.width as f32) as i32;
                    let min_y = mesh.clip_rect[1].max(0.0).min(extent.height as f32) as i32;
                    let max_x = mesh.clip_rect[2].max(0.0).min(extent.width as f32) as i32;
                    let max_y = mesh.clip_rect[3].max(0.0).min(extent.height as f32) as i32;

                    if max_x > min_x && max_y > min_y {
                        let scissor = vk::Rect2D {
                            offset: vk::Offset2D { x: min_x, y: min_y },
                            extent: vk::Extent2D {
                                width: (max_x - min_x) as u32,
                                height: (max_y - min_y) as u32,
                            },
                        };
                        device.cmd_set_scissor(cmd, 0, &[scissor]);
                        device.cmd_bind_descriptor_sets(
                            cmd,
                            vk::PipelineBindPoint::GRAPHICS,
                            self.pipeline_layout,
                            0,
                            &[tex.descriptor_set],
                            &[],
                        );
                        device.cmd_draw_indexed(
                            cmd,
                            mesh.indices.len() as u32,
                            1,
                            i_offset,
                            v_offset,
                            0,
                        );
                    }
                }
                v_offset += mesh.vertices.len() as i32;
                i_offset += mesh.indices.len() as u32;
            }
        }

        Ok(())
    }

    /// Checks UI draw data and buffer count conversions without recording GPU commands.
    pub fn validate_draw_data(
        &self,
        frame_idx: usize,
        ui: &UiFrameDrawData,
    ) -> Result<(), RhiError> {
        if frame_idx >= self.vertex_buffers.len() || frame_idx >= self.index_buffers.len() {
            return Err(RhiError::InvalidInput(format!(
                "UI frame index {frame_idx} is outside the configured frames in flight"
            )));
        }
        if ui.meshes.is_empty() {
            return Ok(());
        }

        if ui
            .screen_size_points
            .iter()
            .any(|v| !v.is_finite() || *v <= 0.0)
        {
            return Err(RhiError::InvalidInput(
                "UI screen size must be finite and positive".to_string(),
            ));
        }
        let mut total_vertices = 0usize;
        let mut total_indices = 0usize;
        for mesh in &ui.meshes {
            if mesh.clip_rect.iter().any(|v| !v.is_finite()) {
                return Err(RhiError::InvalidInput(
                    "UI clip rectangle is not finite".into(),
                ));
            }
            if mesh
                .indices
                .iter()
                .any(|&i| i as usize >= mesh.vertices.len())
            {
                return Err(RhiError::InvalidInput(format!(
                    "UI mesh for texture {} contains an out-of-range index",
                    mesh.texture_id
                )));
            }
            total_vertices = total_vertices
                .checked_add(mesh.vertices.len())
                .ok_or_else(|| RhiError::InvalidInput("UI vertex count overflow".to_string()))?;
            total_indices = total_indices
                .checked_add(mesh.indices.len())
                .ok_or_else(|| RhiError::InvalidInput("UI index count overflow".to_string()))?;
        }
        if total_vertices > i32::MAX as usize || total_indices > u32::MAX as usize {
            return Err(RhiError::InvalidInput(
                "UI geometry exceeds Vulkan draw count limits".to_string(),
            ));
        }
        Ok(())
    }

    pub fn destroy(&mut self, device: &ash::Device) {
        unsafe {
            for (_, tex) in self.textures.drain() {
                if tex.image != vk::Image::null() {
                    device.destroy_image_view(tex.view, None);
                    device.destroy_image(tex.image, None);
                    device.free_memory(tex.memory, None);
                }
            }
            for buf in self.vertex_buffers.drain(..).flatten() {
                device.destroy_buffer(buf.buffer, None);
                device.free_memory(buf.memory, None);
            }
            for buf in self.index_buffers.drain(..).flatten() {
                device.destroy_buffer(buf.buffer, None);
                device.free_memory(buf.memory, None);
            }
            device.destroy_sampler(self.sampler, None);
            device.destroy_pipeline(self.pipeline, None);
            device.destroy_pipeline_layout(self.pipeline_layout, None);
            device.destroy_descriptor_pool(self.descriptor_pool, None);
            device.destroy_descriptor_set_layout(self.descriptor_set_layout, None);
        }
    }
}

fn ensure_host_buffer(
    instance: &ash::Instance,
    physical_device: vk::PhysicalDevice,
    device: &ash::Device,
    slot: &mut Option<GpuBuffer>,
    required: vk::DeviceSize,
    usage: vk::BufferUsageFlags,
) -> Result<(), RhiError> {
    let needs_alloc = match slot {
        Some(b) => b.size < required,
        None => true,
    };
    if needs_alloc {
        if let Some(old) = slot.take() {
            unsafe {
                device.destroy_buffer(old.buffer, None);
                device.free_memory(old.memory, None);
            }
        }
        let alloc_size = required
            .max(1024)
            .checked_next_power_of_two()
            .ok_or_else(|| RhiError::InvalidInput("UI buffer size is too large".into()))?;
        *slot = Some(create_buffer(
            instance,
            physical_device,
            device,
            alloc_size,
            usage,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
        )?);
    }
    Ok(())
}

fn create_buffer(
    instance: &ash::Instance,
    physical_device: vk::PhysicalDevice,
    device: &ash::Device,
    size: vk::DeviceSize,
    usage: vk::BufferUsageFlags,
    props: vk::MemoryPropertyFlags,
) -> Result<GpuBuffer, RhiError> {
    let info = vk::BufferCreateInfo::default()
        .size(size)
        .usage(usage)
        .sharing_mode(vk::SharingMode::EXCLUSIVE);
    let buffer = unsafe { device.create_buffer(&info, None) }
        .map_err(|e| RhiError::Init(format!("create_buffer: {e}")))?;
    let req = unsafe { device.get_buffer_memory_requirements(buffer) };
    let mem_idx = match find_memory_type(instance, physical_device, req.memory_type_bits, props) {
        Ok(idx) => idx,
        Err(err) => {
            unsafe { device.destroy_buffer(buffer, None) };
            return Err(err);
        }
    };
    let alloc_info = vk::MemoryAllocateInfo::default()
        .allocation_size(req.size)
        .memory_type_index(mem_idx);
    let memory = match unsafe { device.allocate_memory(&alloc_info, None) } {
        Ok(memory) => memory,
        Err(e) => {
            unsafe { device.destroy_buffer(buffer, None) };
            return Err(RhiError::Init(format!("allocate_memory buffer: {e}")));
        }
    };
    if let Err(e) = unsafe { device.bind_buffer_memory(buffer, memory, 0) } {
        unsafe {
            device.free_memory(memory, None);
            device.destroy_buffer(buffer, None);
        }
        return Err(RhiError::Init(format!("bind_buffer_memory: {e}")));
    }

    Ok(GpuBuffer {
        buffer,
        memory,
        size,
    })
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

fn upload_image_data(
    device: &ash::Device,
    command_pool: vk::CommandPool,
    queue: vk::Queue,
    src_buffer: vk::Buffer,
    dst_image: vk::Image,
    width: u32,
    height: u32,
) -> Result<(), RhiError> {
    let alloc_info = vk::CommandBufferAllocateInfo::default()
        .level(vk::CommandBufferLevel::PRIMARY)
        .command_pool(command_pool)
        .command_buffer_count(1);
    let cmd = unsafe { device.allocate_command_buffers(&alloc_info) }
        .map_err(|e| RhiError::Init(format!("allocate_command_buffers upload: {e}")))?[0];

    let begin_info =
        vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
    unsafe {
        device
            .begin_command_buffer(cmd, &begin_info)
            .map_err(|e| RhiError::Init(format!("begin_command_buffer upload: {e}")))?;

        let to_dst = vk::ImageMemoryBarrier::default()
            .old_layout(vk::ImageLayout::UNDEFINED)
            .new_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .image(dst_image)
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
            src_buffer,
            dst_image,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            &[region],
        );

        let to_shader = vk::ImageMemoryBarrier::default()
            .old_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
            .new_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .image(dst_image)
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
            .map_err(|e| RhiError::Init(format!("end_command_buffer upload: {e}")))?;

        let cmds = [cmd];
        let submit = [vk::SubmitInfo::default().command_buffers(&cmds)];
        device
            .queue_submit(queue, &submit, vk::Fence::null())
            .map_err(|e| RhiError::Init(format!("queue_submit upload: {e}")))?;
        device
            .queue_wait_idle(queue)
            .map_err(|e| RhiError::Init(format!("queue_wait_idle upload: {e}")))?;
        device.free_command_buffers(command_pool, &[cmd]);
    }
    Ok(())
}

fn rgba8_len(size: [u32; 2]) -> Option<usize> {
    (size[0] as usize)
        .checked_mul(size[1] as usize)?
        .checked_mul(4)
}

#[cfg(test)]
mod tests {
    use super::rgba8_len;

    #[test]
    fn rgba8_byte_count_checks_overflow() {
        assert_eq!(rgba8_len([2, 3]), Some(24));
        assert_eq!(rgba8_len([0, 3]), Some(0));
        assert_eq!(rgba8_len([u32::MAX, u32::MAX]), None);
    }
}
