mod egui_pass;
mod scene_pass;

use ash::vk;
use raw_window_handle::{HasDisplayHandle, HasWindowHandle};

use self::egui_pass::EguiVulkanPass;
use self::scene_pass::Scene3DVulkanPass;
use crate::{RhiError, SceneFrameDrawData, UiFrameDrawData, VIEWPORT_TEXTURE_ID};

const MAX_FRAMES_IN_FLIGHT: usize = 2;

/// Vulkan RHI context powered by `ash` (Windows & Android).
pub struct VulkanContext {
    _entry: ash::Entry,
    instance: ash::Instance,
    surface_loader: ash::khr::surface::Instance,
    surface: vk::SurfaceKHR,
    physical_device: vk::PhysicalDevice,
    device: ash::Device,
    graphics_queue: vk::Queue,
    swapchain_loader: ash::khr::swapchain::Device,
    swapchain: vk::SwapchainKHR,
    swapchain_format: vk::Format,
    swapchain_extent: vk::Extent2D,
    swapchain_image_views: Vec<vk::ImageView>,
    render_pass: vk::RenderPass,
    framebuffers: Vec<vk::Framebuffer>,
    command_pool: vk::CommandPool,
    command_buffers: Vec<vk::CommandBuffer>,
    image_available_semaphores: Vec<vk::Semaphore>,
    render_finished_semaphores: Vec<vk::Semaphore>,
    in_flight_fences: Vec<vk::Fence>,
    current_frame: usize,
    egui_pass: EguiVulkanPass,
    scene_pass: Scene3DVulkanPass,
    window_width: u32,
    window_height: u32,
}

impl VulkanContext {
    pub fn new<W: HasWindowHandle + HasDisplayHandle>(
        window: &W,
        width: u32,
        height: u32,
    ) -> Result<Self, RhiError> {
        let entry = unsafe { ash::Entry::load() }
            .map_err(|e| RhiError::Init(format!("Failed to load Vulkan loader: {e}")))?;

        let display_handle = window
            .display_handle()
            .map_err(|e| RhiError::Init(format!("display_handle: {e}")))?;
        let window_handle = window
            .window_handle()
            .map_err(|e| RhiError::Init(format!("window_handle: {e}")))?;

        let app_info = vk::ApplicationInfo::default()
            .application_name(c"FEngine")
            .application_version(vk::make_api_version(0, 0, 1, 0))
            .engine_name(c"FEngine")
            .engine_version(vk::make_api_version(0, 0, 1, 0))
            .api_version(vk::API_VERSION_1_2);

        let extensions = ash_window::enumerate_required_extensions(display_handle.as_raw())
            .map_err(|e| RhiError::Init(format!("enumerate_required_extensions: {e}")))?;

        let instance_info = vk::InstanceCreateInfo::default()
            .application_info(&app_info)
            .enabled_extension_names(extensions);

        let instance = unsafe { entry.create_instance(&instance_info, None) }
            .map_err(|e| RhiError::Init(format!("create_instance: {e}")))?;

        let surface_loader = ash::khr::surface::Instance::new(&entry, &instance);
        let surface = unsafe {
            ash_window::create_surface(
                &entry,
                &instance,
                display_handle.as_raw(),
                window_handle.as_raw(),
                None,
            )
        }
        .map_err(|e| RhiError::Surface(format!("create_surface: {e}")))?;

        let physical_devices = unsafe { instance.enumerate_physical_devices() }
            .map_err(|e| RhiError::Init(format!("enumerate_physical_devices: {e}")))?;

        let (physical_device, queue_family_idx) =
            pick_physical_device(&instance, &surface_loader, surface, &physical_devices)?;

        let queue_priorities = [1.0f32];
        let queue_info = [vk::DeviceQueueCreateInfo::default()
            .queue_family_index(queue_family_idx)
            .queue_priorities(&queue_priorities)];

        let device_extensions = [ash::khr::swapchain::NAME.as_ptr()];
        let device_info = vk::DeviceCreateInfo::default()
            .queue_create_infos(&queue_info)
            .enabled_extension_names(&device_extensions);

        let device = unsafe { instance.create_device(physical_device, &device_info, None) }
            .map_err(|e| RhiError::Init(format!("create_device: {e}")))?;
        let graphics_queue = unsafe { device.get_device_queue(queue_family_idx, 0) };

        let swapchain_loader = ash::khr::swapchain::Device::new(&instance, &device);
        let (swapchain, swapchain_format, swapchain_extent, swapchain_image_views) =
            create_swapchain(
                &surface_loader,
                surface,
                physical_device,
                &device,
                &swapchain_loader,
                width,
                height,
                vk::SwapchainKHR::null(),
            )?;

        let render_pass = create_render_pass(&device, swapchain_format)?;
        let framebuffers = create_framebuffers(
            &device,
            render_pass,
            &swapchain_image_views,
            swapchain_extent,
        )?;

        let pool_info = vk::CommandPoolCreateInfo::default()
            .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER)
            .queue_family_index(queue_family_idx);
        let command_pool = unsafe { device.create_command_pool(&pool_info, None) }
            .map_err(|e| RhiError::Init(format!("create_command_pool: {e}")))?;

        let alloc_info = vk::CommandBufferAllocateInfo::default()
            .command_pool(command_pool)
            .level(vk::CommandBufferLevel::PRIMARY)
            .command_buffer_count(MAX_FRAMES_IN_FLIGHT as u32);
        let command_buffers = unsafe { device.allocate_command_buffers(&alloc_info) }
            .map_err(|e| RhiError::Init(format!("allocate_command_buffers: {e}")))?;

        let mut image_available_semaphores = Vec::with_capacity(MAX_FRAMES_IN_FLIGHT);
        let mut in_flight_fences = Vec::with_capacity(MAX_FRAMES_IN_FLIGHT);

        let sem_info = vk::SemaphoreCreateInfo::default();
        let fence_info = vk::FenceCreateInfo::default().flags(vk::FenceCreateFlags::SIGNALED);
        for _ in 0..MAX_FRAMES_IN_FLIGHT {
            unsafe {
                image_available_semaphores.push(
                    device
                        .create_semaphore(&sem_info, None)
                        .map_err(|e| RhiError::Init(format!("create_semaphore: {e}")))?,
                );
                in_flight_fences.push(
                    device
                        .create_fence(&fence_info, None)
                        .map_err(|e| RhiError::Init(format!("create_fence: {e}")))?,
                );
            }
        }
        // A present wait may outlive the render fence. Associate render-finished
        // semaphores with swapchain images so each is reused only after reacquisition.
        let mut render_finished_semaphores = Vec::with_capacity(swapchain_image_views.len());
        for _ in &swapchain_image_views {
            render_finished_semaphores.push(
                unsafe { device.create_semaphore(&sem_info, None) }
                    .map_err(|e| RhiError::Init(format!("create render semaphore: {e}")))?,
            );
        }

        let mut egui_pass = EguiVulkanPass::new(
            &instance,
            physical_device,
            &device,
            render_pass,
            MAX_FRAMES_IN_FLIGHT,
        )?;
        let scene_pass = Scene3DVulkanPass::new(
            &instance,
            physical_device,
            &device,
            command_pool,
            graphics_queue,
            MAX_FRAMES_IN_FLIGHT,
            [width.max(64), height.max(64)],
        )?;
        egui_pass.register_external_image(
            &device,
            VIEWPORT_TEXTURE_ID,
            scene_pass.color_view(),
            [scene_pass.extent().width, scene_pass.extent().height],
        )?;

        log::info!(
            "Vulkan RHI initialized ({}x{}, format={:?})",
            swapchain_extent.width,
            swapchain_extent.height,
            swapchain_format
        );

        Ok(Self {
            _entry: entry,
            instance,
            surface_loader,
            surface,
            physical_device,
            device,
            graphics_queue,
            swapchain_loader,
            swapchain,
            swapchain_format,
            swapchain_extent,
            swapchain_image_views,
            render_pass,
            framebuffers,
            command_pool,
            command_buffers,
            image_available_semaphores,
            render_finished_semaphores,
            in_flight_fences,
            current_frame: 0,
            egui_pass,
            scene_pass,
            window_width: width.max(1),
            window_height: height.max(1),
        })
    }

    pub fn resize(&mut self, width: u32, height: u32) -> Result<(), RhiError> {
        if width == 0 || height == 0 {
            return Ok(());
        }
        unsafe {
            self.device
                .device_wait_idle()
                .map_err(|e| RhiError::Surface(format!("device_wait_idle during resize: {e}")))?;
        }

        let old_swapchain = self.swapchain;
        let (swapchain, format, extent, image_views) = create_swapchain(
            &self.surface_loader,
            self.surface,
            self.physical_device,
            &self.device,
            &self.swapchain_loader,
            width,
            height,
            // Keep the current swapchain usable until every replacement resource has
            // been created successfully. Passing old_swapchain retires it at creation.
            vk::SwapchainKHR::null(),
        )?;

        let framebuffers =
            match create_framebuffers(&self.device, self.render_pass, &image_views, extent) {
                Ok(framebuffers) => framebuffers,
                Err(err) => {
                    unsafe {
                        for view in image_views {
                            self.device.destroy_image_view(view, None);
                        }
                        self.swapchain_loader.destroy_swapchain(swapchain, None);
                    }
                    return Err(err);
                }
            };
        let sem_info = vk::SemaphoreCreateInfo::default();
        let mut render_finished_semaphores = Vec::with_capacity(image_views.len());
        for _ in &image_views {
            match unsafe { self.device.create_semaphore(&sem_info, None) } {
                Ok(semaphore) => render_finished_semaphores.push(semaphore),
                Err(e) => {
                    unsafe {
                        for semaphore in render_finished_semaphores.drain(..) {
                            self.device.destroy_semaphore(semaphore, None);
                        }
                        for fb in framebuffers {
                            self.device.destroy_framebuffer(fb, None);
                        }
                        for view in image_views {
                            self.device.destroy_image_view(view, None);
                        }
                        self.swapchain_loader.destroy_swapchain(swapchain, None);
                    }
                    return Err(RhiError::Surface(format!("create render semaphore: {e}")));
                }
            }
        }

        unsafe {
            for fb in self.framebuffers.drain(..) {
                self.device.destroy_framebuffer(fb, None);
            }
            for iv in self.swapchain_image_views.drain(..) {
                self.device.destroy_image_view(iv, None);
            }
            for semaphore in self.render_finished_semaphores.drain(..) {
                self.device.destroy_semaphore(semaphore, None);
            }
            self.swapchain_loader.destroy_swapchain(old_swapchain, None);
        }

        self.swapchain = swapchain;
        self.swapchain_format = format;
        self.swapchain_extent = extent;
        self.swapchain_image_views = image_views;
        self.framebuffers = framebuffers;
        self.render_finished_semaphores = render_finished_semaphores;
        self.window_width = width;
        self.window_height = height;

        Ok(())
    }

    pub fn render_frame(
        &mut self,
        window_size: [u32; 2],
        clear_color: [f32; 4],
        scene_data: Option<&SceneFrameDrawData>,
        ui_data: &UiFrameDrawData,
    ) -> Result<(), RhiError> {
        if window_size[0] == 0 || window_size[1] == 0 {
            return Ok(());
        }
        if self.window_width != window_size[0] || self.window_height != window_size[1] {
            self.resize(window_size[0], window_size[1])?;
        }
        if self.swapchain_extent.width == 0 || self.swapchain_extent.height == 0 {
            return Ok(());
        }

        let frame = self.current_frame;
        if self.in_flight_fences[frame] == vk::Fence::null() {
            let fence_info = vk::FenceCreateInfo::default().flags(vk::FenceCreateFlags::SIGNALED);
            self.in_flight_fences[frame] =
                unsafe { self.device.create_fence(&fence_info, None) }
                    .map_err(|e| RhiError::Surface(format!("recreate frame fence: {e}")))?;
        }
        let fence = self.in_flight_fences[frame];
        let img_avail = self.image_available_semaphores[frame];
        let cmd = self.command_buffers[frame];

        unsafe {
            self.device
                .wait_for_fences(&[fence], true, u64::MAX)
                .map_err(|e| RhiError::Surface(format!("wait_for_fences: {e}")))?;
            self.device
                .reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty())
                .map_err(|e| RhiError::Surface(format!("reset_command_buffer: {e}")))?;
        }

        if let Some(scene) = scene_data {
            self.scene_pass.validate_draw_data(frame, scene)?;
        }
        self.egui_pass.validate_draw_data(frame, ui_data)?;

        if let Some(scene) = scene_data {
            if self.scene_pass.ensure_size(
                &self.instance,
                self.physical_device,
                &self.device,
                scene.viewport_size[0],
                scene.viewport_size[1],
            )? {
                self.egui_pass.register_external_image(
                    &self.device,
                    VIEWPORT_TEXTURE_ID,
                    self.scene_pass.color_view(),
                    [
                        self.scene_pass.extent().width,
                        self.scene_pass.extent().height,
                    ],
                )?;
            }
            self.scene_pass.upload_meshes(
                &self.instance,
                self.physical_device,
                &self.device,
                self.command_pool,
                self.graphics_queue,
                &scene.meshes_to_upload,
            )?;
        }

        self.egui_pass.update_textures(
            &self.instance,
            self.physical_device,
            &self.device,
            self.command_pool,
            self.graphics_queue,
            &ui_data.texture_updates,
            &ui_data.textures_free,
        )?;

        let acquire = unsafe {
            self.swapchain_loader.acquire_next_image(
                self.swapchain,
                u64::MAX,
                img_avail,
                vk::Fence::null(),
            )
        };
        let (image_index, acquire_suboptimal) = match acquire {
            Ok((idx, suboptimal)) => (idx, suboptimal),
            Err(vk::Result::ERROR_OUT_OF_DATE_KHR) => {
                self.resize(self.window_width, self.window_height)?;
                return Ok(());
            }
            Err(e) => return Err(RhiError::Surface(format!("acquire_next_image: {e}"))),
        };
        let Some(framebuffer) = self.framebuffers.get(image_index as usize).copied() else {
            self.recover_acquired_frame(frame, image_index as usize)?;
            return Err(RhiError::Surface(format!(
                "acquired swapchain image index {image_index} is out of range"
            )));
        };

        if let Err(err) =
            self.record_acquired_frame(cmd, frame, framebuffer, clear_color, scene_data, ui_data)
        {
            self.recover_acquired_frame(frame, image_index as usize)?;
            return Err(err);
        }

        let Some(render_done) = self
            .render_finished_semaphores
            .get(image_index as usize)
            .copied()
        else {
            self.recover_acquired_frame(frame, image_index as usize)?;
            return Err(RhiError::Surface(format!(
                "acquired swapchain image index {image_index} has no present semaphore"
            )));
        };

        unsafe {
            let wait_sems = [img_avail];
            let wait_stages = [vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT];
            let cmds = [cmd];
            let sig_sems = [render_done];
            let submit_info = [vk::SubmitInfo::default()
                .wait_semaphores(&wait_sems)
                .wait_dst_stage_mask(&wait_stages)
                .command_buffers(&cmds)
                .signal_semaphores(&sig_sems)];
            if let Err(e) = self.device.reset_fences(&[fence]) {
                self.recover_acquired_frame(frame, image_index as usize)?;
                return Err(RhiError::Surface(format!("reset_fences: {e}")));
            }
            if let Err(e) = self
                .device
                .queue_submit(self.graphics_queue, &submit_info, fence)
            {
                // A failed submit will not signal the reset fence. Replace it with a
                // signaled fence so a later frame cannot wait forever on this slot.
                let fence_info =
                    vk::FenceCreateInfo::default().flags(vk::FenceCreateFlags::SIGNALED);
                if let Ok(replacement) = self.device.create_fence(&fence_info, None) {
                    self.device.destroy_fence(fence, None);
                    self.in_flight_fences[frame] = replacement;
                } else {
                    self.device.destroy_fence(fence, None);
                    self.in_flight_fences[frame] = vk::Fence::null();
                }
                self.recover_acquired_frame(frame, image_index as usize)?;
                return Err(RhiError::Surface(format!("queue_submit: {e}")));
            }

            let swapchains = [self.swapchain];
            let indices = [image_index];
            let present_info = vk::PresentInfoKHR::default()
                .wait_semaphores(&sig_sems)
                .swapchains(&swapchains)
                .image_indices(&indices);

            match self
                .swapchain_loader
                .queue_present(self.graphics_queue, &present_info)
            {
                Ok(false) if !acquire_suboptimal => {}
                Ok(true)
                | Ok(false)
                | Err(vk::Result::ERROR_OUT_OF_DATE_KHR)
                | Err(vk::Result::SUBOPTIMAL_KHR) => {
                    self.resize(self.window_width, self.window_height)?;
                }
                Err(e) => {
                    self.recover_acquired_frame(frame, image_index as usize)?;
                    return Err(RhiError::Surface(format!("queue_present: {e}")));
                }
            }
        }

        self.current_frame = (self.current_frame + 1) % MAX_FRAMES_IN_FLIGHT;
        Ok(())
    }

    fn record_acquired_frame(
        &mut self,
        cmd: vk::CommandBuffer,
        frame: usize,
        framebuffer: vk::Framebuffer,
        clear_color: [f32; 4],
        scene_data: Option<&SceneFrameDrawData>,
        ui_data: &UiFrameDrawData,
    ) -> Result<(), RhiError> {
        let begin_info = vk::CommandBufferBeginInfo::default()
            .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
        unsafe {
            self.device
                .begin_command_buffer(cmd, &begin_info)
                .map_err(|e| RhiError::Surface(format!("begin_command_buffer: {e}")))?;
        }
        if let Some(scene) = scene_data {
            self.scene_pass.record_commands(
                &self.instance,
                self.physical_device,
                &self.device,
                cmd,
                frame,
                scene,
            )?;
        }
        let clear_values = [vk::ClearValue {
            color: vk::ClearColorValue {
                float32: clear_color,
            },
        }];
        let rp_begin = vk::RenderPassBeginInfo::default()
            .render_pass(self.render_pass)
            .framebuffer(framebuffer)
            .render_area(vk::Rect2D {
                offset: vk::Offset2D { x: 0, y: 0 },
                extent: self.swapchain_extent,
            })
            .clear_values(&clear_values);
        unsafe {
            self.device
                .cmd_begin_render_pass(cmd, &rp_begin, vk::SubpassContents::INLINE);
        }
        self.egui_pass.record_commands(
            &self.instance,
            self.physical_device,
            &self.device,
            cmd,
            frame,
            self.swapchain_extent,
            ui_data,
        )?;
        unsafe {
            self.device.cmd_end_render_pass(cmd);
            self.device
                .end_command_buffer(cmd)
                .map_err(|e| RhiError::Surface(format!("end_command_buffer: {e}")))?;
        }
        Ok(())
    }

    fn recover_acquired_frame(&mut self, frame: usize, image_index: usize) -> Result<(), RhiError> {
        unsafe {
            self.device.device_wait_idle().map_err(|e| {
                RhiError::Surface(format!("device_wait_idle after frame failure: {e}"))
            })?;
            self.device
                .reset_command_buffer(
                    self.command_buffers[frame],
                    vk::CommandBufferResetFlags::empty(),
                )
                .map_err(|e| {
                    RhiError::Surface(format!("reset command buffer after frame failure: {e}"))
                })?;
        }
        let info = vk::SemaphoreCreateInfo::default();
        let image_available = unsafe { self.device.create_semaphore(&info, None) }
            .map_err(|e| RhiError::Surface(format!("recreate image semaphore: {e}")))?;
        let render_finished = match unsafe { self.device.create_semaphore(&info, None) } {
            Ok(semaphore) => semaphore,
            Err(e) => {
                unsafe { self.device.destroy_semaphore(image_available, None) };
                return Err(RhiError::Surface(format!("recreate render semaphore: {e}")));
            }
        };
        unsafe {
            self.device
                .destroy_semaphore(self.image_available_semaphores[frame], None);
            if let Some(old) = self.render_finished_semaphores.get(image_index).copied() {
                self.device.destroy_semaphore(old, None);
            }
        }
        self.image_available_semaphores[frame] = image_available;
        if let Some(slot) = self.render_finished_semaphores.get_mut(image_index) {
            *slot = render_finished;
        } else {
            unsafe { self.device.destroy_semaphore(render_finished, None) };
            return Err(RhiError::Surface(format!(
                "cannot recover missing present semaphore for image {image_index}"
            )));
        }
        self.resize(self.window_width, self.window_height)
    }
}

impl Drop for VulkanContext {
    fn drop(&mut self) {
        unsafe {
            let _ = self.device.device_wait_idle();
            self.egui_pass.destroy(&self.device);
            self.scene_pass.destroy(&self.device);
            for f in self.in_flight_fences.drain(..) {
                self.device.destroy_fence(f, None);
            }
            for s in self.image_available_semaphores.drain(..) {
                self.device.destroy_semaphore(s, None);
            }
            for s in self.render_finished_semaphores.drain(..) {
                self.device.destroy_semaphore(s, None);
            }
            self.device.destroy_command_pool(self.command_pool, None);
            for fb in self.framebuffers.drain(..) {
                self.device.destroy_framebuffer(fb, None);
            }
            self.device.destroy_render_pass(self.render_pass, None);
            for iv in self.swapchain_image_views.drain(..) {
                self.device.destroy_image_view(iv, None);
            }
            self.swapchain_loader
                .destroy_swapchain(self.swapchain, None);
            self.device.destroy_device(None);
            self.surface_loader.destroy_surface(self.surface, None);
            self.instance.destroy_instance(None);
        }
    }
}

fn pick_physical_device(
    instance: &ash::Instance,
    surface_loader: &ash::khr::surface::Instance,
    surface: vk::SurfaceKHR,
    devices: &[vk::PhysicalDevice],
) -> Result<(vk::PhysicalDevice, u32), RhiError> {
    for &pdev in devices {
        let queue_families = unsafe { instance.get_physical_device_queue_family_properties(pdev) };
        for (idx, qf) in queue_families.iter().enumerate() {
            let supports_gfx = qf.queue_flags.contains(vk::QueueFlags::GRAPHICS);
            let supports_present = unsafe {
                surface_loader
                    .get_physical_device_surface_support(pdev, idx as u32, surface)
                    .unwrap_or(false)
            };
            if supports_gfx && supports_present {
                let props = unsafe { instance.get_physical_device_properties(pdev) };
                let name = unsafe { std::ffi::CStr::from_ptr(props.device_name.as_ptr()) };
                log::info!("Selected Vulkan GPU: {}", name.to_string_lossy());
                return Ok((pdev, idx as u32));
            }
        }
    }
    Err(RhiError::Init(
        "No Vulkan physical device with graphics+present support".to_string(),
    ))
}

fn create_swapchain(
    surface_loader: &ash::khr::surface::Instance,
    surface: vk::SurfaceKHR,
    physical_device: vk::PhysicalDevice,
    device: &ash::Device,
    swapchain_loader: &ash::khr::swapchain::Device,
    width: u32,
    height: u32,
    old_swapchain: vk::SwapchainKHR,
) -> Result<
    (
        vk::SwapchainKHR,
        vk::Format,
        vk::Extent2D,
        Vec<vk::ImageView>,
    ),
    RhiError,
> {
    let caps = unsafe {
        surface_loader
            .get_physical_device_surface_capabilities(physical_device, surface)
            .map_err(|e| RhiError::Surface(format!("surface_capabilities: {e}")))?
    };
    let formats = unsafe {
        surface_loader
            .get_physical_device_surface_formats(physical_device, surface)
            .map_err(|e| RhiError::Surface(format!("surface_formats: {e}")))?
    };

    let Some(surface_format) = formats
        .iter()
        .copied()
        .find(|f| {
            f.format == vk::Format::B8G8R8A8_SRGB
                && f.color_space == vk::ColorSpaceKHR::SRGB_NONLINEAR
        })
        .or_else(|| formats.first().copied())
    else {
        return Err(RhiError::Surface(
            "surface reports no supported formats".into(),
        ));
    };

    let extent = if caps.current_extent.width != u32::MAX {
        caps.current_extent
    } else {
        vk::Extent2D {
            width: width.clamp(caps.min_image_extent.width, caps.max_image_extent.width),
            height: height.clamp(caps.min_image_extent.height, caps.max_image_extent.height),
        }
    };

    let mut image_count = caps.min_image_count + 1;
    if caps.max_image_count > 0 && image_count > caps.max_image_count {
        image_count = caps.max_image_count;
    }

    let sc_info = vk::SwapchainCreateInfoKHR::default()
        .surface(surface)
        .min_image_count(image_count)
        .image_format(surface_format.format)
        .image_color_space(surface_format.color_space)
        .image_extent(extent)
        .image_array_layers(1)
        .image_usage(vk::ImageUsageFlags::COLOR_ATTACHMENT)
        .image_sharing_mode(vk::SharingMode::EXCLUSIVE)
        .pre_transform(caps.current_transform)
        .composite_alpha(vk::CompositeAlphaFlagsKHR::OPAQUE)
        .present_mode(vk::PresentModeKHR::FIFO)
        .clipped(true)
        .old_swapchain(old_swapchain);

    let swapchain = unsafe { swapchain_loader.create_swapchain(&sc_info, None) }
        .map_err(|e| RhiError::Surface(format!("create_swapchain: {e}")))?;

    let images = match unsafe { swapchain_loader.get_swapchain_images(swapchain) } {
        Ok(images) => images,
        Err(e) => {
            unsafe { swapchain_loader.destroy_swapchain(swapchain, None) };
            return Err(RhiError::Surface(format!("get_swapchain_images: {e}")));
        }
    };

    let mut image_views = Vec::with_capacity(images.len());
    for img in images {
        let view_info = vk::ImageViewCreateInfo::default()
            .image(img)
            .view_type(vk::ImageViewType::TYPE_2D)
            .format(surface_format.format)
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
                    for view in image_views.drain(..) {
                        device.destroy_image_view(view, None);
                    }
                    swapchain_loader.destroy_swapchain(swapchain, None);
                }
                return Err(RhiError::Surface(format!("create_image_view: {e}")));
            }
        };
        image_views.push(view);
    }

    Ok((swapchain, surface_format.format, extent, image_views))
}

fn create_render_pass(
    device: &ash::Device,
    format: vk::Format,
) -> Result<vk::RenderPass, RhiError> {
    let color_attachment = [vk::AttachmentDescription::default()
        .format(format)
        .samples(vk::SampleCountFlags::TYPE_1)
        .load_op(vk::AttachmentLoadOp::CLEAR)
        .store_op(vk::AttachmentStoreOp::STORE)
        .stencil_load_op(vk::AttachmentLoadOp::DONT_CARE)
        .stencil_store_op(vk::AttachmentStoreOp::DONT_CARE)
        .initial_layout(vk::ImageLayout::UNDEFINED)
        .final_layout(vk::ImageLayout::PRESENT_SRC_KHR)];

    let color_ref = [vk::AttachmentReference::default()
        .attachment(0)
        .layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)];

    let subpass = [vk::SubpassDescription::default()
        .pipeline_bind_point(vk::PipelineBindPoint::GRAPHICS)
        .color_attachments(&color_ref)];

    let dep = [vk::SubpassDependency::default()
        .src_subpass(vk::SUBPASS_EXTERNAL)
        .dst_subpass(0)
        .src_stage_mask(vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT)
        .dst_stage_mask(vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT)
        .dst_access_mask(vk::AccessFlags::COLOR_ATTACHMENT_WRITE)];

    let rp_info = vk::RenderPassCreateInfo::default()
        .attachments(&color_attachment)
        .subpasses(&subpass)
        .dependencies(&dep);

    unsafe { device.create_render_pass(&rp_info, None) }
        .map_err(|e| RhiError::Init(format!("create_render_pass: {e}")))
}

fn create_framebuffers(
    device: &ash::Device,
    render_pass: vk::RenderPass,
    image_views: &[vk::ImageView],
    extent: vk::Extent2D,
) -> Result<Vec<vk::Framebuffer>, RhiError> {
    let mut fbs = Vec::with_capacity(image_views.len());
    for &iv in image_views {
        let attachments = [iv];
        let info = vk::FramebufferCreateInfo::default()
            .render_pass(render_pass)
            .attachments(&attachments)
            .width(extent.width)
            .height(extent.height)
            .layers(1);
        let fb = match unsafe { device.create_framebuffer(&info, None) } {
            Ok(fb) => fb,
            Err(e) => {
                unsafe {
                    for fb in fbs.drain(..) {
                        device.destroy_framebuffer(fb, None);
                    }
                }
                return Err(RhiError::Init(format!("create_framebuffer: {e}")));
            }
        };
        fbs.push(fb);
    }
    Ok(fbs)
}
