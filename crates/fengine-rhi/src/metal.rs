use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_metal::{MTLCommandQueue, MTLCreateSystemDefaultDevice, MTLDevice};
use raw_window_handle::{HasDisplayHandle, HasWindowHandle};

use crate::{RhiError, SceneFrameDrawData, UiFrameDrawData};

/// Metal RHI context for iOS / macOS (`objc2-metal`).
pub struct MetalContext {
    pub device: Retained<ProtocolObject<dyn MTLDevice>>,
    pub command_queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
}

impl MetalContext {
    pub fn new<W: HasWindowHandle + HasDisplayHandle>(
        _window: &W,
        _width: u32,
        _height: u32,
    ) -> Result<Self, RhiError> {
        let device = MTLCreateSystemDefaultDevice()
            .ok_or_else(|| RhiError::Init("No Metal device available".to_string()))?;
        let command_queue = device
            .newCommandQueue()
            .ok_or_else(|| RhiError::Init("Failed to create Metal command queue".to_string()))?;

        log::info!("Metal RHI initialized");
        Ok(Self {
            device,
            command_queue,
        })
    }

    pub fn resize(&mut self, _width: u32, _height: u32) -> Result<(), RhiError> {
        Ok(())
    }

    pub fn render_frame(
        &mut self,
        _window_size: [u32; 2],
        _clear_color: [f32; 4],
        _scene_data: Option<&SceneFrameDrawData>,
        _ui_data: &UiFrameDrawData,
    ) -> Result<(), RhiError> {
        Ok(())
    }
}
