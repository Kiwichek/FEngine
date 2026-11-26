use egui::{ClippedPrimitive, Context, TexturesDelta};
use egui_winit::State as EguiWinitState;
use winit::event::WindowEvent;
use winit::window::Window;

/// Output of a single `egui` frame ready to be uploaded/drawn by `fengine-rhi`.
pub struct UiFrameOutput {
    pub primitives: Vec<ClippedPrimitive>,
    pub textures_delta: TexturesDelta,
    pub pixels_per_point: f32,
}

/// Manages `egui::Context` and `egui_winit::State`.
pub struct UiSystem {
    pub ctx: Context,
    state: EguiWinitState,
}

impl UiSystem {
    pub fn new(window: &Window) -> Self {
        let ctx = Context::default();
        let viewport_id = ctx.viewport_id();
        let state = EguiWinitState::new(
            ctx.clone(),
            viewport_id,
            window,
            Some(window.scale_factor() as f32),
            None,
            None,
        );
        Self { ctx, state }
    }

    /// Forwards a winit `WindowEvent` to `egui-winit`. Returns `true` if `egui` consumed it.
    pub fn on_window_event(&mut self, window: &Window, event: &WindowEvent) -> bool {
        let response = self.state.on_window_event(window, event);
        response.consumed
    }

    /// Runs an `egui` UI closure and tessellates the resulting shapes into GPU-ready primitives.
    pub fn run_frame(&mut self, window: &Window, ui_fn: impl FnMut(&mut egui::Ui)) -> UiFrameOutput {
        let raw_input = self.state.take_egui_input(window);
        let full_output = self.ctx.run_ui(raw_input, ui_fn);
        self.state
            .handle_platform_output(window, full_output.platform_output);

        let pixels_per_point = full_output.pixels_per_point;
        let primitives = self.ctx.tessellate(full_output.shapes, pixels_per_point);

        UiFrameOutput {
            primitives,
            textures_delta: full_output.textures_delta,
            pixels_per_point,
        }
    }
}
