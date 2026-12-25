use std::path::PathBuf;
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Instant;

use egui::{TextureId, Ui};
use fengine_audio::AudioEngine;
use fengine_rhi::{
    RhiContext, SceneFrameDrawData, UiDrawMesh, UiFrameDrawData, UiTextureUpdate, UiVertex,
};
use fengine_scene::SceneWorld;
use fengine_script::ScriptEngine;
use fengine_ui::UiSystem;
use winit::application::ApplicationHandler;
use winit::dpi::LogicalSize;
use winit::event::WindowEvent;
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::window::{Window, WindowId};

const MAX_ENGINE_LOG_MESSAGE_BYTES: usize = 64 * 1024;
const ENGINE_LOG_TRUNCATION_SUFFIX: &str = "… [truncated]";

/// Log entry captured by the engine logger for the editor's Message Log panel.
#[derive(Debug, Clone)]
pub struct EngineLogEntry {
    pub level: log::Level,
    pub target: String,
    pub message: String,
}

#[derive(Default)]
struct LogStore {
    entries: Mutex<Vec<EngineLogEntry>>,
}

static GLOBAL_LOGS: OnceLock<LogStore> = OnceLock::new();

struct EngineLogger;

struct BoundedLogFormatter {
    text: String,
    max_bytes: usize,
    truncated: bool,
}

impl std::fmt::Write for BoundedLogFormatter {
    fn write_str(&mut self, value: &str) -> std::fmt::Result {
        if self.truncated {
            return Ok(());
        }
        let remaining = self.max_bytes.saturating_sub(self.text.len());
        if value.len() <= remaining {
            self.text.push_str(value);
            return Ok(());
        }

        let mut end = remaining;
        while !value.is_char_boundary(end) {
            end -= 1;
        }
        self.text.push_str(&value[..end]);
        self.truncated = true;
        Ok(())
    }
}

impl log::Log for EngineLogger {
    fn enabled(&self, metadata: &log::Metadata) -> bool {
        metadata.level() <= log::Level::Info
    }

    fn log(&self, record: &log::Record) {
        if !self.enabled(record.metadata()) {
            return;
        }
        let mut formatter = BoundedLogFormatter {
            text: String::with_capacity(MAX_ENGINE_LOG_MESSAGE_BYTES),
            max_bytes: MAX_ENGINE_LOG_MESSAGE_BYTES - ENGINE_LOG_TRUNCATION_SUFFIX.len(),
            truncated: false,
        };
        let _ = std::fmt::write(&mut formatter, format_args!("{}", record.args()));
        if formatter.truncated {
            formatter.text.push_str(ENGINE_LOG_TRUNCATION_SUFFIX);
        }
        let msg = formatter.text;
        eprintln!("[{}] {}: {}", record.level(), record.target(), msg);
        if let Some(store) = GLOBAL_LOGS.get() {
            if let Ok(mut guard) = store.entries.lock() {
                guard.push(EngineLogEntry {
                    level: record.level(),
                    target: record.target().to_string(),
                    message: msg,
                });
                if guard.len() > 500 {
                    let excess = guard.len() - 500;
                    guard.drain(0..excess);
                }
            }
        }
    }

    fn flush(&self) {}
}

/// Initializes the global engine logger (safe to call once at startup).
pub fn init_engine_logger() {
    GLOBAL_LOGS.get_or_init(LogStore::default);
    let _ = log::set_logger(&EngineLogger);
    log::set_max_level(log::LevelFilter::Info);
}

pub fn snapshot_engine_logs() -> Vec<EngineLogEntry> {
    GLOBAL_LOGS
        .get()
        .and_then(|s| s.entries.lock().ok())
        .map(|g| g.clone())
        .unwrap_or_default()
}

pub fn clear_engine_logs() {
    if let Some(store) = GLOBAL_LOGS.get() {
        if let Ok(mut guard) = store.entries.lock() {
            guard.clear();
        }
    }
}

/// Configuration for launching FEngine.
pub struct EngineConfig {
    pub title: String,
    pub width: u32,
    pub height: u32,
    pub clear_color: [f32; 4],
    pub script_path: Option<PathBuf>,
    pub run_scripts_on_start: bool,
    pub icon_png: Option<&'static [u8]>,
}

impl Default for EngineConfig {
    fn default() -> Self {
        Self {
            title: "FEngine".to_string(),
            width: 1440,
            height: 900,
            clear_color: [0.06, 0.07, 0.09, 1.0],
            script_path: None,
            run_scripts_on_start: true,
            icon_png: None,
        }
    }
}

/// Mutable engine state passed to the user/editor UI callback each frame.
pub struct EngineContext<'a> {
    pub scene: &'a mut SceneWorld,
    pub audio: &'a mut AudioEngine,
    pub script: &'a mut ScriptEngine,
    pub dt: f32,
    pub fps: f32,
    pub frame_count: u64,
    pub script_path: &'a Option<PathBuf>,
    pub physics_paused: &'a mut bool,
    pub scripts_paused: &'a mut bool,
    pub viewport_texture_id: TextureId,
    pub scene_draw: &'a mut Option<SceneFrameDrawData>,
}

pub trait GameCallbacks {
    fn on_init(&mut self, _engine: &mut EngineContext<'_>) {}
    fn on_ui(&mut self, ui: &mut Ui, engine: &mut EngineContext<'_>);
}

struct EngineApp<G: GameCallbacks> {
    config: EngineConfig,
    callbacks: G,
    window: Option<Arc<Window>>,
    rhi: Option<RhiContext>,
    ui: Option<UiSystem>,
    scene: SceneWorld,
    audio: AudioEngine,
    script: ScriptEngine,
    last_frame: Instant,
    frame_count: u64,
    fps_smooth: f32,
    physics_paused: bool,
    scripts_paused: bool,
    initialized_callbacks: bool,
}

impl<G: GameCallbacks> EngineApp<G> {
    fn new(config: EngineConfig, callbacks: G) -> Self {
        let audio = AudioEngine::new();
        let mut script = ScriptEngine::new().expect("Failed to initialize Luau ScriptEngine");
        if config.run_scripts_on_start {
            if let Some(ref path) = config.script_path {
                if let Err(err) = script.load_file(path) {
                    log::error!(
                        "Failed to load initial Luau script {}: {err}",
                        path.display()
                    );
                }
            }
        }
        let scene = SceneWorld::new();
        let paused = !config.run_scripts_on_start;

        Self {
            config,
            callbacks,
            window: None,
            rhi: None,
            ui: None,
            scene,
            audio,
            script,
            last_frame: Instant::now(),
            frame_count: 0,
            fps_smooth: 60.0,
            physics_paused: paused,
            scripts_paused: paused,
            initialized_callbacks: false,
        }
    }
}

impl<G: GameCallbacks> ApplicationHandler for EngineApp<G> {
    fn suspended(&mut self, _event_loop: &ActiveEventLoop) {
        // Android/iOS destroyed the native window/surface (app backgrounded,
        // activity recreated, rotation...). Drop UI -> RHI -> window, in
        // that order, so the next resumed() builds a fresh surface instead
        // of rendering into a dead one (classic "black screen after
        // returning from background" bug). Scene/script state lives on
        // EngineApp itself and survives; only GPU objects are recreated.
        self.ui = None;
        self.rhi = None;
        self.window = None;
        self.last_frame = Instant::now();
    }

    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.window.is_some() {
            return;
        }

        let mut attrs = Window::default_attributes()
            .with_title(&self.config.title)
            .with_inner_size(LogicalSize::new(self.config.width, self.config.height));

        if let Some(png_bytes) = self.config.icon_png {
            if let Ok(img) = image::load_from_memory(png_bytes) {
                let resized = img.resize_exact(128, 128, image::imageops::FilterType::Triangle);
                let rgba = resized.to_rgba8();
                let (w, h) = rgba.dimensions();
                if let Ok(icon) = winit::window::Icon::from_rgba(rgba.into_raw(), w, h) {
                    attrs = attrs.with_window_icon(Some(icon));
                }
            }
        }

        let window = Arc::new(
            event_loop
                .create_window(attrs)
                .expect("Failed to create winit window"),
        );

        let size = window.inner_size();
        let rhi = RhiContext::new(window.as_ref(), size.width, size.height)
            .expect("Failed to initialize RHI");
        let ui = UiSystem::new(window.as_ref());

        self.window = Some(window);
        self.rhi = Some(rhi);
        self.ui = Some(ui);
        self.last_frame = Instant::now();

        if !self.initialized_callbacks {
            self.initialized_callbacks = true;
            let mut scene_draw = None;
            let mut ctx = EngineContext {
                scene: &mut self.scene,
                audio: &mut self.audio,
                script: &mut self.script,
                dt: 0.016,
                fps: 60.0,
                frame_count: 0,
                script_path: &self.config.script_path,
                physics_paused: &mut self.physics_paused,
                scripts_paused: &mut self.scripts_paused,
                viewport_texture_id: TextureId::User(1),
                scene_draw: &mut scene_draw,
            };
            self.callbacks.on_init(&mut ctx);
        }
    }

    fn window_event(
        &mut self,
        event_loop: &ActiveEventLoop,
        _window_id: WindowId,
        event: WindowEvent,
    ) {
        let Some(window) = self.window.as_ref() else {
            return;
        };
        if let Some(ui) = self.ui.as_mut() {
            let _ = ui.on_window_event(window.as_ref(), &event);
        }

        match event {
            WindowEvent::CloseRequested => {
                event_loop.exit();
            }
            WindowEvent::Resized(new_size) => {
                if let Some(rhi) = self.rhi.as_mut() {
                    if let Err(err) = rhi.resize(new_size.width, new_size.height) {
                        log::error!("RHI resize error: {err}");
                    }
                }
            }
            WindowEvent::RedrawRequested => {
                let now = Instant::now();
                let dt = (now - self.last_frame).as_secs_f32().clamp(0.0001, 0.1);
                self.last_frame = now;
                self.frame_count += 1;
                let inst_fps = 1.0 / dt;
                self.fps_smooth = self.fps_smooth * 0.92 + inst_fps * 0.08;

                if !self.scripts_paused {
                    self.script.update(dt);
                }
                // Animation playback is its own scene subsystem. It keeps
                // running while physics is paused, which is useful for
                // editor previews and for games that pause simulation only.
                self.scene.update_animations(dt);
                if !self.physics_paused {
                    self.scene.step_physics(dt);
                }

                let Some(ui) = self.ui.as_mut() else { return };
                let Some(rhi) = self.rhi.as_mut() else { return };

                let mut scene_draw: Option<SceneFrameDrawData> = None;
                let mut engine_ctx = EngineContext {
                    scene: &mut self.scene,
                    audio: &mut self.audio,
                    script: &mut self.script,
                    dt,
                    fps: self.fps_smooth,
                    frame_count: self.frame_count,
                    script_path: &self.config.script_path,
                    physics_paused: &mut self.physics_paused,
                    scripts_paused: &mut self.scripts_paused,
                    viewport_texture_id: TextureId::User(1),
                    scene_draw: &mut scene_draw,
                };

                let ui_output = ui.run_frame(window.as_ref(), |ui| {
                    self.callbacks.on_ui(ui, &mut engine_ctx);
                });

                let size = window.inner_size();
                let ppp = ui_output.pixels_per_point;
                let draw_data = convert_ui_output(
                    ui_output,
                    [size.width as f32 / ppp, size.height as f32 / ppp],
                );

                if let Err(err) = rhi.render_frame(
                    [size.width, size.height],
                    self.config.clear_color,
                    scene_draw.as_ref(),
                    &draw_data,
                ) {
                    log::error!("Render frame error: {err}");
                }
            }
            _ => {}
        }
    }

    fn about_to_wait(&mut self, _event_loop: &ActiveEventLoop) {
        if let Some(window) = self.window.as_ref() {
            window.request_redraw();
        }
    }
}

fn texture_id_to_u64(id: TextureId) -> u64 {
    match id {
        TextureId::Managed(n) => n,
        TextureId::User(n) => n | (1u64 << 63),
    }
}

fn convert_ui_output(
    out: fengine_ui::UiFrameOutput,
    screen_size_points: [f32; 2],
) -> UiFrameDrawData {
    let ppp = out.pixels_per_point;
    let mut texture_updates = Vec::with_capacity(out.textures_delta.set.len());

    for (id, delta) in out.textures_delta.set {
        let (size, rgba8) = match delta.image {
            egui::ImageData::Color(color_img) => (
                [color_img.size[0] as u32, color_img.size[1] as u32],
                color_img.pixels.iter().flat_map(|c| c.to_array()).collect(),
            ),
        };
        texture_updates.push(UiTextureUpdate {
            id: texture_id_to_u64(id),
            pos: delta.pos.map(|[x, y]| [x as u32, y as u32]),
            size,
            rgba8,
        });
    }

    let textures_free = out
        .textures_delta
        .free
        .into_iter()
        .map(texture_id_to_u64)
        .collect();

    let mut meshes = Vec::new();
    for clipped in out.primitives {
        if let egui::epaint::Primitive::Mesh(mesh) = clipped.primitive {
            let vertices = mesh
                .vertices
                .into_iter()
                .map(|v| UiVertex {
                    pos: [v.pos.x, v.pos.y],
                    uv: [v.uv.x, v.uv.y],
                    color: v.color.to_array(),
                })
                .collect();
            meshes.push(UiDrawMesh {
                clip_rect: [
                    clipped.clip_rect.min.x * ppp,
                    clipped.clip_rect.min.y * ppp,
                    clipped.clip_rect.max.x * ppp,
                    clipped.clip_rect.max.y * ppp,
                ],
                texture_id: texture_id_to_u64(mesh.texture_id),
                vertices,
                indices: mesh.indices,
            });
        }
    }

    UiFrameDrawData {
        screen_size_points,
        pixels_per_point: ppp,
        texture_updates,
        textures_free,
        meshes,
    }
}

/// On Android the event-loop builder needs the [`AndroidApp`] that
/// `android-activity` passes to `android_main()`; everywhere else this
/// placeholder type keeps `run_inner` platform-independent.
#[cfg(target_os = "android")]
type AndroidAppArg = winit::platform::android::activity::AndroidApp;
#[cfg(not(target_os = "android"))]
type AndroidAppArg = ();

fn run_inner(
    config: EngineConfig,
    callbacks: impl GameCallbacks,
    android_app: Option<AndroidAppArg>,
) {
    let mut builder = EventLoop::<()>::builder();
    #[cfg(target_os = "android")]
    {
        use winit::platform::android::EventLoopBuilderExtAndroid;
        // EventLoop::new() panics on Android without an AndroidApp; with
        // one registered here the loop below works as on desktop.
        if let Some(android_app) = android_app {
            builder.with_android_app(android_app);
        }
    }
    #[cfg(not(target_os = "android"))]
    let _ = android_app;
    let event_loop = builder.build().expect("Failed to create winit EventLoop");
    event_loop.set_control_flow(ControlFlow::Poll);
    let mut app = EngineApp::new(config, callbacks);
    event_loop
        .run_app(&mut app)
        .expect("Event loop exited with error");
}

/// Runs the FEngine main event loop.
///
/// On Android this cannot work on its own: winit requires the
/// `AndroidApp` from `android_main()` (see [`run_with_android_app`]).
/// Calling it on Android anyway fails fast with winit's own message
/// explaining that an `AndroidApp` is required.
pub fn run(config: EngineConfig, callbacks: impl GameCallbacks) {
    run_inner(config, callbacks, None)
}

/// Runs the FEngine main event loop on Android, using the `AndroidApp`
/// handed to the `android_main()` entry point by `android-activity`:
///
/// ```ignore
/// #[unsafe(no_mangle)]
/// fn android_main(app: winit::platform::android::activity::AndroidApp) {
///     fengine_core::run_with_android_app(config, callbacks, app);
/// }
/// ```
#[cfg(target_os = "android")]
pub fn run_with_android_app(
    config: EngineConfig,
    callbacks: impl GameCallbacks,
    android_app: winit::platform::android::activity::AndroidApp,
) {
    run_inner(config, callbacks, Some(android_app));
}
