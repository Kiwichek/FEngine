use std::path::PathBuf;

use fengine_core::{EngineConfig, EngineContext, GameCallbacks};
use fengine_math::Vec3;

struct SandboxGame;

impl GameCallbacks for SandboxGame {
    fn on_ui(&mut self, ui: &mut egui::Ui, engine: &mut EngineContext<'_>) {
        egui::Window::new("FEngine Sandbox")
            .default_width(340.0)
            .show(ui.ctx(), |ui| {
                ui.heading("Core Telemetry");
                ui.label(format!("FPS: {:.1} ({:.2} ms)", engine.fps, engine.dt * 1000.0));
                ui.label(format!("Frame: {}", engine.frame_count));
                ui.label(format!(
                    "Audio (kira): {}",
                    if engine.audio.is_active() {
                        "Active"
                    } else {
                        "Muted / No device"
                    }
                ));

                ui.separator();
                ui.heading("Scene & Physics (rapier3d)");
                ui.label(format!("Scene Nodes: {}", engine.scene.nodes.len()));
                ui.label(format!(
                    "Rigid Bodies: {}",
                    engine.scene.rigid_body_set.len()
                ));
                ui.horizontal(|ui| {
                    ui.checkbox(engine.physics_paused, "Pause Physics");
                    if ui.button("Spawn Physics Box").clicked() {
                        let idx = engine.scene.nodes.len();
                        let node = engine.scene.spawn_node(format!("Box_{idx}"), None);
                        if let Some(n) = engine.scene.nodes.get_mut(node) {
                            n.transform.translation = Vec3::new(0.0, 5.0, 0.0);
                        }
                        engine.scene.add_dynamic_box(node, Vec3::splat(0.5));
                    }
                });

                ui.separator();
                ui.heading("Luau Scripting");
                ui.label(format!("Script Ticks: {}", engine.script.tick_count));
                if let Some(err) = &engine.script.last_error {
                    ui.colored_label(egui::Color32::LIGHT_RED, format!("Error: {err}"));
                }
                if let Some(path) = engine.script_path {
                    if ui.button("Reload main.luau").clicked() {
                        if let Err(err) = engine.script.load_file(path) {
                            log::error!("Reload failed: {err}");
                        }
                    }
                }

                ui.separator();
                ui.label("Luau Console:");
                egui::ScrollArea::vertical()
                    .max_height(140.0)
                    .stick_to_bottom(true)
                    .show(ui, |ui| {
                        for line in engine.script.logs.snapshot() {
                            ui.monospace(line);
                        }
                    });
            });
    }
}

fn main() {
    env_logger::Builder::from_env(env_logger::Env::default().default_filter_or("info")).init();

    let script_path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("scripts/main.luau");
    let config = EngineConfig {
        title: "FEngine Sandbox (Vulkan + egui + Luau)".to_string(),
        width: 1280,
        height: 720,
        clear_color: [0.05, 0.06, 0.08, 1.0],
        script_path: Some(script_path),
        run_scripts_on_start: true,
        icon_png: Some(include_bytes!("../../../assets/icon.png")),
    };

    fengine_core::run(config, SandboxGame);
}
