use std::path::Path;
use std::sync::{Arc, Mutex};

use fengine_math::Vec3;
use fengine_scene::kinesis::{BehaviorPreset, BoneId};
use fengine_scene::SceneWorld;
use mlua::{Function, Lua, Result as LuaResult};
use thiserror::Error;

/// Deferred Kinesis active-ragdoll command queued from Luau scripts.
#[derive(Debug, Clone)]
pub enum KinesisCommand {
    Shove { dir: Vec3, strength: f32 },
    HitBone { bone: BoneId, impulse: Vec3 },
    CarHit { dir: Vec3, speed: f32 },
    SetPreset { preset: BehaviorPreset },
    ForceGetUp,
    ReleaseGrabs,
}

#[derive(Debug, Error)]
pub enum ScriptError {
    #[error("Luau runtime error: {0}")]
    Lua(#[from] mlua::Error),
    #[error("Failed to read script {0}: {1}")]
    Io(String, std::io::Error),
}

/// Shared log buffer so the debug UI can display Luau script output.
#[derive(Debug, Default, Clone)]
pub struct ScriptLogBuffer {
    pub lines: Arc<Mutex<Vec<String>>>,
}

impl ScriptLogBuffer {
    pub fn push(&self, msg: impl Into<String>) {
        if let Ok(mut guard) = self.lines.lock() {
            guard.push(msg.into());
            if guard.len() > 200 {
                let overflow = guard.len() - 200;
                guard.drain(0..overflow);
            }
        }
    }

    pub fn snapshot(&self) -> Vec<String> {
        self.lines
            .lock()
            .map(|g| g.clone())
            .unwrap_or_default()
    }
}

/// Luau scripting runtime powered by `mlua`.
pub struct ScriptEngine {
    lua: Lua,
    pub logs: ScriptLogBuffer,
    kinesis_queue: Arc<Mutex<Vec<KinesisCommand>>>,
    pub tick_count: u64,
    pub last_error: Option<String>,
}

impl ScriptEngine {
    pub fn new() -> Result<Self, ScriptError> {
        let lua = Lua::new();
        let logs = ScriptLogBuffer::default();
        let kinesis_queue = Arc::new(Mutex::new(Vec::new()));
        Self::register_engine_api(&lua, logs.clone(), kinesis_queue.clone())?;

        Ok(Self {
            lua,
            logs,
            kinesis_queue,
            tick_count: 0,
            last_error: None,
        })
    }

    fn register_engine_api(
        lua: &Lua,
        logs: ScriptLogBuffer,
        kinesis_queue: Arc<Mutex<Vec<KinesisCommand>>>,
    ) -> LuaResult<()> {
        let engine_table = lua.create_table()?;

        let log_buf = logs.clone();
        let log_fn = lua.create_function(move |_, msg: String| {
            log::info!("[Luau] {msg}");
            log_buf.push(msg);
            Ok(())
        })?;
        engine_table.set("log", log_fn)?;
        engine_table.set("version", "0.1.0")?;

        lua.globals().set("engine", engine_table)?;

        let kinesis_table = lua.create_table()?;

        let q = kinesis_queue.clone();
        kinesis_table.set(
            "shove",
            lua.create_function(move |_, (dx, dy, dz, strength): (f32, f32, f32, f32)| {
                if let Ok(mut guard) = q.lock() {
                    guard.push(KinesisCommand::Shove {
                        dir: Vec3::new(dx, dy, dz),
                        strength,
                    });
                }
                Ok(())
            })?,
        )?;

        let q = kinesis_queue.clone();
        kinesis_table.set(
            "hit_bone",
            lua.create_function(move |_, (bone_name, ix, iy, iz): (String, f32, f32, f32)| {
                if let Some(bone) = BoneId::from_name(&bone_name) {
                    if let Ok(mut guard) = q.lock() {
                        guard.push(KinesisCommand::HitBone {
                            bone,
                            impulse: Vec3::new(ix, iy, iz),
                        });
                    }
                }
                Ok(())
            })?,
        )?;

        let q = kinesis_queue.clone();
        kinesis_table.set(
            "car_hit",
            lua.create_function(move |_, (dx, dz, speed): (f32, f32, f32)| {
                if let Ok(mut guard) = q.lock() {
                    guard.push(KinesisCommand::CarHit {
                        dir: Vec3::new(dx, 0.0, dz),
                        speed,
                    });
                }
                Ok(())
            })?,
        )?;

        let q = kinesis_queue.clone();
        kinesis_table.set(
            "set_preset",
            lua.create_function(move |_, name: String| {
                let preset = match name.to_ascii_lowercase().as_str() {
                    "drunk" => Some(BehaviorPreset::Drunk),
                    "aggressive" => Some(BehaviorPreset::Aggressive),
                    "injured" => Some(BehaviorPreset::Injured),
                    "limp" => Some(BehaviorPreset::Limp),
                    "normal" => Some(BehaviorPreset::Normal),
                    _ => None,
                };
                if let Some(preset) = preset {
                    if let Ok(mut guard) = q.lock() {
                        guard.push(KinesisCommand::SetPreset { preset });
                    }
                }
                Ok(())
            })?,
        )?;

        let q = kinesis_queue.clone();
        kinesis_table.set(
            "force_get_up",
            lua.create_function(move |_, ()| {
                if let Ok(mut guard) = q.lock() {
                    guard.push(KinesisCommand::ForceGetUp);
                }
                Ok(())
            })?,
        )?;

        let q = kinesis_queue;
        kinesis_table.set(
            "release_grabs",
            lua.create_function(move |_, ()| {
                if let Ok(mut guard) = q.lock() {
                    guard.push(KinesisCommand::ReleaseGrabs);
                }
                Ok(())
            })?,
        )?;

        lua.globals().set("kinesis", kinesis_table)?;
        Ok(())
    }

    /// Drains any pending Luau `kinesis.*` commands and executes them on `scene`.
    pub fn apply_kinesis_commands(&self, scene: &mut SceneWorld) {
        let cmds: Vec<KinesisCommand> = self
            .kinesis_queue
            .lock()
            .map(|mut g| g.drain(..).collect())
            .unwrap_or_default();
        for cmd in cmds {
            match cmd {
                KinesisCommand::Shove { dir, strength } => {
                    scene.shove_ragdoll(None, dir, strength);
                }
                KinesisCommand::HitBone { bone, impulse } => {
                    scene.hit_ragdoll_bone(None, bone, impulse, None);
                }
                KinesisCommand::CarHit { dir, speed } => {
                    scene.car_hit_ragdoll(None, dir, speed);
                }
                KinesisCommand::SetPreset { preset } => {
                    scene.set_ragdoll_preset(None, preset);
                }
                KinesisCommand::ForceGetUp => {
                    scene.force_ragdoll_get_up(None);
                }
                KinesisCommand::ReleaseGrabs => {
                    scene.release_ragdoll_grabs(None);
                }
            }
        }
    }

    /// Loads and executes a Luau file, then invokes global `on_init()` if defined.
    pub fn load_file(&mut self, path: impl AsRef<Path>) -> Result<(), ScriptError> {
        let path_ref = path.as_ref();
        let source = std::fs::read_to_string(path_ref)
            .map_err(|e| ScriptError::Io(path_ref.display().to_string(), e))?;
        self.load_source(&source, path_ref.to_string_lossy().as_ref())
    }

    /// Evaluates Luau source code and calls `on_init()` if present.
    pub fn load_source(&mut self, source: &str, chunk_name: &str) -> Result<(), ScriptError> {
        self.last_error = None;
        if let Err(err) = self.lua.load(source).set_name(chunk_name).exec() {
            self.last_error = Some(err.to_string());
            return Err(err.into());
        }

        if let Ok(on_init) = self.lua.globals().get::<Function>("on_init") {
            if let Err(err) = on_init.call::<()>(()) {
                self.last_error = Some(err.to_string());
                return Err(err.into());
            }
        }
        Ok(())
    }

    /// Calls global `on_update(dt)` in Luau if defined.
    pub fn update(&mut self, dt: f32) {
        self.tick_count += 1;
        if let Ok(on_update) = self.lua.globals().get::<Function>("on_update") {
            if let Err(err) = on_update.call::<()>(dt) {
                let msg = err.to_string();
                if self.last_error.as_deref() != Some(&msg) {
                    log::error!("[Luau on_update] {msg}");
                    self.last_error = Some(msg);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use fengine_scene::kinesis::BehaviorPreset;
    use fengine_scene::{PhysicsBodyType, PhysicsComponent, RagdollComponent};

    #[test]
    fn test_luau_kinesis_bindings_drive_scene_ragdoll() {
        let mut world = SceneWorld::new();
        let ground = world.spawn_node("Ground", None);
        if let Some(n) = world.nodes.get_mut(ground) {
            n.physics = Some(PhysicsComponent {
                body_type: PhysicsBodyType::Static,
                half_extents: Vec3::new(10.0, 0.5, 10.0),
                ..Default::default()
            });
            n.transform.translation = Vec3::new(0.0, -0.5, 0.0);
        }
        let actor = world.spawn_node("Actor", None);
        if let Some(n) = world.nodes.get_mut(actor) {
            n.ragdoll = Some(RagdollComponent::default());
        }
        world.rebuild_physics();

        let mut script = ScriptEngine::new().unwrap();
        script
            .load_source(
                r#"
                function on_init()
                    kinesis.set_preset("Drunk")
                    kinesis.shove(1.0, 0.0, 0.2, 85.0)
                    kinesis.hit_bone("LeftShin", 0.0, 0.0, 25.0)
                end
                "#,
                "test_kinesis.luau",
            )
            .unwrap();

        script.apply_kinesis_commands(&mut world);
        for _ in 0..10 {
            world.step_physics(1.0 / 60.0);
        }

        let ch = world.ragdolls.get(&actor).unwrap();
        assert_eq!(ch.config.preset, BehaviorPreset::Drunk);
        assert!(ch.debug.com.y.is_finite());
    }
}
