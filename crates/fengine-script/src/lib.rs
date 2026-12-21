use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use fengine_math::Vec3;
use fengine_scene::kinesis::{BehaviorPreset, BoneId};
use fengine_scene::SceneWorld;
use mlua::{Function, Lua, LuaOptions, Result as LuaResult, StdLib, Table, ThreadStatus, VmState};
use thiserror::Error;

const MAX_SCRIPT_SOURCE_BYTES: usize = 1024 * 1024;
const MAX_SCRIPT_MEMORY_BYTES: usize = 64 * 1024 * 1024;
const MAX_SCRIPT_INTERRUPT_CALLS: usize = 100_000;
const MAX_SCRIPT_LOG_LINE_BYTES: usize = 4096;
const MAX_SCRIPT_LOGS_PER_CALLBACK: usize = 64;
const MAX_PENDING_KINESIS_COMMANDS: usize = 4096;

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
    #[error("Script source exceeds the {0}-byte limit")]
    SourceTooLarge(usize),
}

/// Shared log buffer so the debug UI can display Luau script output.
#[derive(Debug, Default, Clone)]
pub struct ScriptLogBuffer {
    pub lines: Arc<Mutex<Vec<String>>>,
}

impl ScriptLogBuffer {
    pub fn push(&self, msg: impl Into<String>) {
        if let Ok(mut guard) = self.lines.lock() {
            let msg = msg.into();
            let mut end = msg.len().min(MAX_SCRIPT_LOG_LINE_BYTES);
            while !msg.is_char_boundary(end) {
                end -= 1;
            }
            guard.push(msg[..end].to_string());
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
    script_env: Table,
    pub logs: ScriptLogBuffer,
    kinesis_queue: Arc<Mutex<Vec<KinesisCommand>>>,
    execution_budget: Arc<AtomicUsize>,
    log_budget: Arc<AtomicUsize>,
    update_disabled: bool,
    pub tick_count: u64,
    pub last_error: Option<String>,
}

impl ScriptEngine {
    pub fn new() -> Result<Self, ScriptError> {
        // Project scripts are untrusted input. Use an explicit safe-library
        // allowlist so neither package loading nor debug facilities are exposed.
        let lua = Lua::new_with(
            StdLib::TABLE
                | StdLib::STRING
                | StdLib::UTF8
                | StdLib::BIT
                | StdLib::MATH
                | StdLib::BUFFER
                | StdLib::VECTOR,
            LuaOptions::default(),
        )?;
        let script_env = lua.create_table()?;
        script_env.set("_G", script_env.clone())?;
        let env_metatable = lua.create_table()?;
        env_metatable.set("__index", lua.globals())?;
        env_metatable.set_readonly(true);
        script_env.set_metatable(Some(env_metatable));
        script_env.set_safeenv(false);
        let logs = ScriptLogBuffer::default();
        let kinesis_queue = Arc::new(Mutex::new(Vec::new()));
        let log_budget = Arc::new(AtomicUsize::new(MAX_SCRIPT_LOGS_PER_CALLBACK));
        Self::register_engine_api(
            &lua,
            logs.clone(),
            kinesis_queue.clone(),
            log_budget.clone(),
        )?;
        lua.sandbox(true)?;
        lua.set_memory_limit(MAX_SCRIPT_MEMORY_BYTES)?;

        let execution_budget = Arc::new(AtomicUsize::new(MAX_SCRIPT_INTERRUPT_CALLS));
        let interrupt_budget = execution_budget.clone();
        lua.set_interrupt(move |_| {
            let remaining = interrupt_budget.fetch_update(
                Ordering::Relaxed,
                Ordering::Relaxed,
                |remaining| Some(remaining.saturating_sub(1)),
            ).unwrap_or(0);
            if remaining == 0 {
                Ok(VmState::Yield)
            } else {
                Ok(VmState::Continue)
            }
        });

        Ok(Self {
            lua,
            script_env,
            logs,
            kinesis_queue,
            execution_budget,
            log_budget,
            update_disabled: false,
            tick_count: 0,
            last_error: None,
        })
    }

    fn register_engine_api(
        lua: &Lua,
        logs: ScriptLogBuffer,
        kinesis_queue: Arc<Mutex<Vec<KinesisCommand>>>,
        log_budget: Arc<AtomicUsize>,
    ) -> LuaResult<()> {
        let engine_table = lua.create_table()?;

        let log_buf = logs.clone();
        let log_limit = log_budget;
        let log_fn = lua.create_function(move |_, msg: mlua::String| {
            let remaining = log_limit.fetch_update(
                Ordering::Relaxed,
                Ordering::Relaxed,
                |remaining| remaining.checked_sub(1),
            );
            if remaining.is_err() {
                return Ok(());
            }
            let bytes = msg.as_bytes();
            let bounded = String::from_utf8_lossy(
                &bytes[..bytes.len().min(MAX_SCRIPT_LOG_LINE_BYTES)],
            );
            log::info!("[Luau] {bounded}");
            log_buf.push(bounded.to_string());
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
                push_kinesis_command(&q, KinesisCommand::Shove {
                        dir: Vec3::new(dx, dy, dz),
                        strength,
                    });
                Ok(())
            })?,
        )?;

        let q = kinesis_queue.clone();
        kinesis_table.set(
            "hit_bone",
            lua.create_function(move |_, (bone_name, ix, iy, iz): (String, f32, f32, f32)| {
                if let Some(bone) = BoneId::from_name(&bone_name) {
                    push_kinesis_command(&q, KinesisCommand::HitBone {
                            bone,
                            impulse: Vec3::new(ix, iy, iz),
                        });
                }
                Ok(())
            })?,
        )?;

        let q = kinesis_queue.clone();
        kinesis_table.set(
            "car_hit",
            lua.create_function(move |_, (dx, dz, speed): (f32, f32, f32)| {
                push_kinesis_command(&q, KinesisCommand::CarHit {
                        dir: Vec3::new(dx, 0.0, dz),
                        speed,
                    });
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
                    push_kinesis_command(&q, KinesisCommand::SetPreset { preset });
                }
                Ok(())
            })?,
        )?;

        let q = kinesis_queue.clone();
        kinesis_table.set(
            "force_get_up",
            lua.create_function(move |_, ()| {
                push_kinesis_command(&q, KinesisCommand::ForceGetUp);
                Ok(())
            })?,
        )?;

        let q = kinesis_queue;
        kinesis_table.set(
            "release_grabs",
            lua.create_function(move |_, ()| {
                push_kinesis_command(&q, KinesisCommand::ReleaseGrabs);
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
        use std::io::Read;
        let mut options = std::fs::OpenOptions::new();
        options.read(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            options.custom_flags(libc::O_NOFOLLOW);
        }
        #[cfg(windows)]
        {
            use std::os::windows::fs::OpenOptionsExt;
            const FILE_FLAG_OPEN_REPARSE_POINT: u32 = 0x0020_0000;
            options.custom_flags(FILE_FLAG_OPEN_REPARSE_POINT);
        }
        let file = options.open(path_ref)
            .map_err(|e| ScriptError::Io(path_ref.display().to_string(), e))?;
        let metadata = file
            .metadata()
            .map_err(|e| ScriptError::Io(path_ref.display().to_string(), e))?;
        if !metadata.is_file() || metadata.file_type().is_symlink() {
            return Err(ScriptError::Io(
                path_ref.display().to_string(),
                std::io::Error::new(std::io::ErrorKind::InvalidData, "script is not a regular file"),
            ));
        }
        let mut source = String::new();
        file.take((MAX_SCRIPT_SOURCE_BYTES + 1) as u64)
            .read_to_string(&mut source)
            .map_err(|e| ScriptError::Io(path_ref.display().to_string(), e))?;
        if source.len() > MAX_SCRIPT_SOURCE_BYTES {
            return Err(ScriptError::SourceTooLarge(MAX_SCRIPT_SOURCE_BYTES));
        }
        self.load_source(&source, path_ref.to_string_lossy().as_ref())
    }

    /// Evaluates Luau source code and calls `on_init()` if present.
    pub fn load_source(&mut self, source: &str, chunk_name: &str) -> Result<(), ScriptError> {
        self.last_error = None;
        self.update_disabled = false;
        if source.len() > MAX_SCRIPT_SOURCE_BYTES {
            return Err(ScriptError::SourceTooLarge(MAX_SCRIPT_SOURCE_BYTES));
        }

        let chunk = match self
            .lua
            .load(source)
            .set_name(chunk_name)
            .set_environment(self.script_env.clone())
            .into_function()
        {
            Ok(chunk) => chunk,
            Err(err) => {
                self.last_error = Some(err.to_string());
                return Err(err.into());
            }
        };
        if let Err(err) = self.run_bounded(chunk, ()) {
            self.last_error = Some(err.to_string());
            return Err(err.into());
        }

        if let Ok(on_init) = self.script_env.get::<Function>("on_init") {
            if let Err(err) = self.run_bounded(on_init, ()) {
                self.last_error = Some(err.to_string());
                return Err(err.into());
            }
        }
        Ok(())
    }

    /// Calls global `on_update(dt)` in Luau if defined.
    pub fn update(&mut self, dt: f32) {
        if self.update_disabled {
            return;
        }
        self.tick_count = self.tick_count.saturating_add(1);
        if let Ok(on_update) = self.script_env.get::<Function>("on_update") {
            if let Err(err) = self.run_bounded(on_update, dt) {
                let msg = err.to_string();
                if msg.contains("script execution budget exceeded")
                    || msg.to_ascii_lowercase().contains("memory")
                {
                    self.update_disabled = true;
                }
                if self.last_error.as_deref() != Some(&msg) {
                    log::error!("[Luau on_update] {msg}");
                    self.last_error = Some(msg);
                }
            }
        }
    }

    fn run_bounded<A>(&self, function: Function, args: A) -> LuaResult<()>
    where
        A: mlua::IntoLuaMulti,
    {
        self.execution_budget
            .store(MAX_SCRIPT_INTERRUPT_CALLS, Ordering::Relaxed);
        self.log_budget
            .store(MAX_SCRIPT_LOGS_PER_CALLBACK, Ordering::Relaxed);
        let thread = self.lua.create_thread(function)?;
        thread.resume::<()>(args)?;
        if thread.status() == ThreadStatus::Resumable {
            return Err(mlua::Error::runtime("script execution budget exceeded"));
        }
        Ok(())
    }
}

fn push_kinesis_command(queue: &Arc<Mutex<Vec<KinesisCommand>>>, command: KinesisCommand) {
    if let Ok(mut guard) = queue.lock() {
        if guard.len() < MAX_PENDING_KINESIS_COMMANDS {
            guard.push(command);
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

    #[test]
    fn untrusted_scripts_cannot_import_host_modules_or_create_coroutines() {
        let mut script = ScriptEngine::new().unwrap();
        assert!(script
            .load_source("return require('host_file')", "blocked_require.luau")
            .is_err());
        assert!(script
            .load_source("return coroutine.create(function() end)", "blocked_coroutine.luau")
            .is_err());
    }

    #[test]
    fn script_environment_allows_callbacks_but_protects_engine_api() {
        let mut script = ScriptEngine::new().unwrap();
        script
            .load_source(
                r#"
                local ticks = 0
                function on_init()
                    engine.log("ready")
                end
                function on_update(dt)
                    ticks += 1
                end
                "#,
                "callbacks.luau",
            )
            .unwrap();
        script.update(0.016);
        assert_eq!(script.logs.snapshot(), vec!["ready"]);
        assert!(script
            .load_source("engine.log = function() end", "mutate_engine.luau")
            .is_err());
    }

    #[test]
    fn runaway_update_is_disabled_after_budget_is_exhausted() {
        let mut script = ScriptEngine::new().unwrap();
        script
            .load_source("function on_update(dt) while true do end end", "runaway_update.luau")
            .unwrap();
        script.update(0.016);
        let ticks_after_timeout = script.tick_count;
        assert!(script.last_error.as_deref().is_some_and(|e| e.contains("execution budget")));
        script.update(0.016);
        assert_eq!(script.tick_count, ticks_after_timeout);
    }

    #[test]
    fn runaway_script_is_interrupted() {
        let mut script = ScriptEngine::new().unwrap();
        let err = script
            .load_source("while true do end", "runaway.luau")
            .expect_err("an infinite loop should exhaust its execution budget");
        assert!(err.to_string().contains("execution budget"));
    }

    #[test]
    fn script_logs_and_command_queue_are_bounded() {
        let logs = ScriptLogBuffer::default();
        logs.push("x".repeat(MAX_SCRIPT_LOG_LINE_BYTES + 10));
        assert_eq!(logs.snapshot()[0].len(), MAX_SCRIPT_LOG_LINE_BYTES);

        let queue = Arc::new(Mutex::new(Vec::new()));
        for _ in 0..MAX_PENDING_KINESIS_COMMANDS + 1 {
            push_kinesis_command(&queue, KinesisCommand::ForceGetUp);
        }
        assert_eq!(queue.lock().unwrap().len(), MAX_PENDING_KINESIS_COMMANDS);
    }

    #[test]
    fn script_source_size_is_checked_before_execution() {
        let mut script = ScriptEngine::new().unwrap();
        let err = script
            .load_source(&"x".repeat(MAX_SCRIPT_SOURCE_BYTES + 1), "large.luau")
            .unwrap_err();
        assert!(matches!(err, ScriptError::SourceTooLarge(MAX_SCRIPT_SOURCE_BYTES)));
    }
}
