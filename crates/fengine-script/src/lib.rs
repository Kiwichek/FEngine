use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use mlua::{Function, Lua, LuaOptions, Result as LuaResult, StdLib, Table, ThreadStatus, VmState};
use thiserror::Error;

const MAX_SCRIPT_SOURCE_BYTES: usize = 1024 * 1024;
const MAX_SCRIPT_MEMORY_BYTES: usize = 64 * 1024 * 1024;
const MAX_SCRIPT_INTERRUPT_CALLS: usize = 100_000;
const MAX_SCRIPT_LOG_LINE_BYTES: usize = 4096;
const MAX_SCRIPT_LOGS_PER_CALLBACK: usize = 64;
const MAX_SCRIPT_TRANSLATION: f32 = 1.0e6;
const MAX_SCRIPT_VELOCITY: f32 = 1.0e4;
const MAX_SCRIPT_FORCE: f32 = 1.0e6;
const MAX_SCRIPT_TORQUE: f32 = 1.0e6;
const MAX_SCRIPT_IMPULSE: f32 = 1.0e4;
const MAX_SCRIPT_JOINT_TARGET: f32 = 1.0e4;
const MAX_SCRIPT_MOTOR_GAIN: f32 = 1.0e6;

#[derive(Debug, Error)]
pub enum ScriptError {
    #[error("Luau runtime error: {0}")]
    Lua(#[from] mlua::Error),
    #[error("Failed to read script {0}: {1}")]
    Io(String, std::io::Error),
    #[error("Script source exceeds the {0}-byte limit")]
    SourceTooLarge(usize),
}

/// Scene mutation queued by Luau (`engine.*`) for the host to apply.
#[derive(Debug, Clone, PartialEq)]
pub enum ScriptCommand {
    SetTranslation { node: String, translation: [f32; 3] },
    SetLinearVelocity { node: String, velocity: [f32; 3] },
    ApplyForce { node: String, force: [f32; 3] },
    ApplyTorque { node: String, torque: [f32; 3] },
    ApplyImpulse { node: String, impulse: [f32; 3] },
    SetJointMotor {
        node: String,
        target_pos: f32,
        target_vel: f32,
        stiffness: f32,
        damping: f32,
        max_force: f32,
    },
}

#[derive(Debug, Default, Clone, Copy)]
struct RlState {
    reward: f32,
    done: bool,
}

fn bounded_script_value(value: f64, limit: f32) -> Option<f32> {
    if value.is_finite() && value.abs() <= f64::from(limit) {
        Some(value as f32)
    } else {
        None
    }
}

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
        self.lines.lock().map(|g| g.clone()).unwrap_or_default()
    }
}

/// Reads a Luau script from a regular, non-symlink file with size limits.
pub fn read_script_source(path: impl AsRef<Path>) -> Result<String, ScriptError> {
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
    let file = options
        .open(path_ref)
        .map_err(|e| ScriptError::Io(path_ref.display().to_string(), e))?;
    let metadata = file
        .metadata()
        .map_err(|e| ScriptError::Io(path_ref.display().to_string(), e))?;
    if !metadata.is_file() || metadata.file_type().is_symlink() {
        return Err(ScriptError::Io(
            path_ref.display().to_string(),
            std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "script is not a regular file",
            ),
        ));
    }
    let mut source = String::new();
    file.take((MAX_SCRIPT_SOURCE_BYTES + 1) as u64)
        .read_to_string(&mut source)
        .map_err(|e| ScriptError::Io(path_ref.display().to_string(), e))?;
    if source.len() > MAX_SCRIPT_SOURCE_BYTES {
        return Err(ScriptError::SourceTooLarge(MAX_SCRIPT_SOURCE_BYTES));
    }
    Ok(source)
}

/// Sandboxed Luau scripting runtime (`mlua`).
pub struct ScriptEngine {
    lua: Lua,
    script_env: Table,
    pub logs: ScriptLogBuffer,
    execution_budget: Arc<AtomicUsize>,
    log_budget: Arc<AtomicUsize>,
    commands: Arc<Mutex<Vec<ScriptCommand>>>,
    rl_state: Arc<Mutex<RlState>>,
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
        let log_budget = Arc::new(AtomicUsize::new(MAX_SCRIPT_LOGS_PER_CALLBACK));
        let commands = Arc::new(Mutex::new(Vec::new()));
        let rl_state = Arc::new(Mutex::new(RlState::default()));
        Self::register_engine_api(
            &lua,
            logs.clone(),
            log_budget.clone(),
            commands.clone(),
            rl_state.clone(),
        )?;
        lua.sandbox(true)?;
        lua.set_memory_limit(MAX_SCRIPT_MEMORY_BYTES)?;

        let execution_budget = Arc::new(AtomicUsize::new(MAX_SCRIPT_INTERRUPT_CALLS));
        let interrupt_budget = execution_budget.clone();
        lua.set_interrupt(move |_| {
            let remaining = interrupt_budget
                .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |remaining| {
                    Some(remaining.saturating_sub(1))
                })
                .unwrap_or(0);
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
            execution_budget,
            log_budget,
            commands,
            rl_state,
            update_disabled: false,
            tick_count: 0,
            last_error: None,
        })
    }

    fn register_engine_api(
        lua: &Lua,
        logs: ScriptLogBuffer,
        log_budget: Arc<AtomicUsize>,
        commands: Arc<Mutex<Vec<ScriptCommand>>>,
        rl_state: Arc<Mutex<RlState>>,
    ) -> LuaResult<()> {
        let engine_table = lua.create_table()?;

        let log_buf = logs.clone();
        let log_limit = log_budget;
        let log_fn = lua.create_function(move |_, msg: mlua::String| {
            let remaining =
                log_limit.fetch_update(Ordering::Relaxed, Ordering::Relaxed, |remaining| {
                    remaining.checked_sub(1)
                });
            if remaining.is_err() {
                return Ok(());
            }
            let bytes = msg.as_bytes();
            let bounded =
                String::from_utf8_lossy(&bytes[..bytes.len().min(MAX_SCRIPT_LOG_LINE_BYTES)]);
            log::info!("[Luau] {bounded}");
            log_buf.push(bounded.to_string());
            Ok(())
        })?;
        engine_table.set("log", log_fn)?;
        engine_table.set("version", "0.1.0")?;

        // RL signals: add_reward(value) accumulates reward, finish_episode(done)
        // marks the episode as over. Exposed on `engine` and as global helpers.
        let reward_state = rl_state.clone();
        let add_reward = lua.create_function(move |_, value: f64| {
            if value.is_finite() {
                if let Ok(mut state) = reward_state.lock() {
                    state.reward += value as f32;
                }
            }
            Ok(())
        })?;
        let done_state = rl_state;
        let finish_episode = lua.create_function(move |_, done: Option<bool>| {
            if let Ok(mut state) = done_state.lock() {
                state.done = done.unwrap_or(true);
            }
            Ok(())
        })?;

        // Scene mutations requested by the script; the host applies them.
        let translation_commands = commands.clone();
        let set_translation =
            lua.create_function(move |_, (name, x, y, z): (String, f64, f64, f64)| {
                let (Some(x), Some(y), Some(z)) = (
                    bounded_script_value(x, MAX_SCRIPT_TRANSLATION),
                    bounded_script_value(y, MAX_SCRIPT_TRANSLATION),
                    bounded_script_value(z, MAX_SCRIPT_TRANSLATION),
                ) else {
                    return Ok(());
                };
                if let Ok(mut queue) = translation_commands.lock() {
                    queue.push(ScriptCommand::SetTranslation {
                        node: name,
                        translation: [x, y, z],
                    });
                }
                Ok(())
            })?;
        let velocity_commands = commands.clone();
        let set_velocity =
            lua.create_function(move |_, (name, x, y, z): (String, f64, f64, f64)| {
                let (Some(x), Some(y), Some(z)) = (
                    bounded_script_value(x, MAX_SCRIPT_VELOCITY),
                    bounded_script_value(y, MAX_SCRIPT_VELOCITY),
                    bounded_script_value(z, MAX_SCRIPT_VELOCITY),
                ) else {
                    return Ok(());
                };
                if let Ok(mut queue) = velocity_commands.lock() {
                    queue.push(ScriptCommand::SetLinearVelocity {
                        node: name,
                        velocity: [x, y, z],
                    });
                }
                Ok(())
            })?;

        macro_rules! vector_command {
            ($rust_name:ident, $lua_name:literal, $variant:ident, $field:ident, $limit:expr) => {
                let $rust_name = {
                    let queue = commands.clone();
                    lua.create_function(move |_, (name, x, y, z): (String, f64, f64, f64)| {
                        let (Some(x), Some(y), Some(z)) = (
                            bounded_script_value(x, $limit),
                            bounded_script_value(y, $limit),
                            bounded_script_value(z, $limit),
                        ) else {
                            return Ok(());
                        };
                        if let Ok(mut queue) = queue.lock() {
                            queue.push(ScriptCommand::$variant {
                                node: name,
                                $field: [x, y, z],
                            });
                        }
                        Ok(())
                    })
                };
                engine_table.set($lua_name, $rust_name)?;
            };
        }
        vector_command!(apply_force, "apply_force", ApplyForce, force, MAX_SCRIPT_FORCE);
        vector_command!(apply_torque, "apply_torque", ApplyTorque, torque, MAX_SCRIPT_TORQUE);
        vector_command!(
            apply_impulse,
            "apply_impulse",
            ApplyImpulse,
            impulse,
            MAX_SCRIPT_IMPULSE
        );

        let motor_commands = commands;
        let set_joint_motor = lua.create_function(
            move |_,
                  (name, target_pos, target_vel, stiffness, damping, max_force): (
                String,
                f64,
                f64,
                f64,
                f64,
                f64,
                f64,
            )| {
                let (Some(target_pos), Some(target_vel)) = (
                    bounded_script_value(target_pos, MAX_SCRIPT_JOINT_TARGET),
                    bounded_script_value(target_vel, MAX_SCRIPT_JOINT_TARGET),
                ) else {
                    return Ok(());
                };
                let (Some(stiffness), Some(damping), Some(max_force)) = (
                    bounded_script_value(stiffness, MAX_SCRIPT_MOTOR_GAIN),
                    bounded_script_value(damping, MAX_SCRIPT_MOTOR_GAIN),
                    bounded_script_value(max_force, MAX_SCRIPT_MOTOR_GAIN),
                ) else {
                    return Ok(());
                };
                if stiffness < 0.0 || damping < 0.0 || max_force < 0.0 {
                    return Ok(());
                }
                if let Ok(mut queue) = motor_commands.lock() {
                    queue.push(ScriptCommand::SetJointMotor {
                        node: name,
                        target_pos,
                        target_vel,
                        stiffness,
                        damping,
                        max_force,
                    });
                }
                Ok(())
            },
        )?;

        engine_table.set("add_reward", add_reward.clone())?;
        engine_table.set("finish_episode", finish_episode.clone())?;
        engine_table.set("set_translation", set_translation)?;
        engine_table.set("set_velocity", set_velocity)?;
        engine_table.set("set_joint_motor", set_joint_motor)?;

        let globals = lua.globals();
        globals.set("add_reward", add_reward)?;
        globals.set("finish_episode", finish_episode)?;
        globals.set("engine", engine_table)?;

        Ok(())
    }

    pub fn load_file(&mut self, path: impl AsRef<Path>) -> Result<(), ScriptError> {
        let path_ref = path.as_ref();
        let source = read_script_source(path_ref)?;
        self.load_source(&source, path_ref.to_string_lossy().as_ref())
    }

    pub fn load_source(&mut self, source: &str, chunk_name: &str) -> Result<(), ScriptError> {
        self.last_error = None;
        self.update_disabled = false;
        if let Ok(mut state) = self.rl_state.lock() {
            *state = RlState::default();
        }
        if let Ok(mut queue) = self.commands.lock() {
            queue.clear();
        }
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

    pub fn update(&mut self, dt: f32) {
        if self.update_disabled {
            return;
        }
        self.tick_count = self.tick_count.saturating_add(1);
        if let Ok(on_update) = self.script_env.get::<Function>("on_update") {
            if let Err(err) = self.run_bounded(on_update, dt) {
                self.handle_callback_error("on_update", err);
            }
        }
    }

    pub fn apply_action(&mut self, actions: &[f32]) {
        let Ok(apply_action) = self.script_env.get::<Function>("apply_action") else {
            return;
        };
        let table = match self.lua.create_table() {
            Ok(table) => table,
            Err(err) => {
                self.handle_callback_error("apply_action", err);
                return;
            }
        };
        for (index, value) in actions.iter().enumerate() {
            if let Err(err) = table.set(index + 1, *value) {
                self.handle_callback_error("apply_action", err);
                return;
            }
        }
        if let Err(err) = self.run_bounded(apply_action, table) {
            self.handle_callback_error("apply_action", err);
        }
    }

    pub fn reset_episode(&mut self) {
        if let Ok(mut state) = self.rl_state.lock() {
            *state = RlState::default();
        }
        if let Ok(on_reset) = self.script_env.get::<Function>("on_reset") {
            if let Err(err) = self.run_bounded(on_reset, ()) {
                self.handle_callback_error("on_reset", err);
            }
        }
    }

    pub fn reward(&self) -> f32 {
        self.rl_state
            .lock()
            .map(|state| state.reward)
            .unwrap_or(0.0)
    }

    pub fn done(&self) -> bool {
        self.rl_state
            .lock()
            .map(|state| state.done)
            .unwrap_or(false)
    }

    pub fn take_commands(&mut self) -> Vec<ScriptCommand> {
        match self.commands.lock() {
            Ok(mut queue) => std::mem::take(&mut *queue),
            Err(poisoned) => std::mem::take(&mut *poisoned.into_inner()),
        }
    }

    fn handle_callback_error(&mut self, label: &str, err: mlua::Error) {
        let msg = err.to_string();
        if msg.contains("script execution budget exceeded")
            || msg.to_ascii_lowercase().contains("memory")
        {
            self.update_disabled = true;
        }
        if self.last_error.as_deref() != Some(&msg) {
            log::error!("[Luau {label}] {msg}");
            self.last_error = Some(msg);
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn untrusted_scripts_cannot_import_host_modules_or_create_coroutines() {
        let mut script = ScriptEngine::new().unwrap();
        assert!(script
            .load_source("return require('host_file')", "blocked_require.luau")
            .is_err());
        assert!(script
            .load_source(
                "return coroutine.create(function() end)",
                "blocked_coroutine.luau"
            )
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
            .load_source(
                "function on_update(dt) while true do end end",
                "runaway_update.luau",
            )
            .unwrap();
        script.update(0.016);
        let ticks_after_timeout = script.tick_count;
        assert!(script
            .last_error
            .as_deref()
            .is_some_and(|e| e.contains("execution budget")));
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
    fn script_logs_are_bounded() {
        let logs = ScriptLogBuffer::default();
        logs.push("x".repeat(MAX_SCRIPT_LOG_LINE_BYTES + 10));
        assert_eq!(logs.snapshot()[0].len(), MAX_SCRIPT_LOG_LINE_BYTES);
    }

    #[test]
    fn script_source_size_is_checked_before_execution() {
        let mut script = ScriptEngine::new().unwrap();
        let err = script
            .load_source(&"x".repeat(MAX_SCRIPT_SOURCE_BYTES + 1), "large.luau")
            .unwrap_err();
        assert!(matches!(
            err,
            ScriptError::SourceTooLarge(MAX_SCRIPT_SOURCE_BYTES)
        ));
    }

    #[test]
    fn rl_callbacks_apply_actions_and_track_reward_and_done() {
        let mut script = ScriptEngine::new().unwrap();
        script
            .load_source(
                r#"
                last_power = 0
                function on_reset()
                    last_power = 0
                end
                function apply_action(actions)
                    last_power = actions[1] or 0
                    add_reward(actions[2] or 0)
                    if actions[3] == 1 then
                        finish_episode(true)
                    end
                end
                "#,
                "rl.luau",
            )
            .unwrap();

        script.apply_action(&[0.25, 1.5, 0.0]);
        assert!((script.reward() - 1.5).abs() < 1e-6);
        assert!(!script.done());
        assert_eq!(script.script_env.get::<f32>("last_power").unwrap(), 0.25);

        script.apply_action(&[0.75, 0.5, 1.0]);
        assert!((script.reward() - 2.0).abs() < 1e-6);
        assert!(script.done());
        assert_eq!(script.script_env.get::<f32>("last_power").unwrap(), 0.75);

        script.reset_episode();
        assert_eq!(script.reward(), 0.0);
        assert!(!script.done());
        assert_eq!(script.script_env.get::<f32>("last_power").unwrap(), 0.0);
    }

    #[test]
    fn rl_helpers_are_available_on_engine_table_and_as_globals() {
        let mut script = ScriptEngine::new().unwrap();
        script
            .load_source(
                r#"
                function on_update(dt)
                    engine.add_reward(0.5)
                    engine.finish_episode(false)
                end
                function apply_action(actions)
                    add_reward(actions[1])
                end
                "#,
                "rl_helpers.luau",
            )
            .unwrap();
        script.update(0.016);
        assert!((script.reward() - 0.5).abs() < 1e-6);
        assert!(!script.done());
        script.apply_action(&[0.25]);
        assert!((script.reward() - 0.75).abs() < 1e-6);
    }

    #[test]
    fn rl_scene_commands_are_queued_and_bounds_checked() {
        let mut script = ScriptEngine::new().unwrap();
        script
            .load_source(
                r#"
                function apply_action(actions)
                    engine.set_translation("Car", actions[1], 1.0, -2.0)
                    engine.set_velocity("Car", 0.0, 0.0, actions[2])
                    engine.set_translation("TooFar", 1.0e300, 0.0, 0.0)
                    engine.set_velocity("TooFast", 1.0e9, 0.0, 0.0)
                end
                "#,
                "commands.luau",
            )
            .unwrap();
        script.apply_action(&[3.0, 4.0]);
        assert_eq!(
            script.take_commands(),
            vec![
                ScriptCommand::SetTranslation {
                    node: "Car".into(),
                    translation: [3.0, 1.0, -2.0],
                },
                ScriptCommand::SetLinearVelocity {
                    node: "Car".into(),
                    velocity: [0.0, 0.0, 4.0],
                },
            ]
        );
        assert!(script.take_commands().is_empty());
    }

    #[test]
    fn rl_lifecycle_callbacks_are_optional() {
        let mut script = ScriptEngine::new().unwrap();
        script
            .load_source("function on_update(dt) end", "no_rl.luau")
            .unwrap();
        script.apply_action(&[1.0, 2.0]);
        script.reset_episode();
        assert_eq!(script.reward(), 0.0);
        assert!(!script.done());
    }

    #[test]
    fn physics_commands_are_queued_and_bounds_checked() {
        let mut script = ScriptEngine::new().unwrap();
        script
            .load_source(
                r#"
                function apply_action(actions)
                    engine.apply_force("Box", 1.0, 2.0, 3.0)
                    engine.apply_torque("Box", 0.5, 0.0, -0.5)
                    engine.apply_impulse("Box", 0.0, 5.0, 0.0)
                    engine.set_joint_motor("Arm", 1.5, 0.0, 25.0, 2.0, 100.0)
                    engine.apply_force("Bad", 1.0e12, 0.0, 0.0)
                    engine.apply_torque("Bad", 0.0, 1.0e12, 0.0)
                    engine.apply_impulse("Bad", 0.0, 1.0e9, 0.0)
                    engine.set_joint_motor("Bad", 0.0, 0.0, -1.0, 0.0, 1.0)
                    engine.set_joint_motor("Bad", 0.0, 0.0, 1.0, 1.0, 1.0e9)
                end
                "#,
                "physics_commands.luau",
            )
            .unwrap();
        script.apply_action(&[]);
        assert_eq!(
            script.take_commands(),
            vec![
                ScriptCommand::ApplyForce {
                    node: "Box".into(),
                    force: [1.0, 2.0, 3.0],
                },
                ScriptCommand::ApplyTorque {
                    node: "Box".into(),
                    torque: [0.5, 0.0, -0.5],
                },
                ScriptCommand::ApplyImpulse {
                    node: "Box".into(),
                    impulse: [0.0, 5.0, 0.0],
                },
                ScriptCommand::SetJointMotor {
                    node: "Arm".into(),
                    target_pos: 1.5,
                    target_vel: 0.0,
                    stiffness: 25.0,
                    damping: 2.0,
                    max_force: 100.0,
                },
            ]
        );
    }
}
