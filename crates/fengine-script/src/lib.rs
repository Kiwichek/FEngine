use std::path::Path;
use std::sync::{Arc, Mutex};

use mlua::{Function, Lua, Result as LuaResult};
use thiserror::Error;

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
    pub tick_count: u64,
    pub last_error: Option<String>,
}

impl ScriptEngine {
    pub fn new() -> Result<Self, ScriptError> {
        let lua = Lua::new();
        let logs = ScriptLogBuffer::default();
        Self::register_engine_api(&lua, logs.clone())?;

        Ok(Self {
            lua,
            logs,
            tick_count: 0,
            last_error: None,
        })
    }

    fn register_engine_api(lua: &Lua, logs: ScriptLogBuffer) -> LuaResult<()> {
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
        Ok(())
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
