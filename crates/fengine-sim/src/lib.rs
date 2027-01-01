//! Headless simulation core: scene graph, physics, animations, and Luau scripts.

use std::path::Path;

use fengine_math::Vec3;
use fengine_scene::{NodeId, SceneError, SceneSnapshot, SceneWorld};
use fengine_script::{read_script_source, ScriptCommand, ScriptEngine, ScriptError};
use thiserror::Error;

/// Fixed 60 Hz timestep.
pub const FIXED_DT: f32 = 1.0 / 60.0;

#[derive(Debug, Error)]
pub enum SimError {
    #[error(transparent)]
    Script(#[from] ScriptError),
    #[error(transparent)]
    Scene(#[from] SceneError),
}

#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct StepReport {
    pub tick: u64,
    pub elapsed: f64,
    pub scripts_ran: bool,
    pub animations_ran: bool,
    pub physics_ran: bool,
    pub rejected: bool,
}

/// Render-free simulation world (`Send`, not `Sync`).
pub struct World {
    pub scene: SceneWorld,
    pub script: ScriptEngine,
    pub physics_paused: bool,
    pub scripts_paused: bool,
    tick: u64,
    elapsed: f64,
    initial_scene: SceneSnapshot,
}

impl World {
    pub fn new() -> Result<Self, ScriptError> {
        Ok(Self::from_parts(SceneWorld::new(), ScriptEngine::new()?))
    }

    pub fn with_scene(scene: SceneWorld) -> Result<Self, ScriptError> {
        Ok(Self::from_parts(scene, ScriptEngine::new()?))
    }

    fn from_parts(scene: SceneWorld, script: ScriptEngine) -> Self {
        let initial_scene = scene.snapshot();
        Self {
            scene,
            script,
            physics_paused: false,
            scripts_paused: false,
            tick: 0,
            elapsed: 0.0,
            initial_scene,
        }
    }

    /// Updates the snapshot restored by [`World::reset_episode`].
    pub fn capture_initial_state(&mut self) {
        self.initial_scene = self.scene.snapshot();
    }

    pub fn tick(&self) -> u64 {
        self.tick
    }

    pub fn elapsed(&self) -> f64 {
        self.elapsed
    }

    pub fn load_scene_file(&mut self, path: impl AsRef<Path>) -> Result<(), SceneError> {
        self.scene.load_json(path)
    }

    pub fn load_script_file(&mut self, path: impl AsRef<Path>) -> Result<(), ScriptError> {
        self.script.load_file(path)
    }

    /// Steps scripts, animations, and physics by `dt` seconds. Rejects non-finite or `<= 0` deltas.
    pub fn step(&mut self, dt: f32) -> StepReport {
        if !dt.is_finite() || dt <= 0.0 {
            return StepReport {
                tick: self.tick,
                elapsed: self.elapsed,
                rejected: true,
                ..StepReport::default()
            };
        }

        let mut report = StepReport {
            tick: self.tick,
            elapsed: self.elapsed,
            ..StepReport::default()
        };

        if !self.scripts_paused {
            self.script.update(dt);
            report.scripts_ran = true;
            let commands = self.script.take_commands();
            self.apply_script_commands(&commands);
        }
        // Animations keep running even while physics or scripts are paused.
        self.scene.update_animations(dt);
        report.animations_ran = true;
        if !self.physics_paused {
            self.scene.step_physics(dt);
            report.physics_ran = true;
        }

        self.tick = self.tick.saturating_add(1);
        self.elapsed += f64::from(dt);
        report.tick = self.tick;
        report.elapsed = self.elapsed;
        report
    }

    /// Flat observation vector for one node (state extractor values + raycast distances).
    pub fn observe(&self, node_id: NodeId) -> Vec<f32> {
        self.scene.observation(node_id)
    }

    /// Concatenates [`World::observe`] for every enabled non-root node with sensors.
    pub fn observe_all(&self) -> Vec<f32> {
        let mut out = Vec::new();
        for (id, node) in self.scene.nodes.iter() {
            if id == self.scene.root || !node.enabled {
                continue;
            }
            if node.raycast_sensor.is_some() || node.state_extractor.is_some() {
                out.extend(self.scene.observation(id));
            }
        }
        out
    }

    pub fn apply_action(&mut self, actions: &[f32]) {
        self.script.apply_action(actions);
        let commands = self.script.take_commands();
        self.apply_script_commands(&commands);
    }

    pub fn reward(&self) -> f32 {
        self.script.reward()
    }

    pub fn done(&self) -> bool {
        self.script.done()
    }

    /// Restores the initial scene, clears episode state, and invokes `on_reset()`.
    pub fn reset_episode(&mut self) {
        if let Err(err) = self.scene.try_restore(self.initial_scene.clone()) {
            log::error!("Failed to restore the initial scene on episode reset: {err}");
        }
        self.tick = 0;
        self.elapsed = 0.0;
        self.script.reset_episode();
        let commands = self.script.take_commands();
        self.apply_script_commands(&commands);
        self.scene.refresh_queries();
    }

    fn apply_script_commands(&mut self, commands: &[ScriptCommand]) {
        for command in commands {
            match command {
                ScriptCommand::SetTranslation { node, translation } => {
                    if !self
                        .scene
                        .set_node_translation_by_name(node, Vec3::from_array(*translation))
                    {
                        log::debug!("Script command ignored: cannot move node '{node}'");
                    }
                }
                ScriptCommand::SetLinearVelocity { node, velocity } => {
                    if !self
                        .scene
                        .set_node_linear_velocity_by_name(node, Vec3::from_array(*velocity))
                    {
                        log::debug!("Script command ignored: cannot set velocity of '{node}'");
                    }
                }
            }
        }
    }

    /// Steps with fixed `dt` until `seconds` have elapsed. Returns the step count.
    pub fn advance(&mut self, seconds: f32, dt: f32) -> u64 {
        if !dt.is_finite() || dt <= 0.0 || !seconds.is_finite() || seconds <= 0.0 {
            return 0;
        }
        let count = (seconds / dt).round();
        if !count.is_finite() || count < 1.0 {
            return 0;
        }
        let steps = count.min(u32::MAX as f32) as u64;
        for _ in 0..steps {
            self.step(dt);
        }
        steps
    }
}

/// Reusable, thread-safe (`Send + Sync`) recipe for spawning identical [`World`]s.
#[derive(Debug, Clone)]
pub struct Scenario {
    scene: SceneSnapshot,
    scripts: Vec<ScriptSource>,
}

#[derive(Debug, Clone)]
struct ScriptSource {
    name: String,
    source: String,
}

impl Scenario {
    pub fn empty() -> Self {
        Self {
            scene: SceneWorld::new().snapshot(),
            scripts: Vec::new(),
        }
    }

    pub fn from_scene(scene: &SceneWorld) -> Self {
        Self {
            scene: scene.snapshot(),
            scripts: Vec::new(),
        }
    }

    pub fn from_scene_file(scene_path: impl AsRef<Path>) -> Result<Self, SimError> {
        let mut scene = SceneWorld::new();
        scene.load_json(scene_path)?;
        Ok(Self::from_scene(&scene))
    }

    pub fn add_script_file(&mut self, path: impl AsRef<Path>) -> Result<(), SimError> {
        let path_ref = path.as_ref();
        let source = read_script_source(path_ref)?;
        self.scripts.push(ScriptSource {
            name: path_ref.to_string_lossy().into_owned(),
            source,
        });
        Ok(())
    }

    pub fn add_script_source(&mut self, name: impl Into<String>, source: impl Into<String>) {
        self.scripts.push(ScriptSource {
            name: name.into(),
            source: source.into(),
        });
    }

    pub fn with_script_source(
        mut self,
        name: impl Into<String>,
        source: impl Into<String>,
    ) -> Self {
        self.add_script_source(name, source);
        self
    }

    pub fn scene_snapshot(&self) -> &SceneSnapshot {
        &self.scene
    }

    pub fn spawn(&self) -> Result<World, SimError> {
        let mut scene = SceneWorld::new();
        scene.try_restore(self.scene.clone())?;
        let mut script = ScriptEngine::new()?;
        for entry in &self.scripts {
            script.load_source(&entry.source, &entry.name)?;
        }
        Ok(World::from_parts(scene, script))
    }
}

impl Default for Scenario {
    fn default() -> Self {
        Self::empty()
    }
}
