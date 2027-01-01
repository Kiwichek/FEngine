//! Python bindings (`import fengine`) exposing a parallel vectorised `VecEnv`.

use std::path::{Path, PathBuf};

use numpy::{PyArray1, PyArray2, PyArrayMethods, PyReadonlyArray2, PyUntypedArrayMethods};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use rayon::prelude::*;
use serde::Deserialize;

use fengine_math::Vec3;
use fengine_sim::{Scenario, World};

const MAX_MANIFEST_BYTES: usize = 1024 * 1024;

#[derive(Debug, Deserialize)]
struct ProjectManifest {
    #[serde(default)]
    default_scene: String,
    #[serde(default)]
    entry_script: String,
}

fn read_bounded(path: &Path, limit: usize) -> Result<String, String> {
    let metadata =
        std::fs::metadata(path).map_err(|error| format!("{}: {error}", path.display()))?;
    if !metadata.is_file() {
        return Err(format!("{} is not a regular file", path.display()));
    }
    if metadata.len() > limit as u64 {
        return Err(format!("{} exceeds the {limit}-byte limit", path.display()));
    }
    std::fs::read_to_string(path).map_err(|error| format!("{}: {error}", path.display()))
}

/// Resolves a relative manifest path under `root`, rejecting escapes.
fn resolve_project_file(root: &Path, relative: &str) -> Result<PathBuf, String> {
    if relative.is_empty() || relative.contains('\0') {
        return Err("project path is empty or contains NUL".into());
    }
    let rel = Path::new(relative);
    if rel.is_absolute()
        || rel
            .components()
            .any(|component| !matches!(component, std::path::Component::Normal(_)))
    {
        return Err(format!("unsafe project path: {relative}"));
    }
    let candidate = root.join(rel);
    let canonical = candidate
        .canonicalize()
        .map_err(|error| format!("{}: {error}", candidate.display()))?;
    if !canonical.starts_with(root) {
        return Err(format!("path escapes the project root: {relative}"));
    }
    if !canonical.is_file() {
        return Err(format!("{} is not a regular file", canonical.display()));
    }
    Ok(canonical)
}

fn load_project_scenario(project_path: &Path) -> Result<Scenario, String> {
    let fproj = if project_path.is_dir() {
        project_path.join("project.fproj")
    } else {
        project_path.to_path_buf()
    };
    let fproj = fproj
        .canonicalize()
        .map_err(|error| format!("{}: {error}", fproj.display()))?;
    let root = fproj
        .parent()
        .ok_or_else(|| format!("{} has no parent directory", fproj.display()))?
        .to_path_buf();

    let text = read_bounded(&fproj, MAX_MANIFEST_BYTES)?;
    let manifest: ProjectManifest = serde_json::from_str(&text)
        .map_err(|error| format!("invalid project manifest: {error}"))?;
    if manifest.default_scene.trim().is_empty() {
        return Err("project manifest has no default_scene".into());
    }

    let scene_path = resolve_project_file(&root, &manifest.default_scene)?;
    let mut scenario = Scenario::from_scene_file(&scene_path).map_err(|error| error.to_string())?;
    if !manifest.entry_script.trim().is_empty() {
        let script_path = resolve_project_file(&root, &manifest.entry_script)?;
        scenario
            .add_script_file(&script_path)
            .map_err(|error| error.to_string())?;
    }
    Ok(scenario)
}

fn fill_observation(world: &World, row: &mut [f32]) {
    let obs = world.observe_all();
    let len = obs.len().min(row.len());
    row[..len].copy_from_slice(&obs[..len]);
    if len < row.len() {
        row[len..].fill(0.0);
    }
}

fn obs_to_numpy<'py>(
    py: Python<'py>,
    buffer: Vec<f32>,
    num_envs: usize,
    obs_dim: usize,
) -> PyResult<Bound<'py, PyArray2<f32>>> {
    let flat = PyArray1::from_vec(py, buffer);
    flat.reshape([num_envs, obs_dim])
        .map_err(|error| PyRuntimeError::new_err(error.to_string()))
}

/// Pool of `num_envs` independent worlds stepped in parallel with rayon (GIL released).
#[pyclass(name = "VecEnv", module = "fengine")]
struct PyVecEnv {
    worlds: Vec<World>,
    obs_dim: usize,
    action_dim: Option<usize>,
    dt: f32,
    num_envs: usize,
    prev_reward: Vec<f32>,
    frame_skip: usize,
    max_episode_steps: Option<usize>,
    episode_steps: Vec<usize>,
}

#[pymethods]
impl PyVecEnv {
    /// Creates a `VecEnv` from a `project.fproj` path or its containing directory.
    #[new]
    #[pyo3(signature = (project_path, num_envs = 1, dt = 1.0 / 60.0, frame_skip = 1, max_episode_steps = None, seed = None))]
    fn new(
        project_path: &str,
        num_envs: usize,
        dt: f32,
        frame_skip: usize,
        max_episode_steps: Option<usize>,
        seed: Option<u64>,
    ) -> PyResult<Self> {
        if num_envs == 0 {
            return Err(PyValueError::new_err("num_envs must be at least 1"));
        }
        if !dt.is_finite() || dt <= 0.0 {
            return Err(PyValueError::new_err("dt must be a finite positive number"));
        }
        if frame_skip == 0 {
            return Err(PyValueError::new_err("frame_skip must be at least 1"));
        }
        if max_episode_steps == Some(0) {
            return Err(PyValueError::new_err(
                "max_episode_steps must be at least 1",
            ));
        }

        let scenario =
            load_project_scenario(Path::new(project_path)).map_err(|m| PyValueError::new_err(m))?;

        let spawned: Result<Vec<World>, String> = (0..num_envs)
            .into_par_iter()
            .map(|_| scenario.spawn().map_err(|error| error.to_string()))
            .collect();
        let mut worlds = spawned.map_err(|m| PyRuntimeError::new_err(m))?;

        let obs_dim = worlds.first().map_or(0, |world| world.observe_all().len());
        if obs_dim == 0 {
            return Err(PyValueError::new_err(
                "the scene produced 0 observations: add Raycast Sensor and/or State Extractor components to the observed nodes",
            ));
        }

        if let Some(base_seed) = seed {
            for (index, world) in worlds.iter_mut().enumerate() {
                world.set_seed(base_seed.wrapping_add(index as u64));
            }
        }

        worlds
            .par_iter_mut()
            .for_each(|world| world.reset_episode());
        let prev_reward = worlds.par_iter().map(|world| world.reward()).collect();

        Ok(Self {
            worlds,
            obs_dim,
            action_dim: None,
            dt,
            num_envs,
            prev_reward,
            frame_skip,
            max_episode_steps,
            episode_steps: vec![0; num_envs],
        })
    }

    #[getter]
    fn num_envs(&self) -> usize {
        self.num_envs
    }

    #[getter]
    fn obs_dim(&self) -> usize {
        self.obs_dim
    }

    #[getter]
    fn action_dim(&self) -> Option<usize> {
        self.action_dim
    }

    #[getter]
    fn dt(&self) -> f32 {
        self.dt
    }

    #[getter]
    fn frame_skip(&self) -> usize {
        self.frame_skip
    }

    #[getter]
    fn max_episode_steps(&self) -> Option<usize> {
        self.max_episode_steps
    }

    /// Resets all worlds and returns `(num_envs, obs_dim)` float32 observations.
    /// When `seed` is given, env `i` is seeded with `seed.wrapping_add(i)`.
    #[pyo3(signature = (seed = None))]
    fn reset<'py>(
        &mut self,
        py: Python<'py>,
        seed: Option<u64>,
    ) -> PyResult<Bound<'py, PyArray2<f32>>> {
        let num_envs = self.num_envs;
        let obs_dim = self.obs_dim;
        let mut obs_buf = vec![0.0f32; num_envs * obs_dim];
        let mut prev_reward = std::mem::take(&mut self.prev_reward);
        let mut episode_steps = std::mem::take(&mut self.episode_steps);
        let worlds = &mut self.worlds;
        let (obs_buf, prev_reward, episode_steps) = py.detach(move || {
            worlds
                .par_iter_mut()
                .zip(obs_buf.par_chunks_mut(obs_dim))
                .zip(prev_reward.par_iter_mut())
                .zip(episode_steps.par_iter_mut())
                .enumerate()
                .for_each(
                    |(index, (((world, row), prev_slot), steps_slot))| {
                        if let Some(base_seed) = seed {
                            world.set_seed(base_seed.wrapping_add(index as u64));
                        }
                        world.reset_episode();
                        *prev_slot = world.reward();
                        *steps_slot = 0;
                        fill_observation(world, row);
                    },
                );
            (obs_buf, prev_reward, episode_steps)
        });
        self.prev_reward = prev_reward;
        self.episode_steps = episode_steps;
        obs_to_numpy(py, obs_buf, num_envs, obs_dim)
    }

    /// Steps all worlds with `(num_envs, action_dim)` float32 actions;
    /// auto-resets envs that terminate or truncate.
    #[pyo3(signature = (actions, frame_skip = None))]
    fn step<'py>(
        &mut self,
        py: Python<'py>,
        actions: PyReadonlyArray2<'py, f32>,
        frame_skip: Option<usize>,
    ) -> PyResult<(
        Bound<'py, PyArray2<f32>>,
        Bound<'py, PyArray1<f32>>,
        Bound<'py, PyArray1<bool>>,
    )> {
        let frame_skip = self.resolve_frame_skip(frame_skip)?;
        let (obs_buf, reward_buf, terminated, truncated) =
            self.step_raw(py, actions, frame_skip)?;
        let dones: Vec<bool> = terminated
            .iter()
            .zip(&truncated)
            .map(|(t, tr)| *t || *tr)
            .collect();
        let observations = obs_to_numpy(py, obs_buf, self.num_envs, self.obs_dim)?;
        let rewards = PyArray1::from_vec(py, reward_buf);
        let dones = PyArray1::from_vec(py, dones);
        Ok((observations, rewards, dones))
    }

    /// Gymnasium-style step returning `(obs, rewards, terminated, truncated)`.
    #[pyo3(signature = (actions, frame_skip = None))]
    fn step_gym<'py>(
        &mut self,
        py: Python<'py>,
        actions: PyReadonlyArray2<'py, f32>,
        frame_skip: Option<usize>,
    ) -> PyResult<(
        Bound<'py, PyArray2<f32>>,
        Bound<'py, PyArray1<f32>>,
        Bound<'py, PyArray1<bool>>,
        Bound<'py, PyArray1<bool>>,
    )> {
        let frame_skip = self.resolve_frame_skip(frame_skip)?;
        let (obs_buf, reward_buf, terminated, truncated) =
            self.step_raw(py, actions, frame_skip)?;
        let observations = obs_to_numpy(py, obs_buf, self.num_envs, self.obs_dim)?;
        let rewards = PyArray1::from_vec(py, reward_buf);
        let terminated = PyArray1::from_vec(py, terminated);
        let truncated = PyArray1::from_vec(py, truncated);
        Ok((observations, rewards, terminated, truncated))
    }

    /// Teleports a node in one env, bypassing Luau.
    fn set_node_translation(
        &mut self,
        env_idx: usize,
        name: &str,
        x: f32,
        y: f32,
        z: f32,
    ) -> PyResult<bool> {
        let world = self.world_mut(env_idx)?;
        Ok(world
            .scene
            .set_node_translation_by_name(name, Vec3::new(x, y, z)))
    }

    /// Sets the linear velocity of a dynamic node in one env, bypassing Luau.
    fn set_node_velocity(
        &mut self,
        env_idx: usize,
        name: &str,
        vx: f32,
        vy: f32,
        vz: f32,
    ) -> PyResult<bool> {
        let world = self.world_mut(env_idx)?;
        Ok(world
            .scene
            .set_node_linear_velocity_by_name(name, Vec3::new(vx, vy, vz)))
    }

    /// Applies a persistent force to a dynamic node in one env, bypassing Luau.
    fn apply_force(
        &mut self,
        env_idx: usize,
        name: &str,
        fx: f32,
        fy: f32,
        fz: f32,
    ) -> PyResult<bool> {
        let world = self.world_mut(env_idx)?;
        Ok(world.apply_force_by_name(name, Vec3::new(fx, fy, fz)))
    }

    /// Applies an instantaneous impulse to a dynamic node in one env, bypassing Luau.
    fn apply_impulse(
        &mut self,
        env_idx: usize,
        name: &str,
        ix: f32,
        iy: f32,
        iz: f32,
    ) -> PyResult<bool> {
        let world = self.world_mut(env_idx)?;
        Ok(world.apply_impulse_by_name(name, Vec3::new(ix, iy, iz)))
    }

    /// Updates collider friction/restitution on a node in one env, bypassing Luau.
    #[pyo3(signature = (env_idx, name, friction = None, restitution = None))]
    fn set_node_physics_params(
        &mut self,
        env_idx: usize,
        name: &str,
        friction: Option<f32>,
        restitution: Option<f32>,
    ) -> PyResult<bool> {
        let world = self.world_mut(env_idx)?;
        Ok(world.set_node_physics_params_by_name(name, friction, restitution))
    }

    fn observe<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f32>>> {
        let mut obs_buf = vec![0.0f32; self.num_envs * self.obs_dim];
        for (world, row) in self.worlds.iter().zip(obs_buf.chunks_mut(self.obs_dim)) {
            fill_observation(world, row);
        }
        obs_to_numpy(py, obs_buf, self.num_envs, self.obs_dim)
    }
}

impl PyVecEnv {
    fn world_mut(&mut self, env_idx: usize) -> PyResult<&mut World> {
        let num_envs = self.num_envs;
        self.worlds.get_mut(env_idx).ok_or_else(|| {
            PyValueError::new_err(format!("env_idx {env_idx} out of range (num_envs = {num_envs})"))
        })
    }

    fn resolve_frame_skip(&self, frame_skip: Option<usize>) -> PyResult<usize> {
        let resolved = frame_skip.unwrap_or(self.frame_skip);
        if resolved == 0 {
            return Err(PyValueError::new_err("frame_skip must be at least 1"));
        }
        Ok(resolved)
    }

    #[allow(clippy::type_complexity)]
    fn step_raw<'py>(
        &mut self,
        py: Python<'py>,
        actions: PyReadonlyArray2<'py, f32>,
        frame_skip: usize,
    ) -> PyResult<(Vec<f32>, Vec<f32>, Vec<bool>, Vec<bool>)> {
        let num_envs = self.num_envs;
        let obs_dim = self.obs_dim;
        let shape = actions.shape();
        if shape[0] != num_envs {
            return Err(PyValueError::new_err(format!(
                "actions must have {num_envs} rows (num_envs), got shape ({}, {})",
                shape[0], shape[1]
            )));
        }
        let action_dim = shape[1];
        let actions_flat = actions
            .as_slice()
            .map_err(|error| PyValueError::new_err(format!("actions must be contiguous: {error}")))?
            .to_vec();
        let dt = self.dt;
        let max_episode_steps = self.max_episode_steps;

        let mut obs_buf = vec![0.0f32; num_envs * obs_dim];
        let mut reward_buf = vec![0.0f32; num_envs];
        let mut terminated = vec![false; num_envs];
        let mut truncated = vec![false; num_envs];
        let mut prev_reward = std::mem::take(&mut self.prev_reward);
        let mut episode_steps = std::mem::take(&mut self.episode_steps);
        let worlds = &mut self.worlds;
        let (obs_buf, reward_buf, terminated, truncated, prev_reward, episode_steps) =
            py.detach(move || {
                worlds
                    .par_iter_mut()
                    .zip(episode_steps.par_iter_mut())
                    .zip(obs_buf.par_chunks_mut(obs_dim))
                    .zip(reward_buf.par_iter_mut())
                    .zip(terminated.par_iter_mut())
                    .zip(truncated.par_iter_mut())
                    .zip(prev_reward.par_iter_mut())
                    .enumerate()
                    .for_each(
                        |(
                            index,
                            (
                                (((((world, steps), obs_row), reward_slot), term_slot), trunc_slot),
                                prev_slot,
                            ),
                        )| {
                            let begin = index * action_dim;
                            world.apply_action(&actions_flat[begin..begin + action_dim]);
                            world.step_n(dt, frame_skip);
                            let total_reward = world.reward();
                            *reward_slot = total_reward - *prev_slot;
                            *steps += 1;
                            let done = world.done();
                            let cut = max_episode_steps.is_some_and(|max| *steps >= max);
                            *term_slot = done;
                            *trunc_slot = cut;
                            if done || cut {
                                world.reset_episode();
                                *steps = 0;
                                *prev_slot = world.reward();
                            } else {
                                *prev_slot = total_reward;
                            }
                            fill_observation(world, obs_row);
                        },
                    );
                (
                    obs_buf,
                    reward_buf,
                    terminated,
                    truncated,
                    prev_reward,
                    episode_steps,
                )
            });
        self.action_dim = Some(action_dim);
        self.prev_reward = prev_reward;
        self.episode_steps = episode_steps;
        Ok((obs_buf, reward_buf, terminated, truncated))
    }
}

#[pymodule]
fn fengine(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyVecEnv>()?;
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    Ok(())
}
