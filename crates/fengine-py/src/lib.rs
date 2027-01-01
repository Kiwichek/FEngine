//! Python bindings (`import fengine`) exposing a parallel vectorised `VecEnv`.

use std::path::{Path, PathBuf};

use numpy::{PyArray1, PyArray2, PyArrayMethods, PyReadonlyArray2, PyUntypedArrayMethods};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use rayon::prelude::*;
use serde::Deserialize;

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
}

#[pymethods]
impl PyVecEnv {
    /// Creates a `VecEnv` from a `project.fproj` path or its containing directory.
    #[new]
    #[pyo3(signature = (project_path, num_envs = 1, dt = 1.0 / 60.0))]
    fn new(project_path: &str, num_envs: usize, dt: f32) -> PyResult<Self> {
        if num_envs == 0 {
            return Err(PyValueError::new_err("num_envs must be at least 1"));
        }
        if !dt.is_finite() || dt <= 0.0 {
            return Err(PyValueError::new_err("dt must be a finite positive number"));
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

    /// Resets all worlds and returns `(num_envs, obs_dim)` float32 observations.
    fn reset<'py>(&mut self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f32>>> {
        let num_envs = self.num_envs;
        let obs_dim = self.obs_dim;
        let mut obs_buf = vec![0.0f32; num_envs * obs_dim];
        let mut prev_reward = std::mem::take(&mut self.prev_reward);
        let worlds = &mut self.worlds;
        let (obs_buf, prev_reward) = py.detach(move || {
            worlds
                .par_iter_mut()
                .zip(obs_buf.par_chunks_mut(obs_dim))
                .zip(prev_reward.par_iter_mut())
                .for_each(|((world, row), prev_slot)| {
                    world.reset_episode();
                    *prev_slot = world.reward();
                    fill_observation(world, row);
                });
            (obs_buf, prev_reward)
        });
        self.prev_reward = prev_reward;
        obs_to_numpy(py, obs_buf, num_envs, obs_dim)
    }

    /// Steps all worlds with `(num_envs, action_dim)` float32 actions; auto-resets done envs.
    #[pyo3(signature = (actions))]
    fn step<'py>(
        &mut self,
        py: Python<'py>,
        actions: PyReadonlyArray2<'py, f32>,
    ) -> PyResult<(
        Bound<'py, PyArray2<f32>>,
        Bound<'py, PyArray1<f32>>,
        Bound<'py, PyArray1<bool>>,
    )> {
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

        let mut obs_buf = vec![0.0f32; num_envs * obs_dim];
        let mut reward_buf = vec![0.0f32; num_envs];
        let mut done_buf = vec![false; num_envs];
        let mut prev_reward = std::mem::take(&mut self.prev_reward);
        let worlds = &mut self.worlds;
        let (obs_buf, reward_buf, done_buf, prev_reward) = py.detach(move || {
            worlds
                .par_iter_mut()
                .zip(obs_buf.par_chunks_mut(obs_dim))
                .zip(reward_buf.par_iter_mut())
                .zip(done_buf.par_iter_mut())
                .zip(prev_reward.par_iter_mut())
                .enumerate()
                .for_each(
                    |(index, ((((world, obs_row), reward_slot), done_slot), prev_slot))| {
                        let begin = index * action_dim;
                        let action_row = &actions_flat[begin..begin + action_dim];
                        world.apply_action(action_row);
                        world.step(dt);
                        let total_reward = world.reward();
                        *reward_slot = total_reward - *prev_slot;
                        let done = world.done();
                        *done_slot = done;
                        if done {
                            world.reset_episode();
                            *prev_slot = world.reward();
                        } else {
                            *prev_slot = total_reward;
                        }
                        fill_observation(world, obs_row);
                    },
                );
            (obs_buf, reward_buf, done_buf, prev_reward)
        });
        self.action_dim = Some(action_dim);
        self.prev_reward = prev_reward;

        let observations = obs_to_numpy(py, obs_buf, num_envs, obs_dim)?;
        let rewards = PyArray1::from_vec(py, reward_buf);
        let dones = PyArray1::from_vec(py, done_buf);
        Ok((observations, rewards, dones))
    }

    fn observe<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f32>>> {
        let mut obs_buf = vec![0.0f32; self.num_envs * self.obs_dim];
        for (world, row) in self.worlds.iter().zip(obs_buf.chunks_mut(self.obs_dim)) {
            fill_observation(world, row);
        }
        obs_to_numpy(py, obs_buf, self.num_envs, self.obs_dim)
    }
}

#[pymodule]
fn fengine(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyVecEnv>()?;
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    Ok(())
}
