//! Baked `.morph.json` sidecar clips sampled in normalized time (`0.0..=1.0`).

use std::io::Read;
use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::SceneError;

const MAX_MORPH_CLIP_BYTES: u64 = 16 * 1024 * 1024;

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct MorphClip {
    pub duration: f32,
    pub channels: Vec<MorphChannel>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MorphChannel {
    pub node: String,
    pub target_count: usize,
    pub times: Vec<f32>,
    pub weights: Vec<Vec<f32>>,
}

impl MorphClip {
    pub fn sample(&self, ratio: f32) -> Vec<(String, Vec<f32>)> {
        let ratio = if ratio.is_finite() {
            ratio.clamp(0.0, 1.0)
        } else {
            0.0
        };
        self.channels
            .iter()
            .map(|channel| (channel.node.clone(), channel.sample(ratio)))
            .collect()
    }

    pub fn load(path: &Path) -> Result<Self, SceneError> {
        let metadata = std::fs::symlink_metadata(path).map_err(|error| {
            SceneError::OzzLoad(path.display().to_string(), format!("morph clip: {error}"))
        })?;
        if !metadata.is_file() || metadata.file_type().is_symlink() {
            return Err(SceneError::OzzLoad(
                path.display().to_string(),
                "morph clip must be a regular, non-symlink file".into(),
            ));
        }
        if metadata.len() > MAX_MORPH_CLIP_BYTES {
            return Err(SceneError::OzzLoad(
                path.display().to_string(),
                "morph clip exceeds the 16 MiB size limit".into(),
            ));
        }
        let mut bytes = Vec::with_capacity(metadata.len() as usize);
        std::fs::File::open(path)
            .and_then(|file| file.take(MAX_MORPH_CLIP_BYTES + 1).read_to_end(&mut bytes))
            .map_err(|error| {
                SceneError::OzzLoad(path.display().to_string(), format!("morph clip: {error}"))
            })?;
        if bytes.len() as u64 > MAX_MORPH_CLIP_BYTES {
            return Err(SceneError::OzzLoad(
                path.display().to_string(),
                "morph clip exceeds the 16 MiB size limit".into(),
            ));
        }
        let clip: MorphClip = serde_json::from_slice(&bytes)
            .map_err(|error| SceneError::OzzLoad(path.display().to_string(), error.to_string()))?;
        if !clip.duration.is_finite() || clip.duration <= 0.0 {
            return Err(SceneError::OzzLoad(
                path.display().to_string(),
                "morph clip has an invalid duration".into(),
            ));
        }
        for channel in &clip.channels {
            if channel.target_count == 0
                || channel.times.len() != channel.weights.len()
                || channel.weights.iter().any(|weights| {
                    weights.len() != channel.target_count
                        || weights.iter().any(|value| !value.is_finite())
                })
                || channel
                    .times
                    .iter()
                    .any(|time| !time.is_finite() || *time < 0.0 || *time > 1.0)
            {
                return Err(SceneError::OzzLoad(
                    path.display().to_string(),
                    format!("morph clip channel {:?} is invalid", channel.node),
                ));
            }
        }
        Ok(clip)
    }

    pub fn save(&self, path: &Path) -> Result<(), SceneError> {
        let json =
            serde_json::to_vec(self).map_err(|error| SceneError::Serde(error.to_string()))?;
        std::fs::write(path, json)?;
        Ok(())
    }
}

impl MorphChannel {
    pub fn sample(&self, ratio: f32) -> Vec<f32> {
        if self.times.is_empty() || self.weights.is_empty() {
            return vec![0.0; self.target_count];
        }
        let last = self.times.len() - 1;
        if ratio <= self.times[0] {
            return self.weights[0].clone();
        }
        if ratio >= self.times[last] {
            return self.weights[last].clone();
        }
        let mut index = 0usize;
        while index + 1 < self.times.len() && self.times[index + 1] <= ratio {
            index += 1;
        }
        let t0 = self.times[index];
        let t1 = self.times[index + 1];
        let alpha = if t1 > t0 {
            ((ratio - t0) / (t1 - t0)).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let a = &self.weights[index];
        let b = &self.weights[index + 1];
        (0..self.target_count)
            .map(|i| a[i] + (b[i] - a[i]) * alpha)
            .collect()
    }
}
