//! Runtime adapter for `ozz-animation-rs`.
//!
//! Scene files keep only external `.ozz` paths and playback settings. Loaded
//! ozz resources and the sampled pose live in `OzzAnimationPlayer`, allowing a
//! scene snapshot to stay small and serde-compatible with older scenes.

use std::path::{Path, PathBuf};
use std::sync::{Arc, RwLock};

use fengine_math::{Mat4, Vec3};
use ozz_animation_rs::{
    Animation, LocalToModelJobRef, SamplingContext, SamplingJobArc, Skeleton, SoaTransform,
};
use serde::{Deserialize, Serialize};

use crate::morph::MorphClip;
use crate::SceneError;

const MAX_OZZ_RESOURCE_BYTES: u64 = 64 * 1024 * 1024;
const MAX_OZZ_JOINTS: usize = 16_384;

/// Scene-serializable reference to an ozz skeleton and optional animation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SkeletonComponent {
    pub skeleton_path: String,
    #[serde(default)]
    pub animation_path: Option<String>,
    /// Optional `.morph.json` sidecar animating morph target weights.
    #[serde(default)]
    pub morph_animation_path: Option<String>,
    #[serde(default = "default_playback_speed")]
    pub playback_speed: f32,
    #[serde(default = "default_looping")]
    pub looping: bool,
    #[serde(default = "default_playing")]
    pub playing: bool,
    #[serde(default)]
    pub start_time: f32,
}

fn default_playback_speed() -> f32 {
    1.0
}
fn default_looping() -> bool {
    true
}
fn default_playing() -> bool {
    true
}

impl Default for SkeletonComponent {
    fn default() -> Self {
        Self {
            skeleton_path: String::new(),
            animation_path: None,
            morph_animation_path: None,
            playback_speed: default_playback_speed(),
            looping: default_looping(),
            playing: default_playing(),
            start_time: 0.0,
        }
    }
}

/// Metadata exposed to engine/editor code for a single joint.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OzzJoint {
    pub index: usize,
    pub name: String,
    pub parent: Option<usize>,
}

/// Loaded skeleton, animation sampler and model-space pose.
///
/// Shared resources use `Arc`/`RwLock` (not `Rc`/`RefCell`) so a loaded
/// animation player — and with it `SceneWorld` and `fengine_sim::World` — can
/// be sent to worker threads for headless parallel simulation.
pub struct OzzAnimationPlayer {
    component: SkeletonComponent,
    skeleton: Arc<Skeleton>,
    animation: Option<Arc<Animation>>,
    morph_clip: Option<MorphClip>,
    sampling_job: Option<SamplingJobArc>,
    sampled_output: Option<Arc<RwLock<Vec<SoaTransform>>>>,
    model_matrices: Vec<Mat4>,
    time_seconds: f32,
    joints: Vec<OzzJoint>,
}

impl std::fmt::Debug for OzzAnimationPlayer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("OzzAnimationPlayer")
            .field("skeleton_path", &self.component.skeleton_path)
            .field("animation_path", &self.component.animation_path)
            .field("joint_count", &self.skeleton.num_joints())
            .field("time_seconds", &self.time_seconds)
            .finish()
    }
}

impl OzzAnimationPlayer {
    /// Loads an ozz skeleton and, when configured, its animation clip.
    pub fn load(component: &SkeletonComponent) -> Result<Self, SceneError> {
        validate_component(component)?;
        let skeleton_path = regular_resource_path(&component.skeleton_path, "skeleton")?;
        let skeleton = Skeleton::from_path(&skeleton_path).map_err(|error| {
            SceneError::OzzLoad(skeleton_path.display().to_string(), error.to_string())
        })?;
        if skeleton.num_joints() == 0 || skeleton.num_joints() > MAX_OZZ_JOINTS {
            return Err(SceneError::OzzLoad(
                skeleton_path.display().to_string(),
                format!("skeleton joint count must be in 1..={MAX_OZZ_JOINTS}"),
            ));
        }

        let animation = if let Some(path) = component.animation_path.as_deref() {
            let path = regular_resource_path(path, "animation")?;
            let animation = Animation::from_path(&path).map_err(|error| {
                SceneError::OzzLoad(path.display().to_string(), error.to_string())
            })?;
            if animation.num_tracks() > skeleton.num_joints() {
                return Err(SceneError::OzzLoad(
                    path.display().to_string(),
                    format!(
                        "animation has {} tracks but skeleton has {} joints",
                        animation.num_tracks(),
                        skeleton.num_joints()
                    ),
                ));
            }
            Some(Arc::new(animation))
        } else {
            None
        };

        let morph_clip = if let Some(path) = component.morph_animation_path.as_deref() {
            let path = regular_resource_path(path, "morph clip")?;
            Some(MorphClip::load(&path)?)
        } else {
            None
        };

        let skeleton = Arc::new(skeleton);
        let joints = (0..skeleton.num_joints())
            .map(|index| OzzJoint {
                index,
                name: skeleton
                    .name_by_joint(index as i16)
                    .unwrap_or("joint")
                    .to_string(),
                parent: {
                    let parent = skeleton.joint_parent(index);
                    (parent >= 0).then_some(parent as usize)
                },
            })
            .collect();

        let mut player = Self {
            component: component.clone(),
            skeleton,
            animation,
            morph_clip,
            sampling_job: None,
            sampled_output: None,
            model_matrices: Vec::new(),
            time_seconds: component.start_time.max(0.0),
            joints,
        };
        player.initialize_pose()?;
        Ok(player)
    }

    pub fn component(&self) -> &SkeletonComponent {
        &self.component
    }
    pub fn joints(&self) -> &[OzzJoint] {
        &self.joints
    }
    pub fn model_matrices(&self) -> &[Mat4] {
        &self.model_matrices
    }

    pub fn matches(&self, component: &SkeletonComponent) -> bool {
        &self.component == component
    }

    /// Advances and samples the clip. With no animation clip, the skeleton's
    /// rest pose remains active.
    pub fn update(&mut self, dt: f32) -> Result<(), SceneError> {
        if !dt.is_finite() || dt <= 0.0 || !self.component.playing {
            return Ok(());
        }
        let duration = self
            .animation
            .as_ref()
            .map(|animation| animation.duration())
            .filter(|duration| duration.is_finite() && *duration > 0.0)
            .or_else(|| {
                self.morph_clip
                    .as_ref()
                    .map(|clip| clip.duration)
                    .filter(|duration| duration.is_finite() && *duration > 0.0)
            });
        let Some(duration) = duration else {
            return Ok(());
        };
        self.time_seconds += dt * self.component.playback_speed;
        if self.component.looping {
            self.time_seconds = self.time_seconds.rem_euclid(duration);
        } else {
            self.time_seconds = self.time_seconds.clamp(0.0, duration);
        }

        if self.animation.is_some() {
            let ratio = (self.time_seconds / duration).clamp(0.0, 1.0);
            let job = self.sampling_job.as_mut().ok_or_else(|| {
                SceneError::InvalidScene("ozz sampler was not initialized".into())
            })?;
            job.set_ratio(ratio);
            job.run().map_err(|error| {
                SceneError::OzzLoad(
                    self.component.animation_path.clone().unwrap_or_default(),
                    format!("sampling failed: {error}"),
                )
            })?;
            self.compute_model_pose()?;
        }
        Ok(())
    }

    /// Samples the optional morph weight clip at the current clip time.
    ///
    /// Returns `(node_name, weights)` pairs that `SceneWorld` applies to
    /// matching mesh renderer nodes.
    pub fn sample_morph_channels(&self) -> Vec<(String, Vec<f32>)> {
        let Some(clip) = self.morph_clip.as_ref() else {
            return Vec::new();
        };
        let duration = clip.duration;
        if !duration.is_finite() || duration <= 0.0 {
            return Vec::new();
        }
        clip.sample((self.time_seconds / duration).clamp(0.0, 1.0))
    }

    /// Returns world-independent line segments from each joint to its parent.
    pub fn debug_lines(&self) -> Vec<(Vec3, Vec3)> {
        let mut lines = Vec::new();
        for joint in &self.joints {
            let Some(parent) = joint.parent else { continue };
            let Some(child_matrix) = self.model_matrices.get(joint.index) else {
                continue;
            };
            let Some(parent_matrix) = self.model_matrices.get(parent) else {
                continue;
            };
            lines.push((
                child_matrix.transform_point3(Vec3::ZERO),
                parent_matrix.transform_point3(Vec3::ZERO),
            ));
        }
        lines
    }

    fn initialize_pose(&mut self) -> Result<(), SceneError> {
        let animation = match self.animation.clone() {
            Some(animation) => animation,
            None => {
                let mut model = vec![ozz_glam::Mat4::IDENTITY; self.skeleton.num_joints()];
                let mut job = LocalToModelJobRef::default();
                job.set_skeleton(self.skeleton.as_ref());
                job.set_input(self.skeleton.joint_rest_poses());
                job.set_output(&mut model);
                job.run().map_err(|error| {
                    SceneError::InvalidScene(format!(
                        "ozz rest-pose local-to-model failed: {error}"
                    ))
                })?;
                self.model_matrices = convert_matrices(model);
                return Ok(());
            }
        };
        let output = Arc::new(RwLock::new(vec![
            SoaTransform::default();
            animation.num_soa_tracks()
        ]));
        let mut job = SamplingJobArc::default();
        job.set_animation(animation.clone());
        job.set_context(SamplingContext::from_animation(&animation));
        job.set_output(output.clone());
        job.set_ratio((self.time_seconds / animation.duration().max(f32::EPSILON)).clamp(0.0, 1.0));
        job.run().map_err(|error| {
            SceneError::OzzLoad(
                self.component.animation_path.clone().unwrap_or_default(),
                format!("initial sampling failed: {error}"),
            )
        })?;
        self.sampling_job = Some(job);
        self.sampled_output = Some(output);
        self.compute_model_pose()
    }

    fn compute_model_pose(&mut self) -> Result<(), SceneError> {
        let mut locals = self.skeleton.joint_rest_poses().to_vec();
        if let Some(output) = &self.sampled_output {
            let sampled = match output.read() {
                Ok(sampled) => sampled,
                Err(poisoned) => poisoned.into_inner(),
            };
            let count = sampled.len().min(locals.len());
            locals[..count].copy_from_slice(&sampled[..count]);
        }
        let mut model = vec![ozz_glam::Mat4::IDENTITY; self.skeleton.num_joints()];
        let mut job = LocalToModelJobRef::default();
        job.set_skeleton(self.skeleton.as_ref());
        job.set_input(&locals);
        job.set_output(&mut model);
        job.run().map_err(|error| {
            SceneError::InvalidScene(format!("ozz local-to-model failed: {error}"))
        })?;
        self.model_matrices = model
            .into_iter()
            .map(|matrix| Mat4::from_cols_array(&matrix.to_cols_array()))
            .collect();
        Ok(())
    }
}

fn convert_matrices(matrices: Vec<ozz_glam::Mat4>) -> Vec<Mat4> {
    matrices
        .into_iter()
        .map(|matrix| Mat4::from_cols_array(&matrix.to_cols_array()))
        .collect()
}

pub(crate) fn validate_component(component: &SkeletonComponent) -> Result<(), SceneError> {
    if component.skeleton_path.trim().is_empty() {
        return Err(SceneError::InvalidScene("skeleton path is empty".into()));
    }
    if component.skeleton_path.contains('\0')
        || component
            .animation_path
            .as_deref()
            .is_some_and(|path| path.contains('\0'))
        || component
            .morph_animation_path
            .as_deref()
            .is_some_and(|path| path.contains('\0'))
    {
        return Err(SceneError::InvalidScene(
            "ozz resource path contains a NUL byte".into(),
        ));
    }
    if !component.playback_speed.is_finite() || !component.start_time.is_finite() {
        return Err(SceneError::InvalidScene(
            "ozz playback values must be finite".into(),
        ));
    }
    Ok(())
}

fn regular_resource_path(path: &str, kind: &str) -> Result<PathBuf, SceneError> {
    let path = Path::new(path);
    let metadata = std::fs::symlink_metadata(path).map_err(|error| {
        SceneError::OzzLoad(path.display().to_string(), format!("{kind}: {error}"))
    })?;
    if !metadata.is_file() || metadata.file_type().is_symlink() {
        return Err(SceneError::OzzLoad(
            path.display().to_string(),
            format!("{kind} must be a regular, non-symlink file"),
        ));
    }
    if metadata.len() > MAX_OZZ_RESOURCE_BYTES {
        return Err(SceneError::OzzLoad(
            path.display().to_string(),
            format!(
                "{kind} exceeds the {} MiB size limit",
                MAX_OZZ_RESOURCE_BYTES / (1024 * 1024)
            ),
        ));
    }
    let canonical = std::fs::canonicalize(path).map_err(|error| {
        SceneError::OzzLoad(path.display().to_string(), format!("{kind}: {error}"))
    })?;
    let metadata = std::fs::metadata(&canonical).map_err(|error| {
        SceneError::OzzLoad(canonical.display().to_string(), format!("{kind}: {error}"))
    })?;
    if !metadata.is_file() || metadata.file_type().is_symlink() {
        return Err(SceneError::OzzLoad(
            canonical.display().to_string(),
            format!("{kind} was replaced with a non-regular file"),
        ));
    }
    Ok(canonical)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn component_defaults_are_serializable() {
        let component = SkeletonComponent::default();
        let json = serde_json::to_string(&component).unwrap();
        let restored: SkeletonComponent = serde_json::from_str(&json).unwrap();
        assert_eq!(restored, component);
    }

    #[test]
    fn invalid_component_paths_are_rejected_before_io() {
        let component = SkeletonComponent {
            skeleton_path: "bad\0path".into(),
            ..Default::default()
        };
        assert!(validate_component(&component).is_err());
    }
}
