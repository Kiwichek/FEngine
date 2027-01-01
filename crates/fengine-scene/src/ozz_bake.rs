//! Built-in glTF skin/animation to `.ozz` archive conversion.
//!
//! The baked skeleton contains the glTF skin joints plus any animated
//! non-joint nodes (and their ancestors) in parent-before-child order with
//! their node rest transforms as local-space rest poses. Each glTF animation
//! becomes one ozz clip; morph target weight channels are written to a
//! `.morph.json` sidecar clip sampled on a dense uniform grid.

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};

use fengine_math::{Mat4, Quat, Vec3};

use crate::mesh::skin_joint_name;
use crate::morph::{MorphChannel, MorphClip};
use crate::SceneError;

const MAX_BAKE_TIMEPOINTS: usize = 4096;
const BAKE_SAMPLE_HZ: f32 = 60.0;
const MAX_OZZ_JOINTS: usize = 16_384;

/// Paths of the `.ozz` resources produced by [`bake_gltf_to_ozz`].
#[derive(Debug, Clone)]
pub struct BakedOzzAssets {
    pub skeleton_path: PathBuf,
    pub animation_paths: Vec<PathBuf>,
    /// Optional `.morph.json` sidecar for each animation (same order).
    pub morph_paths: Vec<Option<PathBuf>>,
}

/// Converts glTF skin and animation data into `.ozz` archives under `out_dir`.
///
/// Returns the written skeleton path and one path per converted animation
/// clip (plus optional morph weight sidecars).
pub fn bake_gltf_to_ozz(
    gltf_path: impl AsRef<Path>,
    out_dir: impl AsRef<Path>,
) -> Result<BakedOzzAssets, SceneError> {
    let gltf_path = gltf_path.as_ref();
    let out_dir = out_dir.as_ref();
    let (doc, buffers, _images) = crate::mesh::import_gltf_safely(gltf_path)?;
    let label = gltf_path.display().to_string();
    let stem = sanitize_name(
        gltf_path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("model"),
    );

    let skin = doc
        .skins()
        .next()
        .ok_or_else(|| SceneError::InvalidScene(format!("{label} has no glTF skin to convert")))?;
    let skin_joints: Vec<gltf::Node<'_>> = skin.joints().collect();
    if skin_joints.is_empty() {
        return Err(SceneError::InvalidScene(format!(
            "{label} skin has no joints"
        )));
    }
    if skin_joints.len() > MAX_OZZ_JOINTS {
        return Err(SceneError::InvalidScene(format!(
            "{label} skin exceeds {MAX_OZZ_JOINTS} joints"
        )));
    }

    let all_nodes: Vec<gltf::Node<'_>> = doc.nodes().collect();
    let mut parent_of: HashMap<usize, usize> = HashMap::new();
    for node in &all_nodes {
        for child in node.children() {
            parent_of.insert(child.index(), node.index());
        }
    }

    // Include every skin joint, every T/R/S-animated node (even non-joints)
    // and all their ancestors so the hierarchy and world transforms stay
    // coherent after loading through OzzAnimationPlayer.
    let mut included: HashSet<usize> = skin_joints.iter().map(|node| node.index()).collect();
    for animation in doc.animations() {
        for channel in animation.channels() {
            match channel.target().property() {
                gltf::animation::Property::Translation
                | gltf::animation::Property::Rotation
                | gltf::animation::Property::Scale => {
                    included.insert(channel.target().node().index());
                }
                gltf::animation::Property::MorphTargetWeights => {}
            }
        }
    }
    let mut frontier: Vec<usize> = included.iter().copied().collect();
    while let Some(index) = frontier.pop() {
        if let Some(&parent) = parent_of.get(&index) {
            if included.insert(parent) {
                frontier.push(parent);
            }
        }
    }
    if included.len() > MAX_OZZ_JOINTS {
        return Err(SceneError::InvalidScene(format!(
            "{label} baked skeleton exceeds {MAX_OZZ_JOINTS} joints"
        )));
    }
    let ordered_nodes = topological_node_order(&all_nodes, &included, &parent_of)?;
    let ozz_index_of_node: HashMap<usize, usize> = ordered_nodes
        .iter()
        .enumerate()
        .map(|(ozz_index, &gltf_index)| (gltf_index, ozz_index))
        .collect();

    let mut names = Vec::with_capacity(ordered_nodes.len());
    let mut parents = Vec::with_capacity(ordered_nodes.len());
    let mut locals = Vec::with_capacity(ordered_nodes.len());
    for &gltf_index in &ordered_nodes {
        let node = &all_nodes[gltf_index];
        names.push(skin_joint_name(node));
        let parent = parent_of
            .get(&gltf_index)
            .and_then(|parent_index| ozz_index_of_node.get(parent_index))
            .map(|&parent_ozz| parent_ozz as i16)
            .unwrap_or(-1);
        parents.push(parent);
        locals.push(read_local_transform(node, &label)?);
    }

    let skeleton_bytes = encode_skeleton_archive(&names, &parents, &locals);
    std::fs::create_dir_all(out_dir)?;
    let skeleton_path = out_dir.join(format!("{stem}_skeleton.ozz"));
    std::fs::write(&skeleton_path, skeleton_bytes)?;

    // Warn when the skin inverse bind matrices disagree with the rest pose
    // exported from the joint node transforms.
    warn_if_bind_pose_mismatch(
        &skin,
        &buffers,
        &skin_joints,
        &ozz_index_of_node,
        &parents,
        &locals,
        &label,
    );

    let mut animation_paths = Vec::new();
    let mut morph_paths = Vec::new();
    let mut used_names = HashSet::new();
    for (anim_index, animation) in doc.animations().enumerate() {
        let Some(duration) = animation_duration(&animation, &buffers) else {
            continue;
        };
        let Some(encoded) = encode_animation_archive(
            &animation,
            &buffers,
            &ozz_index_of_node,
            ordered_nodes.len(),
            &locals,
            duration,
            &label,
        )?
        else {
            continue;
        };
        let anim_name = sanitize_name(
            animation
                .name()
                .filter(|name| !name.is_empty())
                .unwrap_or("animation"),
        );
        let mut file_name = format!("{stem}_{anim_name}.ozz");
        if !used_names.insert(file_name.clone()) {
            file_name = format!("{stem}_{anim_name}_{anim_index}.ozz");
            used_names.insert(file_name.clone());
        }
        let path = out_dir.join(file_name);
        std::fs::write(&path, encoded)?;
        let morph_path =
            if let Some(clip) = encode_morph_clip(&animation, &buffers, duration, &label)? {
                let morph_path = path.with_extension("morph.json");
                clip.save(&morph_path)?;
                Some(morph_path)
            } else {
                None
            };
        animation_paths.push(path);
        morph_paths.push(morph_path);
    }

    Ok(BakedOzzAssets {
        skeleton_path,
        animation_paths,
        morph_paths,
    })
}

fn sanitize_name(name: &str) -> String {
    let sanitized: String = name
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                c
            } else {
                '_'
            }
        })
        .collect();
    if sanitized.is_empty() {
        "asset".to_string()
    } else {
        sanitized
    }
}

/// Orders the included glTF nodes so every parent precedes its children while
/// preserving the original node order as much as possible.
fn topological_node_order(
    all_nodes: &[gltf::Node<'_>],
    included: &HashSet<usize>,
    parent_of: &HashMap<usize, usize>,
) -> Result<Vec<usize>, SceneError> {
    let mut ordered = Vec::with_capacity(included.len());
    let mut placed: HashSet<usize> = HashSet::with_capacity(included.len());
    while ordered.len() < included.len() {
        let mut progressed = false;
        for node in all_nodes {
            let index = node.index();
            if !included.contains(&index) || placed.contains(&index) {
                continue;
            }
            let parent_ready = parent_of
                .get(&index)
                .filter(|parent| included.contains(parent))
                .is_none_or(|parent| placed.contains(parent));
            if parent_ready {
                ordered.push(index);
                placed.insert(index);
                progressed = true;
            }
        }
        if !progressed {
            return Err(SceneError::InvalidScene(
                "glTF node hierarchy contains a cycle".into(),
            ));
        }
    }
    Ok(ordered)
}

fn read_local_transform(
    node: &gltf::Node<'_>,
    label: &str,
) -> Result<(Vec3, Quat, Vec3), SceneError> {
    let (translation, rotation, scale) = node.transform().decomposed();
    let translation = Vec3::from_array(translation);
    let scale = Vec3::from_array(scale);
    let rotation = Quat::from_xyzw(rotation[0], rotation[1], rotation[2], rotation[3]);
    if !translation.is_finite()
        || !scale.is_finite()
        || !rotation.is_finite()
        || rotation.length_squared() < 1e-12
    {
        return Err(SceneError::InvalidScene(format!(
            "{label} joint {:?} has an invalid transform",
            node.name()
        )));
    }
    Ok((translation, rotation.normalize(), scale))
}

fn warn_if_bind_pose_mismatch(
    skin: &gltf::Skin<'_>,
    buffers: &[gltf::buffer::Data],
    skin_joints: &[gltf::Node<'_>],
    ozz_index_of_node: &HashMap<usize, usize>,
    parents: &[i16],
    locals: &[(Vec3, Quat, Vec3)],
    label: &str,
) {
    let Some(ibms) = skin
        .reader(|buffer| Some(&buffers[buffer.index()]))
        .read_inverse_bind_matrices()
        .map(|matrices| matrices.collect::<Vec<_>>())
    else {
        return;
    };
    if ibms.len() != skin_joints.len() {
        return;
    }
    let Some(globals) = compute_rest_globals(parents, locals) else {
        return;
    };
    for (slot, joint) in skin_joints.iter().enumerate() {
        let Some(&ozz_index) = ozz_index_of_node.get(&joint.index()) else {
            continue;
        };
        let Some(global) = globals.get(ozz_index) else {
            continue;
        };
        let ibm = Mat4::from_cols_array_2d(&ibms[slot]);
        let product = *global * ibm;
        let identity = Mat4::IDENTITY;
        let max_delta = product
            .to_cols_array()
            .into_iter()
            .zip(identity.to_cols_array())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        if !max_delta.is_finite() || max_delta > 1e-2 {
            log::warn!(
                "{label}: glTF skin inverse bind matrices do not match the joint rest pose; \
                 baked skeleton rest pose may differ from the bind pose"
            );
            break;
        }
    }
}

fn compute_rest_globals(parents: &[i16], locals: &[(Vec3, Quat, Vec3)]) -> Option<Vec<Mat4>> {
    if parents.len() != locals.len() {
        return None;
    }
    let mut globals = vec![Mat4::IDENTITY; locals.len()];
    for (index, &(translation, rotation, scale)) in locals.iter().enumerate() {
        let local = Mat4::from_scale_rotation_translation(scale, rotation, translation);
        globals[index] = match parents[index] {
            parent if parent >= 0 && (parent as usize) < index => globals[parent as usize] * local,
            _ => local,
        };
    }
    Some(globals)
}

fn encode_skeleton_archive(
    names: &[String],
    parents: &[i16],
    locals: &[(Vec3, Quat, Vec3)],
) -> Vec<u8> {
    let mut w = ArchiveWriter::new();
    w.tag("ozz-skeleton");
    w.u32(2);
    w.u32(names.len() as u32);
    let char_count: u32 = names
        .iter()
        .map(|name| name.len().saturating_add(1) as u32)
        .sum();
    w.u32(char_count);
    for name in names {
        w.tag(name);
    }
    for &parent in parents {
        w.i16(parent);
    }

    let num_soa = names.len().div_ceil(4);
    let mut rest = vec![0.0f32; num_soa * 40];
    for soa in 0..num_soa {
        let base = soa * 40;
        // Default padding lanes to identity.
        rest[base + 24..base + 28].fill(1.0);
        for value in &mut rest[base + 28..base + 40] {
            *value = 1.0;
        }
    }
    for (index, &(translation, rotation, scale)) in locals.iter().enumerate() {
        let base = (index / 4) * 40;
        let lane = index % 4;
        rest[base + lane] = translation.x;
        rest[base + 4 + lane] = translation.y;
        rest[base + 8 + lane] = translation.z;
        rest[base + 12 + lane] = rotation.x;
        rest[base + 16 + lane] = rotation.y;
        rest[base + 20 + lane] = rotation.z;
        rest[base + 24 + lane] = rotation.w;
        rest[base + 28 + lane] = scale.x;
        rest[base + 32 + lane] = scale.y;
        rest[base + 36 + lane] = scale.z;
    }
    for value in rest {
        w.f32(value);
    }
    w.bytes
}

#[derive(Clone)]
struct ChannelData {
    times: Vec<f32>,
    /// For linear/step: one value per time. For cubic splines: three values
    /// (in-tangent, value, out-tangent) per time.
    values: Vec<[f32; 4]>,
    interpolation: gltf::animation::Interpolation,
}

impl ChannelData {
    fn sample(&self, time: f32, is_rotation: bool) -> [f32; 4] {
        let (values, stride) = match self.interpolation {
            gltf::animation::Interpolation::CubicSpline => (&self.values[..], 3),
            _ => (&self.values[..], 1),
        };
        if self.times.is_empty() || values.is_empty() {
            return default_value(is_rotation);
        }
        let last_index = self.times.len() - 1;
        if time <= self.times[0] {
            return values[stride - 1];
        }
        if time >= self.times[last_index] {
            return values[last_index * stride + (stride - 1)];
        }
        let mut index = 0usize;
        while index + 1 < self.times.len() && self.times[index + 1] <= time {
            index += 1;
        }
        match self.interpolation {
            gltf::animation::Interpolation::Step => values[index * stride + (stride - 1)],
            gltf::animation::Interpolation::Linear => {
                let v0 = values[index];
                let v1 = values[index + 1];
                let delta = self.times[index + 1] - self.times[index];
                let t = if delta > 0.0 {
                    (time - self.times[index]) / delta
                } else {
                    0.0
                };
                blend(v0, v1, t, is_rotation)
            }
            gltf::animation::Interpolation::CubicSpline => {
                let base0 = index * 3;
                let base1 = (index + 1) * 3;
                let v0 = values[base0 + 1];
                let out_tangent = values[base0 + 2];
                let in_tangent = values[base1];
                let v1 = values[base1 + 1];
                let delta = self.times[index + 1] - self.times[index];
                let t = if delta > 0.0 {
                    (time - self.times[index]) / delta
                } else {
                    0.0
                };
                let t2 = t * t;
                let t3 = t2 * t;
                let h00 = 2.0 * t3 - 3.0 * t2 + 1.0;
                let h10 = (t3 - 2.0 * t2 + t) * delta;
                let h01 = -2.0 * t3 + 3.0 * t2;
                let h11 = (t3 - t2) * delta;
                let mut out = [0.0f32; 4];
                for component in 0..4 {
                    out[component] = h00 * v0[component]
                        + h10 * out_tangent[component]
                        + h01 * v1[component]
                        + h11 * in_tangent[component];
                }
                if is_rotation {
                    normalize_quat_array(out)
                } else {
                    out
                }
            }
        }
    }
}

fn default_value(is_rotation: bool) -> [f32; 4] {
    if is_rotation {
        [0.0, 0.0, 0.0, 1.0]
    } else {
        [0.0, 0.0, 0.0, 0.0]
    }
}

fn blend(v0: [f32; 4], v1: [f32; 4], t: f32, is_rotation: bool) -> [f32; 4] {
    let mut out = [0.0f32; 4];
    for component in 0..4 {
        out[component] = v0[component] + (v1[component] - v0[component]) * t;
    }
    if is_rotation {
        normalize_quat_array(out)
    } else {
        out
    }
}

fn normalize_quat_array(value: [f32; 4]) -> [f32; 4] {
    let length_sq =
        value[0] * value[0] + value[1] * value[1] + value[2] * value[2] + value[3] * value[3];
    if length_sq > 1e-12 && length_sq.is_finite() {
        let inv = 1.0 / length_sq.sqrt();
        [
            value[0] * inv,
            value[1] * inv,
            value[2] * inv,
            value[3] * inv,
        ]
    } else {
        [0.0, 0.0, 0.0, 1.0]
    }
}

fn default_track_value(kind: TrackKind) -> [f32; 4] {
    match kind {
        TrackKind::Translation => [0.0, 0.0, 0.0, 0.0],
        TrackKind::Rotation => [0.0, 0.0, 0.0, 1.0],
        TrackKind::Scale => [1.0, 1.0, 1.0, 0.0],
    }
}

/// Unanimated properties of a joint keep their glTF rest transform.
fn rest_track_value(local: &(Vec3, Quat, Vec3), kind: TrackKind) -> [f32; 4] {
    let (translation, rotation, scale) = local;
    match kind {
        TrackKind::Translation => [translation.x, translation.y, translation.z, 0.0],
        TrackKind::Rotation => [rotation.x, rotation.y, rotation.z, rotation.w],
        TrackKind::Scale => [scale.x, scale.y, scale.z, 0.0],
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum TrackKind {
    Translation,
    Rotation,
    Scale,
}

type JointTracks = [Option<ChannelData>; 3];

/// Longest input time across every glTF animation channel (including morph
/// weight channels and channels on non-joint nodes).
fn animation_duration(
    animation: &gltf::animation::Animation<'_>,
    buffers: &[gltf::buffer::Data],
) -> Option<f32> {
    let mut max_time = 0.0f32;
    let mut any = false;
    for channel in animation.channels() {
        let reader = channel.reader(|buffer| Some(&buffers[buffer.index()]));
        if let Some(inputs) = reader.read_inputs() {
            for time in inputs {
                if time.is_finite() && time >= 0.0 {
                    max_time = max_time.max(time);
                    any = true;
                }
            }
        }
    }
    (any && max_time.is_finite() && max_time > 0.0).then_some(max_time)
}

fn uniform_timepoints(duration: f32) -> Vec<f32> {
    let count = ((duration * BAKE_SAMPLE_HZ).ceil() as usize + 1).clamp(2, MAX_BAKE_TIMEPOINTS);
    let last = count - 1;
    (0..count)
        .map(|i| duration * (i as f32 / last as f32))
        .collect()
}

#[allow(clippy::too_many_arguments)]
fn encode_animation_archive(
    animation: &gltf::animation::Animation<'_>,
    buffers: &[gltf::buffer::Data],
    ozz_index_of_node: &HashMap<usize, usize>,
    joint_count: usize,
    locals: &[(Vec3, Quat, Vec3)],
    duration: f32,
    label: &str,
) -> Result<Option<Vec<u8>>, SceneError> {
    let mut tracks: Vec<JointTracks> = vec![Default::default(); joint_count];
    let mut all_times: Vec<f32> = Vec::new();
    let mut any_cubic = false;

    for channel in animation.channels() {
        let node_index = channel.target().node().index();
        let Some(&ozz_index) = ozz_index_of_node.get(&node_index) else {
            continue;
        };
        let kind = match channel.target().property() {
            gltf::animation::Property::Translation => TrackKind::Translation,
            gltf::animation::Property::Rotation => TrackKind::Rotation,
            gltf::animation::Property::Scale => TrackKind::Scale,
            gltf::animation::Property::MorphTargetWeights => continue,
        };
        let reader = channel.reader(|buffer| Some(&buffers[buffer.index()]));
        let times: Vec<f32> = reader
            .read_inputs()
            .map(|inputs| inputs.collect())
            .unwrap_or_default();
        if times.is_empty() || times.iter().any(|t| !t.is_finite() || *t < 0.0) {
            continue;
        }
        if times.windows(2).any(|w| w[1] < w[0]) {
            return Err(SceneError::InvalidScene(format!(
                "{label}: animation {:?} has non-monotonic key times",
                animation.name()
            )));
        }
        let is_rotation = kind == TrackKind::Rotation;
        let values: Vec<[f32; 4]> = match reader.read_outputs() {
            Some(gltf::animation::util::ReadOutputs::Translations(iter)) => {
                iter.map(|v| [v[0], v[1], v[2], 0.0]).collect()
            }
            Some(gltf::animation::util::ReadOutputs::Scales(iter)) => {
                iter.map(|v| [v[0], v[1], v[2], 0.0]).collect()
            }
            Some(gltf::animation::util::ReadOutputs::Rotations(iter)) => {
                iter.into_f32().map(|q| [q[0], q[1], q[2], q[3]]).collect()
            }
            _ => continue,
        };
        let interpolation = channel.sampler().interpolation();
        let measured = match interpolation {
            gltf::animation::Interpolation::CubicSpline => times.len() * 3,
            _ => times.len(),
        };
        if values.len() < measured || values.iter().flatten().any(|v| !v.is_finite()) {
            continue;
        }
        let mut channel_values = values;
        channel_values.truncate(measured);
        if is_rotation && interpolation != gltf::animation::Interpolation::CubicSpline {
            for value in &mut channel_values {
                *value = normalize_quat_array(*value);
            }
        }
        if interpolation == gltf::animation::Interpolation::CubicSpline {
            any_cubic = true;
        }
        all_times.extend(times.iter().copied());
        let slot_tracks = &mut tracks[ozz_index];
        let track_index = match kind {
            TrackKind::Translation => 0,
            TrackKind::Rotation => 1,
            TrackKind::Scale => 2,
        };
        slot_tracks[track_index] = Some(ChannelData {
            times,
            values: channel_values,
            interpolation,
        });
    }

    let timepoints: Vec<f32> = if any_cubic {
        // Exact cubic splines cannot be represented by ozz's linear keyframe
        // interpolation, so sample them densely (60 Hz) instead of only at the
        // union of key times.
        uniform_timepoints(duration)
    } else {
        all_times.push(0.0);
        all_times.push(duration);
        for time in &mut all_times {
            *time = time.clamp(0.0, duration);
        }
        all_times.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let mut timepoints: Vec<f32> = Vec::with_capacity(all_times.len());
        for time in all_times {
            if timepoints
                .last()
                .is_none_or(|last| (time - *last).abs() > 1e-6 * duration.max(1.0))
            {
                timepoints.push(time);
            }
        }
        if timepoints.len() < 2 {
            timepoints = vec![0.0, duration];
        }
        if timepoints.len() > MAX_BAKE_TIMEPOINTS {
            uniform_timepoints(duration)
        } else {
            timepoints[0] = 0.0;
            if let Some(last) = timepoints.last_mut() {
                *last = duration;
            }
            timepoints
        }
    };
    let timepoint_count = timepoints.len();
    debug_assert!(timepoint_count >= 2);

    // Evaluate every track at every timepoint: [joint][timepoint][3 kinds].
    let mut evaluated = vec![vec![[[0.0f32; 4]; 3]; timepoint_count]; joint_count];
    for (joint_index, joint_tracks) in tracks.iter().enumerate() {
        for (time_index, &time) in timepoints.iter().enumerate() {
            for kind_index in 0..3 {
                let kind = match kind_index {
                    0 => TrackKind::Translation,
                    1 => TrackKind::Rotation,
                    _ => TrackKind::Scale,
                };
                evaluated[joint_index][time_index][kind_index] = match &joint_tracks[kind_index] {
                    Some(channel) => channel.sample(time, kind == TrackKind::Rotation),
                    None => rest_track_value(&locals[joint_index], kind),
                };
            }
        }
    }

    let aligned = joint_count.div_ceil(4) * 4;
    let key_count = 2 * aligned + (timepoint_count - 2) * joint_count;
    let mut translations = Vec::with_capacity(key_count);
    let mut rotations = Vec::with_capacity(key_count);
    let mut scales = Vec::with_capacity(key_count);
    let mut ratios: Vec<u16> = Vec::with_capacity(key_count);
    let mut previouses: Vec<u16> = Vec::with_capacity(key_count);

    // Initial cache block: first key at timepoint 0 and second key at
    // timepoint 1 for every aligned (including padding) track.
    for (time_index, &ratio) in [0u16, 1u16].iter().enumerate() {
        for track in 0..aligned {
            let (t, r, s) = if track < joint_count {
                let values = evaluated[track][time_index];
                (values[0], values[1], values[2])
            } else {
                (
                    default_track_value(TrackKind::Translation),
                    default_track_value(TrackKind::Rotation),
                    default_track_value(TrackKind::Scale),
                )
            };
            translations.push(float3_key(t));
            rotations.push(quaternion_key(r));
            scales.push(float3_key(s));
            ratios.push(ratio);
            previouses.push(if time_index == 0 { 0 } else { aligned as u16 });
        }
    }
    for time_index in 2..timepoint_count {
        for track in 0..joint_count {
            let values = evaluated[track][time_index];
            translations.push(float3_key(values[0]));
            rotations.push(quaternion_key(values[1]));
            scales.push(float3_key(values[2]));
            ratios.push(time_index as u16);
            previouses.push(if time_index == 2 {
                aligned as u16
            } else {
                joint_count as u16
            });
        }
    }

    let normalized_timepoints: Vec<f32> = timepoints
        .iter()
        .map(|time| (time / duration).clamp(0.0, 1.0))
        .collect();
    let name = animation.name().unwrap_or("");

    let mut w = ArchiveWriter::new();
    w.tag("ozz-animation");
    w.u32(7);
    w.f32(duration);
    w.u32(joint_count as u32);
    w.u32(name.len() as u32);
    w.u32(timepoint_count as u32);
    w.u32(translations.len() as u32);
    w.u32(rotations.len() as u32);
    w.u32(scales.len() as u32);
    for _ in 0..6 {
        w.u32(0); // iframe entry/descriptor counts for t/r/s
    }
    w.bytes.extend_from_slice(name.as_bytes());
    for time in &normalized_timepoints {
        w.f32(*time);
    }

    write_keyframe_channel(&mut w, &ratios, &previouses, timepoint_count, |w| {
        for key in &translations {
            for component in key {
                w.u16(*component);
            }
        }
    });
    write_keyframe_channel(&mut w, &ratios, &previouses, timepoint_count, |w| {
        for key in &rotations {
            for component in key {
                w.u16(*component);
            }
        }
    });
    write_keyframe_channel(&mut w, &ratios, &previouses, timepoint_count, |w| {
        for key in &scales {
            for component in key {
                w.u16(*component);
            }
        }
    });

    Ok(Some(w.bytes))
}

fn write_keyframe_channel(
    w: &mut ArchiveWriter,
    ratios: &[u16],
    previouses: &[u16],
    timepoint_count: usize,
    write_values: impl FnOnce(&mut ArchiveWriter),
) {
    if timepoint_count <= u8::MAX as usize {
        for ratio in ratios {
            w.u8((*ratio).min(u8::MAX as u16) as u8);
        }
    } else {
        for ratio in ratios {
            w.u16(*ratio);
        }
    }
    for previous in previouses {
        w.u16(*previous);
    }
    // No iframe entries or descriptors.
    w.f32(0.0);
    write_values(w);
}

/// Converts glTF morph target weight channels into a dense uniform morph clip.
fn encode_morph_clip(
    animation: &gltf::animation::Animation<'_>,
    buffers: &[gltf::buffer::Data],
    duration: f32,
    label: &str,
) -> Result<Option<MorphClip>, SceneError> {
    let sample_times = uniform_timepoints(duration);
    let sample_count = sample_times.len();
    let mut channels = Vec::new();
    for channel in animation.channels() {
        if channel.target().property() != gltf::animation::Property::MorphTargetWeights {
            continue;
        }
        let node_name = channel
            .target()
            .node()
            .name()
            .filter(|name| !name.is_empty())
            .unwrap_or("GltfNode")
            .to_string();
        let reader = channel.reader(|buffer| Some(&buffers[buffer.index()]));
        let times: Vec<f32> = reader
            .read_inputs()
            .map(|inputs| inputs.collect())
            .unwrap_or_default();
        if times.is_empty() || times.iter().any(|t| !t.is_finite() || *t < 0.0) {
            continue;
        }
        if times.windows(2).any(|w| w[1] < w[0]) {
            return Err(SceneError::InvalidScene(format!(
                "{label}: animation {:?} has non-monotonic morph key times",
                animation.name()
            )));
        }
        let values: Vec<f32> = match reader.read_outputs() {
            Some(gltf::animation::util::ReadOutputs::MorphTargetWeights(iter)) => {
                iter.into_f32().collect()
            }
            _ => continue,
        };
        let interpolation = channel.sampler().interpolation();
        let stride = match interpolation {
            gltf::animation::Interpolation::CubicSpline => 3,
            _ => 1,
        };
        let per_key = values.len().checked_div(times.len() * stride).unwrap_or(0);
        let target_count = match interpolation {
            gltf::animation::Interpolation::CubicSpline => per_key,
            _ => per_key,
        };
        if target_count == 0
            || values.len() != times.len() * stride * target_count
            || values.iter().any(|v| !v.is_finite())
        {
            continue;
        }
        let normalized_times: Vec<f32> = sample_times
            .iter()
            .map(|time| (*time / duration).clamp(0.0, 1.0))
            .collect();
        let mut weights = Vec::with_capacity(sample_count);
        for &time in &sample_times {
            weights.push(sample_morph_channel(
                &times,
                &values,
                target_count,
                interpolation,
                time,
            ));
        }
        channels.push(MorphChannel {
            node: node_name,
            target_count,
            times: normalized_times,
            weights,
        });
    }
    if channels.is_empty() {
        Ok(None)
    } else {
        Ok(Some(MorphClip { duration, channels }))
    }
}

fn sample_morph_channel(
    times: &[f32],
    values: &[f32],
    target_count: usize,
    interpolation: gltf::animation::Interpolation,
    time: f32,
) -> Vec<f32> {
    let stride = match interpolation {
        gltf::animation::Interpolation::CubicSpline => 3,
        _ => 1,
    };
    let key_base = |index: usize| index * stride * target_count;
    if times.is_empty() || target_count == 0 {
        return vec![0.0; target_count];
    }
    let last_index = times.len() - 1;
    if time <= times[0] {
        let base = key_base(0) + (stride - 1) * target_count;
        return values[base..base + target_count].to_vec();
    }
    if time >= times[last_index] {
        let base = key_base(last_index) + (stride - 1) * target_count;
        return values[base..base + target_count].to_vec();
    }
    let mut index = 0usize;
    while index + 1 < times.len() && times[index + 1] <= time {
        index += 1;
    }
    match interpolation {
        gltf::animation::Interpolation::Step => {
            let base = key_base(index) + (stride - 1) * target_count;
            values[base..base + target_count].to_vec()
        }
        gltf::animation::Interpolation::Linear => {
            let base0 = key_base(index);
            let base1 = key_base(index + 1);
            let delta = times[index + 1] - times[index];
            let t = if delta > 0.0 {
                (time - times[index]) / delta
            } else {
                0.0
            };
            (0..target_count)
                .map(|i| values[base0 + i] + (values[base1 + i] - values[base0 + i]) * t)
                .collect()
        }
        gltf::animation::Interpolation::CubicSpline => {
            let base0 = key_base(index);
            let base1 = key_base(index + 1);
            let v0 = base0 + target_count;
            let out_tangent = base0 + 2 * target_count;
            let in_tangent = base1;
            let v1 = base1 + target_count;
            let delta = times[index + 1] - times[index];
            let t = if delta > 0.0 {
                (time - times[index]) / delta
            } else {
                0.0
            };
            let t2 = t * t;
            let t3 = t2 * t;
            let h00 = 2.0 * t3 - 3.0 * t2 + 1.0;
            let h10 = (t3 - 2.0 * t2 + t) * delta;
            let h01 = -2.0 * t3 + 3.0 * t2;
            let h11 = (t3 - t2) * delta;
            (0..target_count)
                .map(|i| {
                    h00 * values[v0 + i]
                        + h10 * values[out_tangent + i]
                        + h01 * values[v1 + i]
                        + h11 * values[in_tangent + i]
                })
                .collect()
        }
    }
}

fn float3_key(value: [f32; 4]) -> [u16; 3] {
    [
        f32_to_f16(value[0]),
        f32_to_f16(value[1]),
        f32_to_f16(value[2]),
    ]
}

fn f32_to_f16(value: f32) -> u16 {
    if !value.is_finite() {
        return 0;
    }
    // Clamp to the finite half-float range before bit conversion.
    let value = value.clamp(-65504.0, 65504.0);
    let n = value.to_bits();
    if (n & 0x7FFF_FFFF) == 0 {
        return (n >> 16) as u16;
    }
    let sign = (n >> 16) & 0x8000;
    let expo = (((n & 0x7f80_0000) - 0x3800_0000) >> 13) & 0x7c00;
    let base = (n >> 13) & 0x03ff;
    (sign | expo | base) as u16
}

fn quantize_quat_component(value: f32) -> u16 {
    const SCALE: f32 = std::f32::consts::SQRT_2 / 32767.0;
    const OFFSET: f32 = -std::f32::consts::SQRT_2 / 2.0;
    let normalized = (value - OFFSET) / SCALE;
    normalized.round().clamp(0.0, 32767.0) as u16
}

fn quaternion_key(value: [f32; 4]) -> [u16; 3] {
    let q = normalize_quat_array(value);
    let mut largest = 0usize;
    let mut largest_abs = q[0].abs();
    for i in 1..4 {
        if q[i].abs() > largest_abs {
            largest = i;
            largest_abs = q[i].abs();
        }
    }
    let sign = if q[largest] < 0.0 { 1u16 } else { 0u16 };
    let sign_factor = if sign == 1 { -1.0f32 } else { 1.0f32 };
    let mut components = [0u16; 3];
    let mut out_index = 0usize;
    for i in 0..4 {
        if i == largest {
            continue;
        }
        components[out_index] = quantize_quat_component(q[i] * sign_factor);
        out_index += 1;
    }
    let v0 = components[0] as u32;
    let v1 = components[1] as u32;
    let v2 = components[2] as u32;
    let k0 = (largest as u16) | (sign << 2) | (((v0 & 0x1fff) as u16) << 3);
    let k1 = (((v0 >> 13) & 0x3) as u16) | (((v1 & 0x3fff) as u16) << 2);
    let k2 = (((v1 >> 14) & 0x1) as u16) | (((v2 & 0x7fff) as u16) << 1);
    [k0, k1, k2]
}

struct ArchiveWriter {
    bytes: Vec<u8>,
}

impl ArchiveWriter {
    fn new() -> Self {
        // Little-endian archive marker.
        Self { bytes: vec![1] }
    }

    fn u8(&mut self, value: u8) {
        self.bytes.push(value);
    }

    fn u16(&mut self, value: u16) {
        self.bytes.extend_from_slice(&value.to_le_bytes());
    }

    fn i16(&mut self, value: i16) {
        self.bytes.extend_from_slice(&value.to_le_bytes());
    }

    fn u32(&mut self, value: u32) {
        self.bytes.extend_from_slice(&value.to_le_bytes());
    }

    fn f32(&mut self, value: f32) {
        self.bytes.extend_from_slice(&value.to_le_bytes());
    }

    fn tag(&mut self, tag: &str) {
        self.bytes.extend_from_slice(tag.as_bytes());
        self.bytes.push(0);
    }
}
