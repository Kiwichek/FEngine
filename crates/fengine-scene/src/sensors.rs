//! Raycast, lidar, depth camera, IMU, encoder and sensor-noise components (local forward is `-Z`).

use std::collections::{HashMap, VecDeque};

use fengine_math::{Quat, Vec3};
use rapier3d::prelude::*;
use serde::{Deserialize, Serialize};

use crate::{JointKind, NodeId, SceneWorld};

pub const MAX_RAYCAST_SENSOR_RAYS: u32 = 256;
pub const MAX_RAYCAST_SENSOR_DISTANCE: f32 = 10_000.0;
pub const MAX_RAYCAST_SENSOR_ANGLE_DEGREES: f32 = 3600.0;
pub const MAX_LIDAR_3D_HORIZONTAL_RAYS: u32 = 4096;
pub const MAX_LIDAR_3D_VERTICAL_RINGS: u32 = 512;
pub const MAX_LIDAR_3D_RAYS: u32 = 1_048_576;
pub const MAX_DEPTH_CAMERA_DIMENSION: u32 = 1024;
pub const MAX_DEPTH_CAMERA_FOV_DEGREES: f32 = 170.0;

fn default_ray_count() -> u32 {
    9
}
fn default_fov_degrees() -> f32 {
    120.0
}
fn default_max_distance() -> f32 {
    10.0
}
fn default_true() -> bool {
    true
}

/// Horizontal fan of Rapier3D raycasts mounted on a node (ignores its own rigid body).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RaycastSensorComponent {
    #[serde(default = "default_ray_count")]
    pub ray_count: u32,
    #[serde(default = "default_fov_degrees")]
    pub fov_degrees: f32,
    #[serde(default = "default_max_distance")]
    pub max_distance: f32,
    #[serde(default)]
    pub yaw_degrees: f32,
    #[serde(default)]
    pub pitch_degrees: f32,
    #[serde(default)]
    pub origin_offset: Vec3,
}

impl Default for RaycastSensorComponent {
    fn default() -> Self {
        Self {
            ray_count: default_ray_count(),
            fov_degrees: default_fov_degrees(),
            max_distance: default_max_distance(),
            yaw_degrees: 0.0,
            pitch_degrees: 0.0,
            origin_offset: Vec3::ZERO,
        }
    }
}

/// Selects state values packed as: `[pos(3), rot(4), linvel(3), angvel(3), target_rel(3)+dist(1)]`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StateExtractorComponent {
    #[serde(default = "default_true")]
    pub position: bool,
    #[serde(default = "default_true")]
    pub rotation: bool,
    #[serde(default = "default_true")]
    pub linear_velocity: bool,
    #[serde(default)]
    pub angular_velocity: bool,
    #[serde(default)]
    pub target: Option<NodeId>,
}

impl Default for StateExtractorComponent {
    fn default() -> Self {
        Self {
            position: true,
            rotation: true,
            linear_velocity: true,
            angular_velocity: false,
            target: None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ContactInfo {
    pub other: Option<NodeId>,
    pub normal: Vec3,
    pub total_impulse: f32,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RaycastSensorRay {
    pub origin: Vec3,
    pub direction: Vec3,
    pub distance: f32,
    pub hit: bool,
}

impl RaycastSensorRay {
    pub fn end(&self) -> Vec3 {
        self.origin + self.direction * self.distance
    }
}

pub fn validate_raycast_sensor(component: &RaycastSensorComponent) -> Result<(), String> {
    if !(1..=MAX_RAYCAST_SENSOR_RAYS).contains(&component.ray_count) {
        return Err(format!(
            "ray_count must be in 1..={MAX_RAYCAST_SENSOR_RAYS}, got {}",
            component.ray_count
        ));
    }
    if !component.fov_degrees.is_finite() || !(0.0..=360.0).contains(&component.fov_degrees) {
        return Err("fov_degrees must be finite and in 0..=360".into());
    }
    if !component.max_distance.is_finite()
        || component.max_distance <= 0.0
        || component.max_distance > MAX_RAYCAST_SENSOR_DISTANCE
    {
        return Err(format!(
            "max_distance must be finite and in (0, {MAX_RAYCAST_SENSOR_DISTANCE}]"
        ));
    }
    if !component.yaw_degrees.is_finite()
        || component.yaw_degrees.abs() > MAX_RAYCAST_SENSOR_ANGLE_DEGREES
    {
        return Err(format!(
            "yaw_degrees must be finite and within ±{MAX_RAYCAST_SENSOR_ANGLE_DEGREES}"
        ));
    }
    if !component.pitch_degrees.is_finite()
        || component.pitch_degrees.abs() > MAX_RAYCAST_SENSOR_ANGLE_DEGREES
    {
        return Err(format!(
            "pitch_degrees must be finite and within ±{MAX_RAYCAST_SENSOR_ANGLE_DEGREES}"
        ));
    }
    if !component.origin_offset.is_finite() || component.origin_offset.abs().max_element() > 1.0e6 {
        return Err("origin_offset must be finite and within ±1e6".into());
    }
    Ok(())
}

/// Yaw angles (radians around +Y, relative to `-Z`) for each ray in the fan.
pub fn raycast_sensor_angles(component: &RaycastSensorComponent) -> Vec<f32> {
    let count = component.ray_count.clamp(1, MAX_RAYCAST_SENSOR_RAYS) as usize;
    let fov = if component.fov_degrees.is_finite() {
        component.fov_degrees.clamp(0.0, 360.0)
    } else {
        0.0
    };
    let yaw = if component.yaw_degrees.is_finite() {
        component.yaw_degrees.to_radians()
    } else {
        0.0
    };
    if count == 1 {
        return vec![yaw];
    }
    if (fov - 360.0).abs() < 1e-3 {
        let step = std::f32::consts::TAU / count as f32;
        return (0..count).map(|i| yaw + i as f32 * step).collect();
    }
    let half = fov.to_radians() * 0.5;
    let step = fov.to_radians() / (count - 1) as f32;
    (0..count).map(|i| yaw - half + i as f32 * step).collect()
}

pub fn raycast_sensor_local_directions(component: &RaycastSensorComponent) -> Vec<Vec3> {
    let pitch = if component.pitch_degrees.is_finite() {
        component.pitch_degrees.to_radians()
    } else {
        0.0
    };
    let pitch_rotation = Quat::from_rotation_x(pitch);
    raycast_sensor_angles(component)
        .into_iter()
        .map(|angle| {
            let dir = Quat::from_rotation_y(angle) * pitch_rotation * Vec3::NEG_Z;
            dir.normalize_or_zero()
        })
        .collect()
}

fn default_lidar_horizontal_rays() -> u32 {
    360
}
fn default_lidar_vertical_rings() -> u32 {
    16
}
fn default_lidar_vertical_fov_degrees() -> f32 {
    30.0
}
fn default_camera_width() -> u32 {
    64
}
fn default_camera_height() -> u32 {
    48
}
fn default_camera_fov_degrees() -> f32 {
    90.0
}

/// 3D spinning lidar: a grid of Rapier3D rays (ignores the node's own rigid body).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Lidar3dComponent {
    #[serde(default = "default_lidar_horizontal_rays")]
    pub horizontal_rays: u32,
    #[serde(default = "default_lidar_vertical_rings")]
    pub vertical_rings: u32,
    #[serde(default = "default_fov_degrees")]
    pub horizontal_fov_degrees: f32,
    #[serde(default = "default_lidar_vertical_fov_degrees")]
    pub vertical_fov_degrees: f32,
    #[serde(default = "default_max_distance")]
    pub max_distance: f32,
    #[serde(default)]
    pub origin_offset: Vec3,
}

impl Default for Lidar3dComponent {
    fn default() -> Self {
        Self {
            horizontal_rays: default_lidar_horizontal_rays(),
            vertical_rings: default_lidar_vertical_rings(),
            horizontal_fov_degrees: default_fov_degrees(),
            vertical_fov_degrees: default_lidar_vertical_fov_degrees(),
            max_distance: default_max_distance(),
            origin_offset: Vec3::ZERO,
        }
    }
}

pub fn validate_lidar_3d(component: &Lidar3dComponent) -> Result<(), String> {
    if !(1..=MAX_LIDAR_3D_HORIZONTAL_RAYS).contains(&component.horizontal_rays) {
        return Err(format!(
            "horizontal_rays must be in 1..={MAX_LIDAR_3D_HORIZONTAL_RAYS}, got {}",
            component.horizontal_rays
        ));
    }
    if !(1..=MAX_LIDAR_3D_VERTICAL_RINGS).contains(&component.vertical_rings) {
        return Err(format!(
            "vertical_rings must be in 1..={MAX_LIDAR_3D_VERTICAL_RINGS}, got {}",
            component.vertical_rings
        ));
    }
    if component
        .horizontal_rays
        .saturating_mul(component.vertical_rings)
        > MAX_LIDAR_3D_RAYS
    {
        return Err(format!(
            "lidar ray count exceeds the {MAX_LIDAR_3D_RAYS} ray limit"
        ));
    }
    if !component.horizontal_fov_degrees.is_finite()
        || !(0.0..=360.0).contains(&component.horizontal_fov_degrees)
    {
        return Err("horizontal_fov_degrees must be finite and in 0..=360".into());
    }
    if !component.vertical_fov_degrees.is_finite()
        || !(0.0..=180.0).contains(&component.vertical_fov_degrees)
    {
        return Err("vertical_fov_degrees must be finite and in 0..=180".into());
    }
    if !component.max_distance.is_finite()
        || component.max_distance <= 0.0
        || component.max_distance > MAX_RAYCAST_SENSOR_DISTANCE
    {
        return Err(format!(
            "max_distance must be finite and in (0, {MAX_RAYCAST_SENSOR_DISTANCE}]"
        ));
    }
    if !component.origin_offset.is_finite() || component.origin_offset.abs().max_element() > 1.0e6 {
        return Err("origin_offset must be finite and within ±1e6".into());
    }
    Ok(())
}

/// Angles (radians) of a fan around zero; a full 360° fan is evenly spaced without duplicates.
fn fan_angles(count: usize, fov_degrees: f32) -> Vec<f32> {
    let fov = fov_degrees.to_radians();
    if count <= 1 {
        return vec![0.0];
    }
    if (fov_degrees - 360.0).abs() < 1e-3 {
        let step = std::f32::consts::TAU / count as f32;
        return (0..count).map(|i| i as f32 * step).collect();
    }
    let half = fov * 0.5;
    let step = fov / (count - 1) as f32;
    (0..count).map(|i| -half + i as f32 * step).collect()
}

/// Local ray directions in ring-major order (ring 0 is the lowest elevation).
pub fn lidar_3d_local_directions(component: &Lidar3dComponent) -> Vec<Vec3> {
    let horizontal = component.horizontal_rays.clamp(1, MAX_LIDAR_3D_HORIZONTAL_RAYS) as usize;
    let vertical = component.vertical_rings.clamp(1, MAX_LIDAR_3D_VERTICAL_RINGS) as usize;
    let azimuths = fan_angles(horizontal, component.horizontal_fov_degrees);
    let elevations = fan_angles(vertical, component.vertical_fov_degrees);
    let mut directions = Vec::with_capacity(horizontal * vertical);
    for elevation in elevations {
        let pitch = Quat::from_rotation_x(elevation);
        for &azimuth in &azimuths {
            let direction = Quat::from_rotation_y(azimuth) * pitch * Vec3::NEG_Z;
            directions.push(direction.normalize_or_zero());
        }
    }
    directions
}

/// Headless depth/segmentation camera: a perspective grid of Rapier3D rays.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DepthCameraComponent {
    #[serde(default = "default_camera_width")]
    pub width: u32,
    #[serde(default = "default_camera_height")]
    pub height: u32,
    #[serde(default = "default_camera_fov_degrees")]
    pub fov_degrees: f32,
    #[serde(default = "default_max_distance")]
    pub max_distance: f32,
    #[serde(default)]
    pub origin_offset: Vec3,
}

impl Default for DepthCameraComponent {
    fn default() -> Self {
        Self {
            width: default_camera_width(),
            height: default_camera_height(),
            fov_degrees: default_camera_fov_degrees(),
            max_distance: default_max_distance(),
            origin_offset: Vec3::ZERO,
        }
    }
}

pub fn validate_depth_camera(component: &DepthCameraComponent) -> Result<(), String> {
    if !(1..=MAX_DEPTH_CAMERA_DIMENSION).contains(&component.width) {
        return Err(format!(
            "width must be in 1..={MAX_DEPTH_CAMERA_DIMENSION}, got {}",
            component.width
        ));
    }
    if !(1..=MAX_DEPTH_CAMERA_DIMENSION).contains(&component.height) {
        return Err(format!(
            "height must be in 1..={MAX_DEPTH_CAMERA_DIMENSION}, got {}",
            component.height
        ));
    }
    if !component.fov_degrees.is_finite()
        || !(0.0..=MAX_DEPTH_CAMERA_FOV_DEGREES).contains(&component.fov_degrees)
    {
        return Err(format!(
            "fov_degrees must be finite and in 0..={MAX_DEPTH_CAMERA_FOV_DEGREES}"
        ));
    }
    if !component.max_distance.is_finite()
        || component.max_distance <= 0.0
        || component.max_distance > MAX_RAYCAST_SENSOR_DISTANCE
    {
        return Err(format!(
            "max_distance must be finite and in (0, {MAX_RAYCAST_SENSOR_DISTANCE}]"
        ));
    }
    if !component.origin_offset.is_finite() || component.origin_offset.abs().max_element() > 1.0e6 {
        return Err("origin_offset must be finite and within ±1e6".into());
    }
    Ok(())
}

/// Local camera ray directions in row-major order (top-left first), vertical FOV.
pub fn depth_camera_local_directions(component: &DepthCameraComponent) -> Vec<Vec3> {
    let width = component.width.max(1) as usize;
    let height = component.height.max(1) as usize;
    let fov = component
        .fov_degrees
        .clamp(0.0, MAX_DEPTH_CAMERA_FOV_DEGREES)
        .to_radians();
    let tan_half = (fov * 0.5).tan();
    let aspect = width as f32 / height as f32;
    let mut directions = Vec::with_capacity(width * height);
    for y in 0..height {
        let ndc_y = 1.0 - 2.0 * (y as f32 + 0.5) / height as f32;
        for x in 0..width {
            let ndc_x = 2.0 * (x as f32 + 0.5) / width as f32 - 1.0;
            let direction = Vec3::new(ndc_x * aspect * tan_half, ndc_y * tan_half, -1.0);
            directions.push(direction.normalize_or_zero());
        }
    }
    directions
}

/// Inertial measurement unit mounted on a node.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ImuComponent {
    #[serde(default = "default_true")]
    pub include_gravity: bool,
}

impl Default for ImuComponent {
    fn default() -> Self {
        Self {
            include_gravity: true,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ImuReading {
    pub accel: Vec3,
    pub gyro: Vec3,
}

/// Sim-to-real sensor corruption parameters.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SensorNoiseConfig {
    #[serde(default)]
    pub gaussian_std: f32,
    #[serde(default)]
    pub bias_drift_rate: f32,
    #[serde(default)]
    pub dropout_prob: f32,
    #[serde(default)]
    pub latency_steps: usize,
}

impl Default for SensorNoiseConfig {
    fn default() -> Self {
        Self {
            gaussian_std: 0.0,
            bias_drift_rate: 0.0,
            dropout_prob: 0.0,
            latency_steps: 0,
        }
    }
}

/// Deterministic sensor noise pipeline: bias drift, Gaussian noise, dropout, latency.
#[derive(Debug, Clone)]
pub struct SensorNoiseModel {
    config: SensorNoiseConfig,
    rng_state: u64,
    gaussian_spare: Option<f32>,
    bias: Vec<f32>,
    delay: VecDeque<Vec<f32>>,
}

impl SensorNoiseModel {
    pub fn new(config: SensorNoiseConfig, seed: u64) -> Self {
        Self {
            config,
            rng_state: seed ^ 0x9E37_79B9_7F4A_7C15,
            gaussian_spare: None,
            bias: Vec::new(),
            delay: VecDeque::new(),
        }
    }

    pub fn config(&self) -> &SensorNoiseConfig {
        &self.config
    }

    /// SplitMix64, uniform in `[0, 1)`.
    fn next_unit(&mut self) -> f32 {
        self.rng_state = self.rng_state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.rng_state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        (z >> 11) as f32 / (1u64 << 53) as f32
    }

    /// Box-Muller Gaussian sample.
    fn next_gaussian(&mut self) -> f32 {
        if let Some(spare) = self.gaussian_spare.take() {
            return spare;
        }
        let u1 = self.next_unit().max(f32::MIN_POSITIVE);
        let u2 = self.next_unit();
        let magnitude = (-2.0 * u1.ln()).sqrt();
        let angle = std::f32::consts::TAU * u2;
        self.gaussian_spare = Some(magnitude * angle.sin());
        magnitude * angle.cos()
    }

    pub fn apply(&mut self, raw: &[f32], dt: f32) -> Vec<f32> {
        let dt = if dt.is_finite() && dt > 0.0 { dt } else { 0.0 };
        let len = raw.len();
        if self.bias.len() != len {
            self.bias.clear();
            self.bias.resize(len, 0.0);
            self.delay.clear();
        }
        let config = self.config;
        let drift_scale = config.bias_drift_rate * dt;
        let mut noisy = Vec::with_capacity(len);
        for (index, value) in raw.iter().copied().enumerate() {
            let drift = self.next_gaussian() * drift_scale;
            self.bias[index] += drift;
            let mut sample = value + self.bias[index] + self.next_gaussian() * config.gaussian_std;
            if config.dropout_prob > 0.0 && self.next_unit() < config.dropout_prob {
                sample = 0.0;
            }
            noisy.push(if sample.is_finite() { sample } else { 0.0 });
        }
        self.delay.push_back(noisy);
        if self.delay.len() > config.latency_steps {
            self.delay.pop_front().unwrap_or_else(|| vec![0.0; len])
        } else {
            vec![0.0; len]
        }
    }
}

fn normalized_rotation(rotation: Quat) -> Quat {
    if rotation.is_finite() && rotation.length_squared() > 1e-12 {
        rotation.normalize()
    } else {
        Quat::IDENTITY
    }
}

fn sensor_quat(i: Real, j: Real, k: Real, w: Real) -> Quat {
    normalized_rotation(Quat::from_xyzw(i, j, k, w))
}

fn sensor_vec(x: Real, y: Real, z: Real) -> Vec3 {
    Vec3::new(x, y, z)
}

fn body_rotation(body: &RigidBody) -> Quat {
    let rotation = body.rotation();
    sensor_quat(rotation.i, rotation.j, rotation.k, rotation.w)
}

fn body_vec(v: &Vector<Real>) -> Vec3 {
    sensor_vec(v.x, v.y, v.z)
}

impl SceneWorld {
    pub fn raycast_sensor(&self, node_id: NodeId) -> Vec<RaycastSensorRay> {
        let Some(node) = self.nodes.get(node_id) else {
            return Vec::new();
        };
        if !node.enabled {
            return Vec::new();
        }
        let Some(component) = node.raycast_sensor.as_ref() else {
            return Vec::new();
        };

        let world = self.world_matrix(node_id);
        let (_, rotation, _) = world.to_scale_rotation_translation();
        let rotation = normalized_rotation(rotation);
        let origin = world.transform_point3(component.origin_offset);
        if !origin.is_finite() {
            return Vec::new();
        }

        let max_distance = if component.max_distance.is_finite() {
            component
                .max_distance
                .clamp(0.001, MAX_RAYCAST_SENSOR_DISTANCE)
        } else {
            default_max_distance()
        };

        // A chassis must not detect its own collider.
        let mut filter = QueryFilter::default();
        if let Some(handle) = node.rigid_body {
            filter = filter.exclude_rigid_body(handle);
        }

        raycast_sensor_local_directions(component)
            .into_iter()
            .map(|local_dir| {
                let direction = rotation * local_dir;
                if !direction.is_finite() || direction.length_squared() < 1e-8 {
                    return RaycastSensorRay {
                        origin,
                        direction: Vec3::NEG_Z,
                        distance: max_distance,
                        hit: false,
                    };
                }
                let direction = direction.normalize();
                let ray = Ray::new(
                    point![origin.x, origin.y, origin.z],
                    vector![direction.x, direction.y, direction.z],
                );
                match self.query_pipeline.cast_ray(
                    &self.rigid_body_set,
                    &self.collider_set,
                    &ray,
                    max_distance,
                    true,
                    filter,
                ) {
                    Some((_, toi)) if toi.is_finite() => RaycastSensorRay {
                        origin,
                        direction,
                        distance: toi.clamp(0.0, max_distance),
                        hit: true,
                    },
                    _ => RaycastSensorRay {
                        origin,
                        direction,
                        distance: max_distance,
                        hit: false,
                    },
                }
            })
            .collect()
    }

    pub fn raycast_sensor_distances(&self, node_id: NodeId) -> Vec<f32> {
        self.raycast_sensor(node_id)
            .into_iter()
            .map(|ray| ray.distance)
            .collect()
    }

    fn cast_sensor_ray(
        &self,
        origin: Vec3,
        direction: Vec3,
        max_distance: f32,
        filter: QueryFilter,
    ) -> Option<(ColliderHandle, f32)> {
        if !direction.is_finite() || direction.length_squared() < 1e-8 {
            return None;
        }
        let direction = direction.normalize();
        let ray = Ray::new(
            point![origin.x, origin.y, origin.z],
            vector![direction.x, direction.y, direction.z],
        );
        match self.query_pipeline.cast_ray(
            &self.rigid_body_set,
            &self.collider_set,
            &ray,
            max_distance,
            true,
            filter,
        ) {
            Some((collider, toi)) if toi.is_finite() => Some((collider, toi.clamp(0.0, max_distance))),
            _ => None,
        }
    }

    /// Grid of Rapier3D lidar rays, ring-major, `max_distance` on miss.
    pub fn lidar_3d_distances(&self, node_id: NodeId) -> Vec<f32> {
        let Some(node) = self.nodes.get(node_id) else {
            return Vec::new();
        };
        if !node.enabled {
            return Vec::new();
        }
        let Some(component) = node.lidar_3d.as_ref() else {
            return Vec::new();
        };
        if validate_lidar_3d(component).is_err() {
            return Vec::new();
        }
        let world = self.world_matrix(node_id);
        let (_, rotation, _) = world.to_scale_rotation_translation();
        let rotation = normalized_rotation(rotation);
        let origin = world.transform_point3(component.origin_offset);
        if !origin.is_finite() {
            return Vec::new();
        }
        let max_distance = component
            .max_distance
            .clamp(0.001, MAX_RAYCAST_SENSOR_DISTANCE);
        let mut filter = QueryFilter::default();
        if let Some(handle) = node.rigid_body {
            filter = filter.exclude_rigid_body(handle);
        }
        lidar_3d_local_directions(component)
            .into_iter()
            .map(|local| {
                self.cast_sensor_ray(origin, rotation * local, max_distance, filter)
                    .map_or(max_distance, |(_, toi)| toi)
            })
            .collect()
    }

    fn camera_setup(
        &self,
        node_id: NodeId,
    ) -> Option<(Vec3, Quat, DepthCameraComponent, f32, QueryFilter)> {
        let node = self.nodes.get(node_id)?;
        if !node.enabled {
            return None;
        }
        let component = node.depth_camera.clone()?;
        validate_depth_camera(&component).ok()?;
        let world = self.world_matrix(node_id);
        let (_, rotation, _) = world.to_scale_rotation_translation();
        let rotation = normalized_rotation(rotation);
        let origin = world.transform_point3(component.origin_offset);
        if !origin.is_finite() {
            return None;
        }
        let max_distance = component
            .max_distance
            .clamp(0.001, MAX_RAYCAST_SENSOR_DISTANCE);
        let mut filter = QueryFilter::default();
        if let Some(handle) = node.rigid_body {
            filter = filter.exclude_rigid_body(handle);
        }
        Some((origin, rotation, component, max_distance, filter))
    }

    /// Flat row-major depth buffer (`max_distance` on miss).
    pub fn depth_camera(&self, node_id: NodeId) -> Vec<f32> {
        let Some((origin, rotation, component, max_distance, filter)) = self.camera_setup(node_id)
        else {
            return Vec::new();
        };
        depth_camera_local_directions(&component)
            .into_iter()
            .map(|local| {
                self.cast_sensor_ray(origin, rotation * local, max_distance, filter)
                    .map_or(max_distance, |(_, toi)| toi)
            })
            .collect()
    }

    /// Flat row-major id buffer: `0` on miss, else the 1-based scene node index.
    pub fn segmentation_camera(&self, node_id: NodeId) -> Vec<u32> {
        let Some((origin, rotation, component, max_distance, filter)) = self.camera_setup(node_id)
        else {
            return Vec::new();
        };
        let index_by_body: HashMap<RigidBodyHandle, u32> = self
            .nodes
            .iter()
            .enumerate()
            .filter_map(|(index, (_, node))| {
                node.rigid_body.map(|handle| (handle, index as u32 + 1))
            })
            .collect();
        depth_camera_local_directions(&component)
            .into_iter()
            .map(|local| {
                let Some((collider, _)) =
                    self.cast_sensor_ray(origin, rotation * local, max_distance, filter)
                else {
                    return 0;
                };
                self.collider_set
                    .get(collider)
                    .and_then(|collider| collider.parent())
                    .and_then(|body| index_by_body.get(&body).copied())
                    .unwrap_or(0)
            })
            .collect()
    }

    /// IMU reading: gyro in the local frame, accel from gravity (when enabled) in the local frame.
    pub fn imu_reading(&self, node_id: NodeId) -> Option<ImuReading> {
        let node = self.nodes.get(node_id)?;
        if !node.enabled {
            return None;
        }
        let component = node.imu?;
        let (rotation, angvel) = match node.rigid_body.and_then(|h| self.rigid_body_set.get(h)) {
            Some(body) => {
                let r = body.rotation();
                let w = body.angvel();
                (
                    normalized_rotation(Quat::from_xyzw(r.i, r.j, r.k, r.w)),
                    Vec3::new(w.x, w.y, w.z),
                )
            }
            None => {
                let world = self.world_matrix(node_id);
                let (_, rotation, _) = world.to_scale_rotation_translation();
                (normalized_rotation(rotation), Vec3::ZERO)
            }
        };
        let inverse = rotation.inverse();
        let gyro = inverse * angvel;
        let accel = if component.include_gravity {
            inverse * Vec3::new(self.gravity.x, self.gravity.y, self.gravity.z)
        } else {
            Vec3::ZERO
        };
        Some(ImuReading { accel, gyro })
    }

    /// `(position_or_angle, velocity)` for the node's revolute/prismatic joint.
    pub fn joint_state(&self, node_id: NodeId) -> Option<(f32, f32)> {
        let node = self.nodes.get(node_id)?;
        if !node.enabled {
            return None;
        }
        let joint = node.joint.as_ref()?;
        let child_body = node
            .rigid_body
            .and_then(|handle| self.rigid_body_set.get(handle))?;
        let parent_body = self
            .nodes
            .get(joint.parent)
            .and_then(|parent| parent.rigid_body)
            .and_then(|handle| self.rigid_body_set.get(handle))?;
        let (axis, revolute) = match &joint.kind {
            JointKind::Revolute { axis } => (*axis, true),
            JointKind::Prismatic { axis } => (*axis, false),
            JointKind::Spherical | JointKind::Fixed => return None,
        };
        if !axis.is_finite() || axis.length_squared() < 1e-12 {
            return None;
        }
        let parent_rotation = body_rotation(parent_body);
        let child_rotation = body_rotation(child_body);
        let world_axis = parent_rotation * axis.normalize();
        if revolute {
            let relative = child_rotation * parent_rotation.inverse();
            let (relative_axis, relative_angle) = relative.to_axis_angle();
            let angle = relative_angle * relative_axis.dot(world_axis);
            let velocity = (body_vec(child_body.angvel()) - body_vec(parent_body.angvel()))
                .dot(world_axis);
            Some((angle, velocity))
        } else {
            let parent_anchor = body_vec(parent_body.translation())
                + parent_rotation * joint.local_anchor_parent;
            let child_anchor =
                body_vec(child_body.translation()) + child_rotation * joint.local_anchor_child;
            let position = (child_anchor - parent_anchor).dot(world_axis);
            let velocity =
                (body_vec(child_body.linvel()) - body_vec(parent_body.linvel())).dot(world_axis);
            Some((position, velocity))
        }
    }

    pub fn state_observation(&self, node_id: NodeId) -> Vec<f32> {
        let Some(node) = self.nodes.get(node_id) else {
            return Vec::new();
        };
        if !node.enabled {
            return Vec::new();
        }
        let Some(extractor) = node.state_extractor.as_ref() else {
            return Vec::new();
        };

        let world = self.world_matrix(node_id);
        let (_, rotation, translation) = world.to_scale_rotation_translation();
        let mut out = Vec::with_capacity(16);

        if extractor.position {
            out.extend(translation.to_array());
        }
        if extractor.rotation {
            let rotation = normalized_rotation(rotation);
            out.extend([rotation.x, rotation.y, rotation.z, rotation.w]);
        }

        let body = node
            .rigid_body
            .and_then(|handle| self.rigid_body_set.get(handle));
        if extractor.linear_velocity {
            match body {
                Some(body) => {
                    let v = body.linvel();
                    out.extend([v.x, v.y, v.z]);
                }
                None => out.extend([0.0; 3]),
            }
        }
        if extractor.angular_velocity {
            match body {
                Some(body) => {
                    let w = body.angvel();
                    out.extend([w.x, w.y, w.z]);
                }
                None => out.extend([0.0; 3]),
            }
        }
        if let Some(target) = extractor.target {
            if self.nodes.contains_key(target) {
                let target_pos = self.world_matrix(target).transform_point3(Vec3::ZERO);
                let relative = target_pos - translation;
                out.extend(relative.to_array());
                out.push(relative.length());
            } else {
                // Missing target keeps the observation size stable.
                out.extend([0.0; 4]);
            }
        }
        out
    }

    pub fn observation(&self, node_id: NodeId) -> Vec<f32> {
        let mut out = self.state_observation(node_id);
        out.extend(self.raycast_sensor_distances(node_id));
        out
    }

    fn collider_for_node(&self, node_id: NodeId) -> Option<ColliderHandle> {
        let node = self.nodes.get(node_id)?;
        if !node.enabled {
            return None;
        }
        let body = node.rigid_body?;
        self.collider_set
            .iter()
            .find(|(_, collider)| collider.parent() == Some(body))
            .map(|(handle, _)| handle)
    }

    fn node_for_rigid_body(&self, handle: RigidBodyHandle) -> Option<NodeId> {
        self.nodes
            .iter()
            .find(|(_, node)| node.rigid_body == Some(handle))
            .map(|(id, _)| id)
    }

    /// Active contacts for a node, read from Rapier3D's narrow phase.
    pub fn contacts(&self, node_id: NodeId) -> Vec<ContactInfo> {
        let Some(collider) = self.collider_for_node(node_id) else {
            return Vec::new();
        };
        let mut contacts = Vec::new();
        for pair in self.narrow_phase.contact_pairs_with(collider) {
            if !pair.has_any_active_contact {
                continue;
            }
            let (other_collider, flip) = if pair.collider1 == collider {
                (pair.collider2, 1.0)
            } else {
                (pair.collider1, -1.0)
            };
            let normal = pair
                .manifolds
                .iter()
                .find(|manifold| !manifold.data.solver_contacts.is_empty())
                .or_else(|| pair.manifolds.first())
                .map(|manifold| {
                    Vec3::new(
                        manifold.data.normal.x,
                        manifold.data.normal.y,
                        manifold.data.normal.z,
                    ) * flip
                })
                .unwrap_or(Vec3::ZERO);
            let other = self
                .collider_set
                .get(other_collider)
                .and_then(|collider| collider.parent())
                .and_then(|handle| self.node_for_rigid_body(handle));
            contacts.push(ContactInfo {
                other,
                normal,
                total_impulse: pair.total_impulse_magnitude(),
            });
        }
        contacts
    }

    pub fn is_in_contact(&self, node_id: NodeId) -> bool {
        let Some(collider) = self.collider_for_node(node_id) else {
            return false;
        };
        self.narrow_phase
            .contact_pairs_with(collider)
            .any(|pair| pair.has_any_active_contact)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{JointComponent, JointKind, JointMotor, PhysicsBodyType, PhysicsComponent};
    use std::f32::consts::{FRAC_PI_2, FRAC_PI_4};

    fn static_box(scene: &mut SceneWorld, name: &str, pos: Vec3, half_extents: Vec3) -> NodeId {
        let id = scene.spawn_node(name, None);
        scene.nodes[id].transform.translation = pos;
        scene.nodes[id].physics = Some(PhysicsComponent {
            body_type: PhysicsBodyType::Static,
            half_extents,
            restitution: 0.2,
            friction: 0.6,
            initial_velocity: Vec3::ZERO,
        });
        id
    }

    #[test]
    fn fan_angles_cover_edges_and_full_circle_without_duplicates() {
        let mut sensor = RaycastSensorComponent {
            ray_count: 3,
            fov_degrees: 90.0,
            ..Default::default()
        };
        let angles = raycast_sensor_angles(&sensor);
        assert_eq!(angles.len(), 3);
        assert!((angles[0] + FRAC_PI_4).abs() < 1e-5);
        assert!(angles[1].abs() < 1e-5);
        assert!((angles[2] - FRAC_PI_4).abs() < 1e-5);

        sensor.ray_count = 4;
        sensor.fov_degrees = 360.0;
        let angles = raycast_sensor_angles(&sensor);
        assert_eq!(angles.len(), 4);
        assert!(angles[0].abs() < 1e-5);
        assert!((angles[1] - FRAC_PI_2).abs() < 1e-5);
        assert!((angles[3] - 3.0 * FRAC_PI_2).abs() < 1e-5);
        // first ray is not repeated at the end
        assert!((angles[3] - angles[0]).abs() > 1.0);
    }

    #[test]
    fn single_ray_points_forward_and_pitch_lifts_it() {
        let mut sensor = RaycastSensorComponent {
            ray_count: 1,
            fov_degrees: 0.0,
            pitch_degrees: 30.0,
            ..Default::default()
        };
        let dirs = raycast_sensor_local_directions(&sensor);
        assert_eq!(dirs.len(), 1);
        assert!(dirs[0].z < 0.0);
        assert!(dirs[0].y > 0.0);
        assert!((dirs[0].length() - 1.0).abs() < 1e-5);

        sensor.pitch_degrees = 0.0;
        let dirs = raycast_sensor_local_directions(&sensor);
        assert!((dirs[0] - Vec3::NEG_Z).length() < 1e-5);
    }

    #[test]
    fn raycast_sensor_reports_distance_to_wall() {
        let mut scene = SceneWorld::new();
        static_box(
            &mut scene,
            "Wall",
            Vec3::new(0.0, 0.0, -4.0),
            Vec3::new(2.0, 2.0, 0.5),
        );
        let sensor = scene.spawn_node("Robot", None);
        scene.nodes[sensor].raycast_sensor = Some(RaycastSensorComponent {
            ray_count: 1,
            fov_degrees: 0.0,
            max_distance: 10.0,
            ..Default::default()
        });
        scene.rebuild_physics();

        let rays = scene.raycast_sensor(sensor);
        assert_eq!(rays.len(), 1);
        assert!(rays[0].hit);
        // wall's near face is at z = -3.5
        assert!((rays[0].distance - 3.5).abs() < 1e-4, "{rays:?}");
        assert!((rays[0].end().z + 3.5).abs() < 1e-4);
        assert_eq!(
            scene.raycast_sensor_distances(sensor),
            vec![rays[0].distance]
        );
    }

    #[test]
    fn raycast_sensor_misses_report_max_distance() {
        let mut scene = SceneWorld::new();
        let sensor = scene.spawn_node("Robot", None);
        scene.nodes[sensor].raycast_sensor = Some(RaycastSensorComponent {
            ray_count: 2,
            fov_degrees: 90.0,
            max_distance: 7.5,
            ..Default::default()
        });
        scene.rebuild_physics();

        let rays = scene.raycast_sensor(sensor);
        assert_eq!(rays.len(), 2);
        assert!(rays.iter().all(|ray| !ray.hit && ray.distance == 7.5));
    }

    #[test]
    fn raycast_sensor_ignores_its_own_rigid_body() {
        let mut scene = SceneWorld::new();
        static_box(
            &mut scene,
            "Wall",
            Vec3::new(0.0, 0.0, -4.0),
            Vec3::new(2.0, 2.0, 0.5),
        );
        // The sensor sits inside its own dynamic chassis box.
        let robot = scene.spawn_node("Robot", None);
        scene.nodes[robot].physics = Some(PhysicsComponent::default());
        scene.nodes[robot].raycast_sensor = Some(RaycastSensorComponent {
            ray_count: 1,
            fov_degrees: 0.0,
            max_distance: 10.0,
            ..Default::default()
        });
        scene.rebuild_physics();

        let rays = scene.raycast_sensor(robot);
        assert_eq!(rays.len(), 1);
        assert!(rays[0].hit);
        assert!(
            (rays[0].distance - 3.5).abs() < 1e-4,
            "own collider must be excluded: {rays:?}"
        );
    }

    #[test]
    fn raycast_sensor_follows_node_rotation_and_offset() {
        let mut scene = SceneWorld::new();
        static_box(
            &mut scene,
            "Wall",
            Vec3::new(-4.0, 0.0, 0.0),
            Vec3::new(0.5, 2.0, 2.0),
        );
        let sensor = scene.spawn_node("Robot", None);
        // Yaw +90° turns local forward (-Z) into world -X.
        scene.nodes[sensor].transform.rotation = Quat::from_rotation_y(FRAC_PI_2);
        scene.nodes[sensor].raycast_sensor = Some(RaycastSensorComponent {
            ray_count: 1,
            fov_degrees: 0.0,
            max_distance: 10.0,
            origin_offset: Vec3::new(0.0, 0.0, -1.0),
            ..Default::default()
        });
        scene.rebuild_physics();

        let rays = scene.raycast_sensor(sensor);
        assert_eq!(rays.len(), 1);
        // Offset (0,0,-1) rotated by +90° around Y moves the origin to (-1, 0, 0).
        assert!((rays[0].origin - Vec3::new(-1.0, 0.0, 0.0)).length() < 1e-4);
        assert!((rays[0].direction - Vec3::NEG_X).length() < 1e-4);
        // Wall near face is at x = -3.5, origin at x = -1 -> 2.5.
        assert!((rays[0].distance - 2.5).abs() < 1e-4, "{rays:?}");
    }

    #[test]
    fn disabled_nodes_have_no_observation() {
        let mut scene = SceneWorld::new();
        let node = scene.spawn_node("Robot", None);
        scene.nodes[node].state_extractor = Some(StateExtractorComponent::default());
        scene.nodes[node].raycast_sensor = Some(RaycastSensorComponent::default());
        scene.nodes[node].enabled = false;
        scene.rebuild_physics();

        assert!(scene.observation(node).is_empty());
    }

    #[test]
    fn state_observation_layout_is_stable() {
        let mut scene = SceneWorld::new();
        let robot = scene.spawn_node("Robot", None);
        scene.nodes[robot].transform.translation = Vec3::new(1.0, 2.0, 3.0);
        scene.nodes[robot].state_extractor = Some(StateExtractorComponent {
            position: true,
            rotation: true,
            linear_velocity: true,
            angular_velocity: true,
            target: None,
        });
        let target = scene.spawn_node("Target", None);
        scene.nodes[target].transform.translation = Vec3::new(1.0, 2.0, 11.0);
        scene.nodes[robot].state_extractor.as_mut().unwrap().target = Some(target);
        scene.rebuild_physics();

        let obs = scene.state_observation(robot);
        assert_eq!(obs.len(), 3 + 4 + 3 + 3 + 4);
        assert_eq!(&obs[0..3], &[1.0, 2.0, 3.0]);
        assert_eq!(&obs[3..7], &[0.0, 0.0, 0.0, 1.0]);
        assert_eq!(&obs[7..13], &[0.0; 6]);
        assert_eq!(&obs[13..16], &[0.0, 0.0, 8.0]);
        assert!((obs[16] - 8.0).abs() < 1e-5);
    }

    #[test]
    fn missing_target_keeps_observation_size() {
        let mut scene = SceneWorld::new();
        let robot = scene.spawn_node("Robot", None);
        let target = scene.spawn_node("Target", None);
        let mut extractor = StateExtractorComponent {
            target: Some(target),
            ..Default::default()
        };
        scene.nodes[robot].state_extractor = Some(extractor.clone());
        scene.rebuild_physics();
        let with_target = scene.state_observation(robot).len();

        extractor.target = Some(slotmap::KeyData::from_ffi(u64::MAX).into());
        scene.nodes[robot].state_extractor = Some(extractor);
        let missing = scene.state_observation(robot);
        assert_eq!(missing.len(), with_target);
        assert_eq!(&missing[missing.len() - 4..], &[0.0; 4]);
    }

    #[test]
    fn invalid_raycast_sensor_is_rejected_by_snapshot_validation() {
        let mut scene = SceneWorld::new();
        let node = scene.spawn_node("Robot", None);
        scene.nodes[node].raycast_sensor = Some(RaycastSensorComponent {
            ray_count: 0,
            ..Default::default()
        });
        assert!(scene.try_restore(scene.snapshot()).is_err());

        scene.nodes[node].raycast_sensor = Some(RaycastSensorComponent {
            max_distance: f32::NAN,
            ..Default::default()
        });
        assert!(scene.try_restore(scene.snapshot()).is_err());
    }

    #[test]
    fn lidar_3d_grid_casts_every_ray_and_hits_wall() {
        let mut scene = SceneWorld::new();
        static_box(
            &mut scene,
            "Wall",
            Vec3::new(0.0, 0.0, -4.0),
            Vec3::new(2.0, 2.0, 0.5),
        );
        let sensor = scene.spawn_node("Lidar", None);
        scene.nodes[sensor].lidar_3d = Some(Lidar3dComponent {
            horizontal_rays: 8,
            vertical_rings: 2,
            horizontal_fov_degrees: 360.0,
            vertical_fov_degrees: 0.0,
            max_distance: 20.0,
            origin_offset: Vec3::ZERO,
        });
        scene.rebuild_physics();

        let ranges = scene.lidar_3d_distances(sensor);
        assert_eq!(ranges.len(), 8 * 2);
        let hits: Vec<f32> = ranges.iter().copied().filter(|&d| d < 20.0).collect();
        assert!(!hits.is_empty(), "{ranges:?}");
        // Wall near face sits at z = -3.5.
        assert!(hits.iter().all(|&d| (d - 3.5).abs() < 1e-3), "{ranges:?}");
    }

    #[test]
    fn depth_and_segmentation_cameras_hit_wall() {
        let mut scene = SceneWorld::new();
        static_box(
            &mut scene,
            "Wall",
            Vec3::new(0.0, 0.0, -4.0),
            Vec3::new(2.0, 2.0, 0.5),
        );
        let camera = scene.spawn_node("Camera", None);
        scene.nodes[camera].depth_camera = Some(DepthCameraComponent {
            width: 4,
            height: 4,
            fov_degrees: 60.0,
            max_distance: 10.0,
            origin_offset: Vec3::ZERO,
        });
        scene.rebuild_physics();

        let depth = scene.depth_camera(camera);
        assert_eq!(depth.len(), 16);
        assert!(depth.iter().all(|d| d.is_finite()));
        let center = depth[4 * 2 + 2];
        assert!(center > 3.0 && center < 4.5, "{depth:?}");

        let segmentation = scene.segmentation_camera(camera);
        assert_eq!(segmentation.len(), 16);
        assert!(segmentation.iter().all(|&id| id != 0), "{segmentation:?}");
        let wall_index = scene
            .nodes
            .iter()
            .position(|(_, node)| node.name == "Wall")
            .map(|index| index as u32 + 1)
            .unwrap();
        assert_eq!(segmentation[4 * 2 + 2], wall_index);

        // An empty scene reports misses as `max_distance` / `0`.
        let mut empty = SceneWorld::new();
        let lonely = empty.spawn_node("Camera", None);
        empty.nodes[lonely].depth_camera = Some(DepthCameraComponent {
            width: 2,
            height: 2,
            fov_degrees: 60.0,
            max_distance: 10.0,
            origin_offset: Vec3::ZERO,
        });
        empty.rebuild_physics();
        assert_eq!(empty.depth_camera(lonely), vec![10.0; 4]);
        assert_eq!(empty.segmentation_camera(lonely), vec![0; 4]);
    }

    #[test]
    fn imu_reading_reports_gravity_and_angular_velocity_in_local_frame() {
        let mut scene = SceneWorld::new();
        let node = scene.spawn_node("Imu", None);
        scene.nodes[node].physics = Some(PhysicsComponent::default());
        scene.nodes[node].imu = Some(ImuComponent {
            include_gravity: true,
        });
        scene.rebuild_physics();

        let reading = scene.imu_reading(node).unwrap();
        assert!(
            (reading.accel - Vec3::new(0.0, -9.81, 0.0)).length() < 1e-4,
            "{reading:?}"
        );
        assert!(reading.gyro.length() < 1e-6);

        let handle = scene.nodes[node].rigid_body.unwrap();
        scene.rigid_body_set[handle].set_angvel(vector![0.0, 2.0, 0.0], true);
        let reading = scene.imu_reading(node).unwrap();
        assert!(
            (reading.gyro - Vec3::new(0.0, 2.0, 0.0)).length() < 1e-4,
            "{reading:?}"
        );

        // Yawing the body does not change a vertical gravity vector, but disabling
        // gravity zeroes the accelerometer.
        scene.nodes[node].imu = Some(ImuComponent {
            include_gravity: false,
        });
        let reading = scene.imu_reading(node).unwrap();
        assert!(reading.accel.length() < 1e-6);

        scene.nodes[node].imu = None;
        assert!(scene.imu_reading(node).is_none());
    }

    #[test]
    fn joint_state_reports_prismatic_motion() {
        let mut scene = SceneWorld::new();
        scene.gravity = vector![0.0, 0.0, 0.0];
        let base = scene.spawn_node("Base", None);
        scene.nodes[base].physics = Some(PhysicsComponent {
            body_type: PhysicsBodyType::Static,
            half_extents: Vec3::splat(0.25),
            ..Default::default()
        });
        let slider = scene.spawn_node("Slider", None);
        scene.nodes[slider].transform.translation = Vec3::new(1.0, 0.0, 0.0);
        scene.nodes[slider].physics = Some(PhysicsComponent {
            body_type: PhysicsBodyType::Dynamic,
            half_extents: Vec3::splat(0.25),
            ..Default::default()
        });
        scene.nodes[slider].joint = Some(JointComponent {
            parent: base,
            kind: JointKind::Prismatic { axis: Vec3::X },
            local_anchor_parent: Vec3::new(1.0, 0.0, 0.0),
            local_anchor_child: Vec3::ZERO,
            limits: None,
            motor: Some(JointMotor {
                target_pos: 0.5,
                target_vel: 0.0,
                stiffness: 100.0,
                damping: 10.0,
                max_force: 100.0,
            }),
        });
        scene.rebuild_physics();

        let (position, velocity) = scene.joint_state(slider).unwrap();
        assert!(position.abs() < 1e-4, "{position}");
        assert!(velocity.abs() < 1e-4, "{velocity}");

        for _ in 0..120 {
            scene.step_physics(1.0 / 60.0);
        }
        let (position, velocity) = scene.joint_state(slider).unwrap();
        assert!((position - 0.5).abs() < 0.05, "{position}");
        assert!(velocity.abs() < 0.5, "{velocity}");
    }

    #[test]
    fn joint_state_reports_revolute_angle() {
        let mut scene = SceneWorld::new();
        let base = scene.spawn_node("Base", None);
        scene.nodes[base].physics = Some(PhysicsComponent {
            body_type: PhysicsBodyType::Static,
            half_extents: Vec3::splat(0.25),
            ..Default::default()
        });
        let link = scene.spawn_node("Link", None);
        scene.nodes[link].transform.translation = Vec3::new(1.0, 0.0, 0.0);
        scene.nodes[link].transform.rotation = Quat::from_rotation_y(0.5);
        scene.nodes[link].physics = Some(PhysicsComponent::default());
        scene.nodes[link].joint = Some(JointComponent {
            parent: base,
            kind: JointKind::Revolute { axis: Vec3::Y },
            local_anchor_parent: Vec3::new(1.0, 0.0, 0.0),
            local_anchor_child: Vec3::ZERO,
            limits: None,
            motor: None,
        });
        scene.rebuild_physics();

        let (angle, velocity) = scene.joint_state(link).unwrap();
        assert!((angle - 0.5).abs() < 1e-4, "{angle}");
        assert!(velocity.abs() < 1e-6, "{velocity}");

        let plain = scene.spawn_node("NoJoint", None);
        assert!(scene.joint_state(plain).is_none());
    }

    #[test]
    fn sensor_noise_model_is_deterministic_and_delays_by_latency() {
        let config = SensorNoiseConfig {
            gaussian_std: 0.5,
            bias_drift_rate: 0.1,
            dropout_prob: 0.0,
            latency_steps: 0,
        };
        let raw = [1.0f32, 2.0, 3.0];
        let mut a = SensorNoiseModel::new(config, 7);
        let mut b = SensorNoiseModel::new(config, 7);
        let mut out_a = Vec::new();
        let mut out_b = Vec::new();
        for _ in 0..5 {
            out_a = a.apply(&raw, 0.01);
            out_b = b.apply(&raw, 0.01);
            assert_eq!(out_a, out_b);
        }
        assert_eq!(out_a.len(), raw.len());
        assert_ne!(out_a, raw.to_vec());

        // Latency delays the noisy stream by exactly N steps.
        let delayed_config = SensorNoiseConfig {
            latency_steps: 2,
            ..config
        };
        let mut model = SensorNoiseModel::new(delayed_config, 7);
        let mut reference = SensorNoiseModel::new(config, 7);
        let mut produced = Vec::new();
        let mut expected = Vec::new();
        for _ in 0..4 {
            produced.push(model.apply(&raw, 0.01));
            expected.push(reference.apply(&raw, 0.01));
        }
        assert_eq!(produced[0], vec![0.0; raw.len()]);
        assert_eq!(produced[1], vec![0.0; raw.len()]);
        assert_eq!(produced[2], expected[0]);
        assert_eq!(produced[3], expected[1]);
    }

    #[test]
    fn sensor_noise_model_drops_out_values_to_zero() {
        let config = SensorNoiseConfig {
            dropout_prob: 1.0,
            ..Default::default()
        };
        let mut model = SensorNoiseModel::new(config, 1);
        assert_eq!(model.apply(&[5.0, 6.0], 1.0 / 60.0), vec![0.0, 0.0]);
    }

    #[test]
    fn invalid_lidar_3d_and_depth_camera_are_rejected_by_snapshot_validation() {
        let mut scene = SceneWorld::new();
        let node = scene.spawn_node("Robot", None);
        scene.nodes[node].lidar_3d = Some(Lidar3dComponent {
            horizontal_rays: 0,
            ..Default::default()
        });
        assert!(scene.try_restore(scene.snapshot()).is_err());

        scene.nodes[node].lidar_3d = None;
        scene.nodes[node].depth_camera = Some(DepthCameraComponent {
            width: 0,
            ..Default::default()
        });
        assert!(scene.try_restore(scene.snapshot()).is_err());

        scene.nodes[node].depth_camera = Some(DepthCameraComponent {
            fov_degrees: f32::NAN,
            ..Default::default()
        });
        assert!(scene.try_restore(scene.snapshot()).is_err());
    }
}
