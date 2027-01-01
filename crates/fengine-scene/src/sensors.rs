//! Raycast and state-extractor sensor components (local forward is `-Z`).

use fengine_math::{Quat, Vec3};
use rapier3d::prelude::*;
use serde::{Deserialize, Serialize};

use crate::{NodeId, SceneWorld};

pub const MAX_RAYCAST_SENSOR_RAYS: u32 = 256;
pub const MAX_RAYCAST_SENSOR_DISTANCE: f32 = 10_000.0;
pub const MAX_RAYCAST_SENSOR_ANGLE_DEGREES: f32 = 3600.0;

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

fn normalized_rotation(rotation: Quat) -> Quat {
    if rotation.is_finite() && rotation.length_squared() > 1e-12 {
        rotation.normalize()
    } else {
        Quat::IDENTITY
    }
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
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{PhysicsBodyType, PhysicsComponent};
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
}
