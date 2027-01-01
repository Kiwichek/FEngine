pub mod mesh;
pub mod morph;
pub mod ozz_bake;
pub mod sensors;
pub mod skeleton;
pub mod urdf;

use std::collections::HashMap;
use std::io::{Read, Write};
use std::path::Path;

use fengine_math::{Mat4, Quat, Transform, Vec3};
use rapier3d::prelude::*;
use serde::{Deserialize, Serialize};
use slotmap::{new_key_type, SlotMap};
use thiserror::Error;

pub use sensors::{
    validate_depth_camera, validate_lidar_3d, validate_raycast_sensor, ContactInfo,
    DepthCameraComponent, ImuComponent, ImuReading, Lidar3dComponent, RaycastSensorComponent,
    RaycastSensorRay, SensorNoiseConfig, SensorNoiseModel, StateExtractorComponent,
};
pub use skeleton::{OzzAnimationPlayer, OzzJoint, SkeletonComponent};
pub use urdf::load_urdf_str;

new_key_type! {
    pub struct NodeId;
}

#[derive(Debug, Error)]
pub enum SceneError {
    #[error("failed to load glTF from {0}: {1}")]
    GltfLoad(String, String),
    #[error("failed to serialize/deserialize scene: {0}")]
    Serde(String),
    #[error("invalid scene data: {0}")]
    InvalidScene(String),
    #[error("IO error: {0}")]
    Io(#[from] std::io::Error),
    #[error("failed to load ozz animation resource {0}: {1}")]
    OzzLoad(String, String),
    #[error("invalid URDF: {0}")]
    Urdf(String),
}

#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum MeshKind {
    Cube,
    Sphere,
    Plane,
    Gltf { path: String, mesh_index: usize },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MaterialData {
    pub base_color: [f32; 4],
    pub metallic: f32,
    pub roughness: f32,
}

impl Default for MaterialData {
    fn default() -> Self {
        Self {
            base_color: [0.82, 0.84, 0.88, 1.0],
            metallic: 0.1,
            roughness: 0.5,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MeshRendererComponent {
    pub mesh: MeshKind,
    pub material: MaterialData,
    /// Morph target weights (up to four targets). Empty uses the glTF mesh
    /// default weights stored in `MeshData::default_morph_weights`.
    #[serde(default)]
    pub morph_weights: Vec<f32>,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum LightKind {
    Directional,
    Point { range: f32 },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LightComponent {
    pub kind: LightKind,
    pub color: [f32; 3],
    pub intensity: f32,
}

impl Default for LightComponent {
    fn default() -> Self {
        Self {
            kind: LightKind::Point { range: 12.0 },
            color: [1.0, 0.96, 0.9],
            intensity: 2.0,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum PhysicsBodyType {
    Dynamic,
    Static,
    Kinematic,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PhysicsComponent {
    pub body_type: PhysicsBodyType,
    pub half_extents: Vec3,
    pub restitution: f32,
    pub friction: f32,
    #[serde(default)]
    pub initial_velocity: Vec3,
}

impl Default for PhysicsComponent {
    fn default() -> Self {
        Self {
            body_type: PhysicsBodyType::Dynamic,
            half_extents: Vec3::splat(0.5),
            restitution: 0.35,
            friction: 0.6,
            initial_velocity: Vec3::ZERO,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ScriptComponent {
    pub path: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum JointKind {
    Revolute { axis: Vec3 },
    Prismatic { axis: Vec3 },
    Spherical,
    Fixed,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct JointMotor {
    pub target_pos: f32,
    pub target_vel: f32,
    pub stiffness: f32,
    pub damping: f32,
    pub max_force: f32,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct JointComponent {
    pub parent: NodeId,
    pub kind: JointKind,
    pub local_anchor_parent: Vec3,
    pub local_anchor_child: Vec3,
    pub limits: Option<[f32; 2]>,
    #[serde(default)]
    pub motor: Option<JointMotor>,
}

const MAX_JOINT_TARGET: f32 = 1.0e4;
const MAX_MOTOR_GAIN: f32 = 1.0e6;

pub fn validate_joint(joint: &JointComponent) -> Result<(), String> {
    if !joint.local_anchor_parent.is_finite()
        || joint.local_anchor_parent.abs().max_element() > 1.0e6
        || !joint.local_anchor_child.is_finite()
        || joint.local_anchor_child.abs().max_element() > 1.0e6
    {
        return Err("joint anchors must be finite and within ±1e6".into());
    }
    match &joint.kind {
        JointKind::Revolute { axis } | JointKind::Prismatic { axis } => {
            if !axis.is_finite()
                || axis.abs().max_element() > 1.0e6
                || axis.length_squared() < 1e-8
            {
                return Err("joint axis must be finite and non-zero".into());
            }
        }
        JointKind::Spherical | JointKind::Fixed => {}
    }
    if let Some([min, max]) = joint.limits {
        if !min.is_finite()
            || !max.is_finite()
            || min > max
            || min.abs() > MAX_JOINT_TARGET
            || max.abs() > MAX_JOINT_TARGET
        {
            return Err("joint limits must be finite, ordered and within ±1e4".into());
        }
    }
    if let Some(motor) = &joint.motor {
        if !motor.target_pos.is_finite()
            || motor.target_pos.abs() > MAX_JOINT_TARGET
            || !motor.target_vel.is_finite()
            || motor.target_vel.abs() > MAX_JOINT_TARGET
            || !motor.stiffness.is_finite()
            || !(0.0..=MAX_MOTOR_GAIN).contains(&motor.stiffness)
            || !motor.damping.is_finite()
            || !(0.0..=MAX_MOTOR_GAIN).contains(&motor.damping)
            || !motor.max_force.is_finite()
            || !(0.0..=MAX_MOTOR_GAIN).contains(&motor.max_force)
        {
            return Err("joint motor parameters are invalid or out of bounds".into());
        }
    }
    Ok(())
}

/// A single node in the scene hierarchy (Godot/Unity style).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Node {
    pub name: String,
    pub enabled: bool,
    pub transform: Transform,
    pub parent: Option<NodeId>,
    pub children: Vec<NodeId>,
    pub mesh_renderer: Option<MeshRendererComponent>,
    pub light: Option<LightComponent>,
    pub physics: Option<PhysicsComponent>,
    pub script: Option<ScriptComponent>,
    #[serde(default)]
    pub skeleton: Option<SkeletonComponent>,
    /// AI sensor: a fan of Rapier3D rays ("whiskers" / 2D lidar).
    #[serde(default)]
    pub raycast_sensor: Option<RaycastSensorComponent>,
    /// AI sensor: selects state values packed into the observation vector.
    #[serde(default)]
    pub state_extractor: Option<StateExtractorComponent>,
    /// Robotics sensor: 3D lidar ray grid.
    #[serde(default)]
    pub lidar_3d: Option<Lidar3dComponent>,
    /// Robotics sensor: headless depth/segmentation camera.
    #[serde(default)]
    pub depth_camera: Option<DepthCameraComponent>,
    /// Robotics sensor: inertial measurement unit.
    #[serde(default)]
    pub imu: Option<ImuComponent>,
    #[serde(default)]
    pub joint: Option<JointComponent>,
    #[serde(skip)]
    pub rigid_body: Option<RigidBodyHandle>,
    #[serde(skip)]
    pub joint_handle: Option<ImpulseJointHandle>,
}

impl Node {
    pub fn empty(name: impl Into<String>, parent: Option<NodeId>) -> Self {
        Self {
            name: name.into(),
            enabled: true,
            transform: Transform::default(),
            parent,
            children: Vec::new(),
            mesh_renderer: None,
            light: None,
            physics: None,
            script: None,
            skeleton: None,
            raycast_sensor: None,
            state_extractor: None,
            lidar_3d: None,
            depth_camera: None,
            imu: None,
            joint: None,
            rigid_body: None,
            joint_handle: None,
        }
    }
}

/// Serializable snapshot of the scene graph (used for file save/load and Play-mode restore).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SceneSnapshot {
    pub nodes: SlotMap<NodeId, Node>,
    pub root: NodeId,
}

/// Scene graph + Rapier3D physics world.
pub struct SceneWorld {
    pub nodes: SlotMap<NodeId, Node>,
    pub root: NodeId,
    // Rapier3D physics state
    pub gravity: Vector<Real>,
    pub integration_parameters: IntegrationParameters,
    pub physics_pipeline: PhysicsPipeline,
    pub island_manager: IslandManager,
    pub broad_phase: DefaultBroadPhase,
    pub narrow_phase: NarrowPhase,
    pub rigid_body_set: RigidBodySet,
    pub collider_set: ColliderSet,
    pub impulse_joint_set: ImpulseJointSet,
    pub multibody_joint_set: MultibodyJointSet,
    pub ccd_solver: CCDSolver,
    pub query_pipeline: QueryPipeline,
    pub animation_runtimes: HashMap<NodeId, OzzAnimationPlayer>,
}

const MAX_SCENE_FILE_BYTES: u64 = 64 * 1024 * 1024;
const MAX_SCENE_NODES: usize = 100_000;

impl SceneWorld {
    pub fn new() -> Self {
        let mut nodes = SlotMap::with_key();
        let root = nodes.insert(Node::empty("Root", None));

        Self {
            nodes,
            root,
            gravity: vector![0.0, -9.81, 0.0],
            integration_parameters: IntegrationParameters::default(),
            physics_pipeline: PhysicsPipeline::new(),
            island_manager: IslandManager::new(),
            broad_phase: DefaultBroadPhase::new(),
            narrow_phase: NarrowPhase::new(),
            rigid_body_set: RigidBodySet::new(),
            collider_set: ColliderSet::new(),
            impulse_joint_set: ImpulseJointSet::new(),
            multibody_joint_set: MultibodyJointSet::new(),
            ccd_solver: CCDSolver::new(),
            query_pipeline: QueryPipeline::new(),
            animation_runtimes: HashMap::new(),
        }
    }

    pub fn snapshot(&self) -> SceneSnapshot {
        SceneSnapshot {
            nodes: self.nodes.clone(),
            root: self.root,
        }
    }

    pub fn restore(&mut self, snap: SceneSnapshot) {
        if let Err(err) = self.try_restore(snap) {
            log::error!("Refusing to restore invalid scene snapshot: {err}");
        }
    }

    /// Validates and restores a serialized scene snapshot.
    pub fn try_restore(&mut self, mut snap: SceneSnapshot) -> Result<(), SceneError> {
        validate_snapshot(&snap)?;
        for (_, node) in snap.nodes.iter_mut() {
            node.transform.rotation = normalize_quaternion(node.transform.rotation)
                .expect("snapshot validation checked quaternion magnitude");
        }
        self.nodes = snap.nodes;
        self.root = snap.root;
        self.rebuild_physics();
        self.load_skeletons();
        Ok(())
    }

    pub fn save_json(&self, path: impl AsRef<Path>) -> Result<(), SceneError> {
        let snap = self.snapshot();
        let json =
            serde_json::to_string_pretty(&snap).map_err(|e| SceneError::Serde(e.to_string()))?;
        let mut options = std::fs::OpenOptions::new();
        options.write(true).create(true).truncate(true);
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
        let mut file = options.open(path)?;
        let metadata = file.metadata()?;
        if !metadata.is_file() || metadata.file_type().is_symlink() {
            return Err(SceneError::InvalidScene(
                "scene output must be a regular, non-symlink file".into(),
            ));
        }
        file.write_all(json.as_bytes())?;
        Ok(())
    }

    pub fn load_json(&mut self, path: impl AsRef<Path>) -> Result<(), SceneError> {
        let path = path.as_ref();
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
        let mut file = options.open(path)?;
        let metadata = file.metadata()?;
        if !metadata.is_file() || metadata.file_type().is_symlink() {
            return Err(SceneError::InvalidScene(
                "scene must be loaded from a regular, non-symlink file".into(),
            ));
        }
        if metadata.len() > MAX_SCENE_FILE_BYTES {
            return Err(SceneError::InvalidScene(format!(
                "scene file exceeds the {} MiB size limit",
                MAX_SCENE_FILE_BYTES / (1024 * 1024)
            )));
        }
        let mut json = String::with_capacity(metadata.len() as usize);
        file.take(MAX_SCENE_FILE_BYTES + 1)
            .read_to_string(&mut json)?;
        if json.len() as u64 > MAX_SCENE_FILE_BYTES {
            return Err(SceneError::InvalidScene(format!(
                "scene file exceeds the {} MiB size limit",
                MAX_SCENE_FILE_BYTES / (1024 * 1024)
            )));
        }
        let snap: SceneSnapshot =
            serde_json::from_str(&json).map_err(|e| SceneError::Serde(e.to_string()))?;
        self.try_restore(snap)?;
        Ok(())
    }

    pub fn spawn_node(&mut self, name: impl Into<String>, parent: Option<NodeId>) -> NodeId {
        let parent_id = parent
            .filter(|id| self.nodes.contains_key(*id))
            .unwrap_or(self.root);
        let id = self.nodes.insert(Node::empty(name, Some(parent_id)));
        if let Some(p) = self.nodes.get_mut(parent_id) {
            p.children.push(id);
        }
        id
    }

    pub fn delete_node(&mut self, node_id: NodeId) {
        if node_id == self.root {
            return;
        }
        let children = self
            .nodes
            .get(node_id)
            .map(|n| n.children.clone())
            .unwrap_or_default();
        for child in children {
            self.delete_node(child);
        }
        if let Some(node) = self.nodes.remove(node_id) {
            if let Some(parent_id) = node.parent {
                if let Some(parent) = self.nodes.get_mut(parent_id) {
                    parent.children.retain(|&c| c != node_id);
                }
            }
            if let Some(rb) = node.rigid_body {
                self.rigid_body_set.remove(
                    rb,
                    &mut self.island_manager,
                    &mut self.collider_set,
                    &mut self.impulse_joint_set,
                    &mut self.multibody_joint_set,
                    true,
                );
            }
            self.animation_runtimes.remove(&node_id);
        }
    }

    /// Computes global model matrix by walking up parent transforms.
    pub fn world_matrix(&self, node_id: NodeId) -> Mat4 {
        let mut mat = Mat4::IDENTITY;
        let mut cur = Some(node_id);
        let mut depth = 0;
        while let Some(id) = cur {
            if depth > 64 {
                break;
            }
            if let Some(n) = self.nodes.get(id) {
                mat = n.transform.matrix() * mat;
                cur = n.parent;
            } else {
                break;
            }
            depth += 1;
        }
        mat
    }

    /// Attaches a dynamic box rigid body in Rapier3D to a scene node.
    pub fn add_dynamic_box(&mut self, node_id: NodeId, half_extents: Vec3) {
        if let Some(node) = self.nodes.get_mut(node_id) {
            node.physics = Some(PhysicsComponent {
                body_type: PhysicsBodyType::Dynamic,
                half_extents,
                ..Default::default()
            });
        }
        self.rebuild_physics();
    }

    /// Rebuilds Rapier3D bodies & colliders from all nodes that have a `PhysicsComponent`.
    pub fn rebuild_physics(&mut self) {
        self.rigid_body_set = RigidBodySet::new();
        self.collider_set = ColliderSet::new();
        self.island_manager = IslandManager::new();
        self.broad_phase = DefaultBroadPhase::new();
        self.narrow_phase = NarrowPhase::new();
        self.impulse_joint_set = ImpulseJointSet::new();
        self.multibody_joint_set = MultibodyJointSet::new();
        self.ccd_solver = CCDSolver::new();
        self.query_pipeline = QueryPipeline::new();
        for (_, node) in self.nodes.iter_mut() {
            node.joint_handle = None;
        }
        let ids: Vec<NodeId> = self.nodes.keys().collect();
        for id in ids {
            let Some(node) = self.nodes.get(id).cloned() else {
                continue;
            };
            if !node.enabled {
                continue;
            }
            if !node.transform.translation.is_finite()
                || node.transform.translation.abs().max_element() > 1.0e6
                || !node.transform.scale.is_finite()
            {
                log::warn!(
                    "Skipping scene node {} with a non-finite transform",
                    node.name
                );
                if let Some(n) = self.nodes.get_mut(id) {
                    n.rigid_body = None;
                }
                continue;
            }
            let rotation = normalize_quaternion(node.transform.rotation).unwrap_or_else(|| {
                log::warn!(
                    "Using identity rotation for scene node {} with an invalid quaternion",
                    node.name
                );
                Quat::IDENTITY
            });
            let Some(phys) = node.physics else {
                if let Some(n) = self.nodes.get_mut(id) {
                    n.rigid_body = None;
                }
                continue;
            };

            if !node.transform.translation.is_finite()
                || node.transform.translation.abs().max_element() > 1.0e6
                || !node.transform.scale.is_finite()
                || !phys.half_extents.is_finite()
                || !phys.initial_velocity.is_finite()
                || phys.initial_velocity.abs().max_element() > 1.0e4
                || !phys.restitution.is_finite()
                || !phys.friction.is_finite()
                || phys.half_extents.x < 0.0
                || phys.half_extents.y < 0.0
                || phys.half_extents.z < 0.0
                || !(0.0..=1.0).contains(&phys.restitution)
                || !(0.0..=1.0).contains(&phys.friction)
            {
                if let Some(n) = self.nodes.get_mut(id) {
                    n.rigid_body = None;
                }
                log::warn!(
                    "Skipping invalid physics component on scene node {}",
                    node.name
                );
                continue;
            }

            let he = phys.half_extents * node.transform.scale.abs().max(Vec3::splat(0.01));
            if !he.is_finite() || he.min_element() <= 0.0 || he.max_element() > 1.0e6 {
                if let Some(n) = self.nodes.get_mut(id) {
                    n.rigid_body = None;
                }
                log::warn!(
                    "Skipping physics component with unsafe collider dimensions on scene node {}",
                    node.name
                );
                continue;
            }

            let pos = node.transform.translation;
            let rot = quaternion_to_scaled_axis(rotation);
            let builder = match phys.body_type {
                PhysicsBodyType::Dynamic => RigidBodyBuilder::dynamic(),
                PhysicsBodyType::Static => RigidBodyBuilder::fixed(),
                PhysicsBodyType::Kinematic => RigidBodyBuilder::kinematic_position_based(),
            };
            let rb = builder
                .translation(vector![pos.x, pos.y, pos.z])
                .rotation(rot)
                .linvel(vector![
                    phys.initial_velocity.x,
                    phys.initial_velocity.y,
                    phys.initial_velocity.z
                ])
                .build();
            let collider = ColliderBuilder::cuboid(he.x, he.y, he.z)
                .restitution(phys.restitution)
                .friction(phys.friction)
                .build();

            let handle = self.rigid_body_set.insert(rb);
            self.collider_set
                .insert_with_parent(collider, handle, &mut self.rigid_body_set);
            if let Some(n) = self.nodes.get_mut(id) {
                n.rigid_body = Some(handle);
            }
        }
        self.query_pipeline.update(&self.collider_set);
        self.rebuild_joints();
    }

    /// Creates Rapier joints for every node with a `JointComponent` whose
    /// parent and child both have rigid bodies.
    fn rebuild_joints(&mut self) {
        let joint_nodes: Vec<(NodeId, JointComponent)> = self
            .nodes
            .iter()
            .filter_map(|(id, node)| node.joint.as_ref().map(|joint| (id, joint.clone())))
            .collect();
        for (child_id, joint) in joint_nodes {
            if let Some(handle) = self.nodes.get(child_id).and_then(|n| n.joint_handle) {
                if self.impulse_joint_set.get(handle).is_some() {
                    continue;
                }
            }
            let parent_body = self
                .nodes
                .get(joint.parent)
                .and_then(|node| node.rigid_body);
            let child_body = self
                .nodes
                .get(child_id)
                .and_then(|node| node.rigid_body);
            let (Some(parent_body), Some(child_body)) = (parent_body, child_body) else {
                if let Some(node) = self.nodes.get_mut(child_id) {
                    node.joint_handle = None;
                }
                continue;
            };
            if parent_body == child_body {
                log::warn!("Skipping joint with identical parent and child bodies");
                continue;
            }
            let Some(data) = build_generic_joint(&joint) else {
                continue;
            };
            let handle = self
                .impulse_joint_set
                .insert(parent_body, child_body, data, true);
            if let Some(node) = self.nodes.get_mut(child_id) {
                node.joint_handle = Some(handle);
            }
        }
    }

    /// Steps Rapier3D physics and syncs transforms back to scene nodes.
    pub fn step_physics(&mut self, dt: f32) {
        if !dt.is_finite() || dt <= 0.0 {
            return;
        }
        let clamped_dt = dt.clamp(1.0 / 240.0, 1.0 / 15.0);
        let needs_joint_rebuild = self.nodes.iter().any(|(_, node)| {
            node.joint.is_some()
                && node
                    .joint_handle
                    .map_or(true, |handle| !self.impulse_joint_set.contains(handle))
        });
        if needs_joint_rebuild {
            self.rebuild_joints();
        }
        self.query_pipeline.update(&self.collider_set);
        let substeps = (clamped_dt * 60.0).ceil() as u32;
        if substeps == 1 {
            self.advance_physics(clamped_dt);
        } else {
            // A position-driven platform's requested pose is its end-of-frame pose.
            let moving_platforms: Vec<_> = self
                .rigid_body_set
                .iter()
                .filter(|(_, rb)| {
                    rb.body_type() == RigidBodyType::KinematicPositionBased
                        && rb.position() != rb.next_position()
                })
                .map(|(handle, rb)| (handle, *rb.position(), *rb.next_position()))
                .collect();
            for i in 1..=substeps {
                for (handle, start, target) in &moving_platforms {
                    let pose = start.lerp_slerp(target, i as f32 / substeps as f32);
                    self.rigid_body_set[*handle].set_next_kinematic_position(pose);
                }
                self.advance_physics(clamped_dt / substeps as f32);
            }
        }

        for (_, node) in self.nodes.iter_mut() {
            if let Some(handle) = node.rigid_body {
                if let Some(rb) = self.rigid_body_set.get(handle) {
                    if rb.is_dynamic() {
                        let t = rb.translation();
                        let r = rb.rotation();
                        node.transform.translation = Vec3::new(t.x, t.y, t.z);
                        node.transform.rotation = Quat::from_xyzw(r.i, r.j, r.k, r.w);
                    }
                }
            }
        }
    }

    /// Advances loaded ozz clips independently from Rapier physics.
    pub fn update_animations(&mut self, dt: f32) {
        if !dt.is_finite() || dt <= 0.0 {
            return;
        }
        let node_ids: Vec<NodeId> = self.animation_runtimes.keys().copied().collect();
        let mut morph_updates: Vec<(String, Vec<f32>)> = Vec::new();
        for node_id in node_ids {
            let Some(node) = self.nodes.get(node_id) else {
                self.animation_runtimes.remove(&node_id);
                continue;
            };
            if !node.enabled {
                continue;
            }
            let Some(component) = node.skeleton.as_ref() else {
                self.animation_runtimes.remove(&node_id);
                continue;
            };
            if let Some(player) = self.animation_runtimes.get_mut(&node_id) {
                if !player.matches(component) {
                    match OzzAnimationPlayer::load(component) {
                        Ok(new_player) => *player = new_player,
                        Err(error) => {
                            log::error!(
                                "Failed to reload ozz resources for node {}: {error}",
                                node.name
                            );
                            self.animation_runtimes.remove(&node_id);
                            continue;
                        }
                    }
                }
                if let Err(error) = player.update(dt) {
                    log::error!(
                        "Failed to sample ozz animation for node {}: {error}",
                        node.name
                    );
                }
                morph_updates.extend(player.sample_morph_channels());
            }
        }
        // Morph weight clips target mesh nodes by name, so apply them after
        // all skeleton runtimes have been sampled.
        for (node_name, weights) in morph_updates {
            let targets: Vec<NodeId> = self
                .nodes
                .iter()
                .filter(|(_, node)| node.name == node_name && node.mesh_renderer.is_some())
                .map(|(id, _)| id)
                .collect();
            for target in targets {
                if let Some(renderer) = self
                    .nodes
                    .get_mut(target)
                    .and_then(|node| node.mesh_renderer.as_mut())
                {
                    renderer.morph_weights = weights.clone();
                }
            }
        }
    }

    /// Loads every serialized skeleton component into its runtime player.
    pub fn load_skeletons(&mut self) {
        self.animation_runtimes.clear();
        let nodes: Vec<(NodeId, SkeletonComponent)> = self
            .nodes
            .iter()
            .filter_map(|(id, node)| node.skeleton.clone().map(|component| (id, component)))
            .collect();
        for (node_id, component) in nodes {
            match OzzAnimationPlayer::load(&component) {
                Ok(player) => {
                    self.animation_runtimes.insert(node_id, player);
                }
                Err(error) => log::error!(
                    "Failed to load ozz resources for node {:?}: {error}",
                    node_id
                ),
            }
        }
    }

    pub fn skeleton_pose(&self, node_id: NodeId) -> Option<&[Mat4]> {
        self.animation_runtimes
            .get(&node_id)
            .map(OzzAnimationPlayer::model_matrices)
    }

    /// Returns the nearest skeleton node at or above `node_id` (self first,
    /// then parents up to the hierarchy depth limit).
    pub fn find_skeleton_ancestor(&self, node_id: NodeId) -> Option<NodeId> {
        let mut current = Some(node_id);
        let mut depth = 0;
        while let Some(id) = current {
            if depth > 64 {
                break;
            }
            let node = self.nodes.get(id)?;
            if node.skeleton.is_some() {
                return Some(id);
            }
            current = node.parent;
            depth += 1;
        }
        None
    }

    /// Builds the GPU skinning palette for `skin` using the live ozz pose of
    /// the skeleton affecting `node_id`.
    ///
    /// The palette is returned in glTF skin-joint order so a vertex's
    /// `JOINTS_0` index addresses it directly. Each entry is
    /// `mesh_from_skeleton * ozz_model_matrix * inverse_bind_matrix`, where
    /// `mesh_from_skeleton` maps skeleton-node space into the (possibly
    /// different) mesh node's local space. Joints whose name is missing from
    /// the ozz skeleton fall back to identity (no deformation).
    pub fn skin_palette(&self, node_id: NodeId, skin: &mesh::MeshSkin) -> Option<Vec<Mat4>> {
        let skeleton_node = self.find_skeleton_ancestor(node_id)?;
        let player = self.animation_runtimes.get(&skeleton_node)?;
        let pose = player.model_matrices();
        if pose.is_empty() || skin.joint_names.is_empty() {
            return None;
        }
        let mesh_world = self.world_matrix(node_id);
        let skeleton_world = self.world_matrix(skeleton_node);
        let mesh_from_skeleton = match mesh_world.determinant() {
            det if det.is_finite() && det.abs() > 1e-12 => {
                let inverse = mesh_world.inverse();
                if inverse.is_finite() {
                    inverse * skeleton_world
                } else {
                    skeleton_world
                }
            }
            _ => skeleton_world,
        };
        let ozz_joint_by_name: HashMap<&str, usize> = player
            .joints()
            .iter()
            .map(|joint| (joint.name.as_str(), joint.index))
            .collect();
        let mut palette = Vec::with_capacity(skin.joint_names.len());
        for (slot, name) in skin.joint_names.iter().enumerate() {
            let inverse_bind = skin
                .inverse_bind_matrices
                .get(slot)
                .map(|matrix| Mat4::from_cols_array_2d(matrix))
                .unwrap_or(Mat4::IDENTITY);
            let matrix = ozz_joint_by_name
                .get(name.as_str())
                .and_then(|&index| pose.get(index))
                .map(|model| mesh_from_skeleton * *model * inverse_bind)
                .filter(|matrix| matrix.is_finite())
                .unwrap_or(Mat4::IDENTITY);
            palette.push(matrix);
        }
        Some(palette)
    }

    pub fn skeleton_debug_lines(&self, node_id: NodeId) -> Vec<([f32; 3], [f32; 3])> {
        let Some(player) = self.animation_runtimes.get(&node_id) else {
            return Vec::new();
        };
        let root = self.world_matrix(node_id);
        player
            .debug_lines()
            .into_iter()
            .map(|(a, b)| {
                (
                    root.transform_point3(a).to_array(),
                    root.transform_point3(b).to_array(),
                )
            })
            .collect()
    }

    fn advance_physics(&mut self, dt: f32) {
        self.integration_parameters.dt = dt;

        self.physics_pipeline.step(
            &self.gravity,
            &self.integration_parameters,
            &mut self.island_manager,
            &mut self.broad_phase,
            &mut self.narrow_phase,
            &mut self.rigid_body_set,
            &mut self.collider_set,
            &mut self.impulse_joint_set,
            &mut self.multibody_joint_set,
            &mut self.ccd_solver,
            Some(&mut self.query_pipeline),
            &(),
            &(),
        );
    }

    /// Returns the first node with the given name (in scene iteration order).
    pub fn find_node_by_name(&self, name: &str) -> Option<NodeId> {
        self.nodes
            .iter()
            .find(|(_, node)| node.name == name)
            .map(|(id, _)| id)
    }

    /// Teleports the first node named `name` to `translation` and stops its
    /// rigid body (dynamic bodies get zero linear and angular velocity).
    /// Returns `false` when no such node exists or the value is unsafe.
    ///
    /// Used by the Luau `engine.set_translation(name, x, y, z)` command and
    /// handy for scripted episode resets / obstacle randomization.
    pub fn set_node_translation_by_name(&mut self, name: &str, translation: Vec3) -> bool {
        if !translation.is_finite() || translation.abs().max_element() > 1.0e6 {
            return false;
        }
        let Some(id) = self.find_node_by_name(name) else {
            return false;
        };
        self.nodes[id].transform.translation = translation;
        if let Some(handle) = self.nodes[id].rigid_body {
            if let Some(body) = self.rigid_body_set.get_mut(handle) {
                body.set_translation(vector![translation.x, translation.y, translation.z], true);
                if body.is_dynamic() {
                    body.set_linvel(vector![0.0, 0.0, 0.0], true);
                    body.set_angvel(vector![0.0, 0.0, 0.0], true);
                }
            }
        }
        true
    }

    /// Sets the linear velocity of the first node named `name` when it has a
    /// dynamic rigid body. Returns `false` when the node is missing, has no
    /// dynamic body, or the value is unsafe.
    ///
    /// Used by the Luau `engine.set_velocity(name, vx, vy, vz)` command.
    pub fn set_node_linear_velocity_by_name(&mut self, name: &str, velocity: Vec3) -> bool {
        if !velocity.is_finite() || velocity.abs().max_element() > 1.0e4 {
            return false;
        }
        let Some(id) = self.find_node_by_name(name) else {
            return false;
        };
        let Some(handle) = self.nodes[id].rigid_body else {
            return false;
        };
        let Some(body) = self.rigid_body_set.get_mut(handle) else {
            return false;
        };
        if !body.is_dynamic() {
            return false;
        }
        body.set_linvel(vector![velocity.x, velocity.y, velocity.z], true);
        true
    }

    fn dynamic_body_by_name(&mut self, name: &str) -> Option<&mut RigidBody> {
        let id = self.find_node_by_name(name)?;
        let handle = self.nodes[id].rigid_body?;
        let body = self.rigid_body_set.get_mut(handle)?;
        if !body.is_dynamic() {
            return None;
        }
        Some(body)
    }

    /// Applies a persistent force to the first dynamic body named `name`.
    pub fn apply_node_force_by_name(&mut self, name: &str, force: Vec3) -> bool {
        if !force.is_finite() || force.abs().max_element() > 1.0e6 {
            return false;
        }
        let Some(body) = self.dynamic_body_by_name(name) else {
            return false;
        };
        body.add_force(vector![force.x, force.y, force.z], true);
        true
    }

    /// Applies a persistent torque to the first dynamic body named `name`.
    pub fn apply_node_torque_by_name(&mut self, name: &str, torque: Vec3) -> bool {
        if !torque.is_finite() || torque.abs().max_element() > 1.0e6 {
            return false;
        }
        let Some(body) = self.dynamic_body_by_name(name) else {
            return false;
        };
        body.add_torque(vector![torque.x, torque.y, torque.z], true);
        true
    }

    /// Applies an instantaneous impulse to the first dynamic body named `name`.
    pub fn apply_node_impulse_by_name(&mut self, name: &str, impulse: Vec3) -> bool {
        if !impulse.is_finite() || impulse.abs().max_element() > 1.0e4 {
            return false;
        }
        let Some(body) = self.dynamic_body_by_name(name) else {
            return false;
        };
        body.apply_impulse(vector![impulse.x, impulse.y, impulse.z], true);
        true
    }

    /// Updates the motor target and PD gains of the joint on the node named `name`.
    pub fn set_joint_motor_by_name(
        &mut self,
        name: &str,
        target_pos: f32,
        target_vel: f32,
        stiffness: f32,
        damping: f32,
        max_force: f32,
    ) -> bool {
        if !target_pos.is_finite()
            || target_pos.abs() > MAX_JOINT_TARGET
            || !target_vel.is_finite()
            || target_vel.abs() > MAX_JOINT_TARGET
            || !stiffness.is_finite()
            || !(0.0..=MAX_MOTOR_GAIN).contains(&stiffness)
            || !damping.is_finite()
            || !(0.0..=MAX_MOTOR_GAIN).contains(&damping)
            || !max_force.is_finite()
            || !(0.0..=MAX_MOTOR_GAIN).contains(&max_force)
        {
            return false;
        }
        let Some(id) = self.find_node_by_name(name) else {
            return false;
        };
        let Some(joint) = self.nodes.get(id).and_then(|node| node.joint.clone()) else {
            return false;
        };
        let axis = match joint.kind {
            JointKind::Revolute { .. } => JointAxis::AngX,
            JointKind::Prismatic { .. } => JointAxis::LinX,
            JointKind::Spherical => JointAxis::AngX,
            JointKind::Fixed => return false,
        };
        let Some(handle) = self.nodes[id].joint_handle else {
            return false;
        };
        let Some(impulse_joint) = self.impulse_joint_set.get_mut(handle, true) else {
            return false;
        };
        impulse_joint
            .data
            .set_motor(axis, target_pos, target_vel, stiffness, damping);
        impulse_joint.data.set_motor_max_force(axis, max_force);
        if let Some(component) = self.nodes.get_mut(id).and_then(|node| node.joint.as_mut()) {
            component.motor = Some(JointMotor {
                target_pos,
                target_vel,
                stiffness,
                damping,
                max_force,
            });
        }
        true
    }

    /// Updates collider friction/restitution on the first node named `name`.
    /// Values must be finite and within `0.0..=1.0`. Returns `false` when the
    /// node is missing, has no physics component, or a value is invalid.
    pub fn set_node_physics_params_by_name(
        &mut self,
        name: &str,
        friction: Option<f32>,
        restitution: Option<f32>,
    ) -> bool {
        let in_range =
            |value: Option<f32>| value.map_or(true, |v| v.is_finite() && (0.0..=1.0).contains(&v));
        if !in_range(friction) || !in_range(restitution) {
            return false;
        }
        let Some(id) = self.find_node_by_name(name) else {
            return false;
        };
        let Some(handle) = self.nodes.get(id).and_then(|node| node.rigid_body) else {
            return false;
        };
        let Some(phys) = self.nodes.get_mut(id).and_then(|n| n.physics.as_mut()) else {
            return false;
        };
        if let Some(friction) = friction {
            phys.friction = friction;
        }
        if let Some(restitution) = restitution {
            phys.restitution = restitution;
        }
        let colliders: Vec<ColliderHandle> = self
            .rigid_body_set
            .get(handle)
            .map(|body| body.colliders().to_vec())
            .unwrap_or_default();
        for collider_handle in colliders {
            if let Some(collider) = self.collider_set.get_mut(collider_handle) {
                if let Some(friction) = friction {
                    collider.set_friction(friction);
                }
                if let Some(restitution) = restitution {
                    collider.set_restitution(restitution);
                }
            }
        }
        true
    }

    /// Rebuilds the Rapier scene-query acceleration structure after direct
    /// scene mutations (for example scripted `set_node_translation_by_name` calls).
    pub fn refresh_queries(&mut self) {
        self.query_pipeline.update(&self.collider_set);
    }

    /// Simulates a cloned Rapier3D physics world forward to predict where `node_id` will travel/land.
    pub fn predict_trajectory(&self, node_id: NodeId, steps: usize, dt: f32) -> Vec<Vec3> {
        let Some(node) = self.nodes.get(node_id) else {
            return Vec::new();
        };
        let Some(handle) = node.rigid_body else {
            return Vec::new();
        };

        let mut pipeline = PhysicsPipeline::new();
        let mut islands = self.island_manager.clone();
        let mut broad_phase = self.broad_phase.clone();
        let mut narrow_phase = self.narrow_phase.clone();
        let mut bodies = self.rigid_body_set.clone();
        let mut colliders = self.collider_set.clone();
        let mut impulse_joints = self.impulse_joint_set.clone();
        let mut multibody_joints = self.multibody_joint_set.clone();
        let mut ccd = self.ccd_solver.clone();
        let mut params = self.integration_parameters;
        params.dt = dt.clamp(1.0 / 240.0, 1.0 / 15.0);

        let mut points = Vec::with_capacity(steps + 1);
        if let Some(rb) = bodies.get(handle) {
            let t = rb.translation();
            points.push(Vec3::new(t.x, t.y, t.z));
        }

        for _ in 0..steps {
            pipeline.step(
                &self.gravity,
                &params,
                &mut islands,
                &mut broad_phase,
                &mut narrow_phase,
                &mut bodies,
                &mut colliders,
                &mut impulse_joints,
                &mut multibody_joints,
                &mut ccd,
                None,
                &(),
                &(),
            );
            if let Some(rb) = bodies.get(handle) {
                let t = rb.translation();
                points.push(Vec3::new(t.x, t.y, t.z));
            }
        }

        points
    }

    /// Ray-OBB picking against all enabled nodes with a `MeshRendererComponent` or `LightComponent`.
    pub fn raycast_nodes(&self, ray_origin: Vec3, ray_dir: Vec3) -> Option<(NodeId, f32)> {
        if !ray_origin.is_finite() || !ray_dir.is_finite() || ray_dir.length_squared() < 1e-12 {
            return None;
        }
        let mut closest: Option<(NodeId, f32)> = None;
        for (id, node) in self.nodes.iter() {
            if id == self.root || !node.enabled {
                continue;
            }
            if node.mesh_renderer.is_none() && node.light.is_none() {
                continue;
            }
            let world_mat = self.world_matrix(id);
            let determinant = world_mat.determinant();
            if !determinant.is_finite() || determinant.abs() < 1e-12 {
                continue;
            }
            let inv = world_mat.inverse();
            let local_origin = inv.transform_point3(ray_origin);
            let local_dir = inv.transform_vector3(ray_dir).normalize_or_zero();
            if local_dir.length_squared() < 1e-6 {
                continue;
            }

            let (bmin, bmax) = if let Some(m) = node.mesh_renderer.as_ref().map(|m| &m.mesh) {
                match m {
                    MeshKind::Plane => (Vec3::new(-5.0, -0.1, -5.0), Vec3::new(5.0, 0.1, 5.0)),
                    _ => (Vec3::splat(-0.5), Vec3::splat(0.5)),
                }
            } else {
                (Vec3::splat(-0.5), Vec3::splat(0.5))
            };

            if let Some(t_local) = ray_aabb(local_origin, local_dir, bmin, bmax) {
                let hit_world = world_mat.transform_point3(local_origin + local_dir * t_local);
                let dist = hit_world.distance(ray_origin);
                if closest.map_or(true, |(_, best)| dist < best) {
                    closest = Some((id, dist));
                }
            }
        }
        closest
    }

    /// Loads a glTF/GLB file and spawns its meshes into the scene graph.
    pub fn import_gltf_hierarchy(
        &mut self,
        path: impl AsRef<Path>,
    ) -> Result<Vec<NodeId>, SceneError> {
        let path_ref = path.as_ref();
        let path_str = path_ref.to_string_lossy().to_string();
        let metadata = std::fs::metadata(path_ref)
            .map_err(|e| SceneError::GltfLoad(path_str.clone(), e.to_string()))?;
        if !metadata.is_file() || metadata.len() > 64 * 1024 * 1024 {
            return Err(SceneError::GltfLoad(
                path_str,
                "glTF model is not a regular file or exceeds the 64 MiB size limit".into(),
            ));
        }
        // Hierarchy import only needs document metadata; parsing without importing
        // external buffers/images avoids opening arbitrary resource URIs.
        let parsed = mesh::open_gltf_document(path_ref)?;

        for g_node in parsed.nodes() {
            let (translation, rotation, scale) = g_node.transform().decomposed();
            if normalize_quaternion(Quat::from_array(rotation)).is_none() {
                return Err(SceneError::GltfLoad(
                    path_str.clone(),
                    format!(
                        "glTF node {:?} has an invalid rotation quaternion",
                        g_node.name()
                    ),
                ));
            }
            let translation = Vec3::from_array(translation);
            let scale = Vec3::from_array(scale);
            if !translation.is_finite()
                || translation.abs().max_element() > 1.0e6
                || !scale.is_finite()
                || scale.abs().max_element() > 1.0e6
            {
                return Err(SceneError::GltfLoad(
                    path_str.clone(),
                    format!("glTF node {:?} has an unsafe transform", g_node.name()),
                ));
            }
        }

        // glTF documents store nodes as a flat list; rebuild the parent/child
        // relations before spawning so imported skeletons and meshes keep
        // their hierarchy.
        let mut parent_of: HashMap<usize, usize> = HashMap::new();
        for g_node in parsed.nodes() {
            for child in g_node.children() {
                parent_of.insert(child.index(), g_node.index());
            }
        }

        let mut spawned = Vec::new();
        let mut id_by_index: HashMap<usize, NodeId> = HashMap::new();
        for g_node in parsed.nodes() {
            let name = g_node.name().unwrap_or("GltfNode").to_string();
            let id = self.spawn_node(name, Some(self.root));
            let (t, r, s) = g_node.transform().decomposed();
            if let Some(node) = self.nodes.get_mut(id) {
                node.transform.translation = Vec3::from_array(t);
                let rotation = Quat::from_array(r);
                node.transform.rotation = normalize_quaternion(rotation).unwrap_or(Quat::IDENTITY);
                node.transform.scale = Vec3::from_array(s);
                if let Some(mesh) = g_node.mesh() {
                    let (metallic, roughness) = mesh
                        .primitives()
                        .next()
                        .map(|p| {
                            let pbr = p.material().pbr_metallic_roughness();
                            (pbr.metallic_factor(), pbr.roughness_factor())
                        })
                        .unwrap_or((0.1, 0.5));
                    let morph_target_count = mesh
                        .primitives()
                        .map(|p| p.morph_targets().len())
                        .max()
                        .unwrap_or(0);
                    let mut morph_weights = vec![0.0f32; morph_target_count];
                    if let Some(weights) = mesh.weights() {
                        for (i, weight) in weights.iter().take(morph_target_count).enumerate() {
                            if weight.is_finite() {
                                morph_weights[i] = *weight;
                            }
                        }
                    }
                    node.mesh_renderer = Some(MeshRendererComponent {
                        mesh: MeshKind::Gltf {
                            path: path_str.clone(),
                            mesh_index: mesh.index(),
                        },
                        material: MaterialData {
                            base_color: [1.0, 1.0, 1.0, 1.0],
                            metallic,
                            roughness,
                        },
                        morph_weights,
                    });
                }
            }
            id_by_index.insert(g_node.index(), id);
            spawned.push(id);
        }
        for g_node in parsed.nodes() {
            let Some(&parent_index) = parent_of.get(&g_node.index()) else {
                continue;
            };
            let (Some(&id), Some(&parent_id)) = (
                id_by_index.get(&g_node.index()),
                id_by_index.get(&parent_index),
            ) else {
                continue;
            };
            if id == parent_id {
                continue;
            }
            let previous_parent = self.nodes.get(id).and_then(|n| n.parent);
            if previous_parent == Some(parent_id) {
                continue;
            }
            if let Some(node) = self.nodes.get_mut(id) {
                node.parent = Some(parent_id);
            }
            if let Some(parent) = self.nodes.get_mut(parent_id) {
                parent.children.push(id);
            }
            if let Some(previous) = previous_parent {
                if let Some(previous_node) = self.nodes.get_mut(previous) {
                    previous_node.children.retain(|&child| child != id);
                }
            }
        }
        Ok(spawned)
    }
}

fn build_generic_joint(joint: &JointComponent) -> Option<GenericJoint> {
    if validate_joint(joint).is_err() {
        return None;
    }
    let anchor1 = point![
        joint.local_anchor_parent.x,
        joint.local_anchor_parent.y,
        joint.local_anchor_parent.z
    ];
    let anchor2 = point![
        joint.local_anchor_child.x,
        joint.local_anchor_child.y,
        joint.local_anchor_child.z
    ];
    let limits = joint.limits.map(|l| [l[0], l[1]]);
    let motor = joint.motor.as_ref();
    let data = match &joint.kind {
        JointKind::Revolute { axis } => {
            let unit = UnitVector::new_normalize(vector![axis.x, axis.y, axis.z]);
            let mut builder = RevoluteJointBuilder::new(unit)
                .local_anchor1(anchor1)
                .local_anchor2(anchor2)
                .motor_model(MotorModel::ForceBased);
            if let Some(limits) = limits {
                builder = builder.limits(limits);
            }
            if let Some(motor) = motor {
                builder = builder
                    .motor(
                        motor.target_pos,
                        motor.target_vel,
                        motor.stiffness,
                        motor.damping,
                    )
                    .motor_max_force(motor.max_force);
            }
            GenericJoint::from(builder)
        }
        JointKind::Prismatic { axis } => {
            let unit = UnitVector::new_normalize(vector![axis.x, axis.y, axis.z]);
            let mut builder = PrismaticJointBuilder::new(unit)
                .local_anchor1(anchor1)
                .local_anchor2(anchor2)
                .motor_model(MotorModel::ForceBased);
            if let Some(limits) = limits {
                builder = builder.limits(limits);
            }
            if let Some(motor) = motor {
                builder = builder
                    .set_motor(
                        motor.target_pos,
                        motor.target_vel,
                        motor.stiffness,
                        motor.damping,
                    )
                    .motor_max_force(motor.max_force);
            }
            GenericJoint::from(builder)
        }
        JointKind::Spherical => {
            let builder = SphericalJointBuilder::new()
                .local_anchor1(anchor1)
                .local_anchor2(anchor2);
            GenericJoint::from(builder)
        }
        JointKind::Fixed => {
            let builder = FixedJointBuilder::new()
                .local_anchor1(anchor1)
                .local_anchor2(anchor2);
            GenericJoint::from(builder)
        }
    };
    Some(data)
}

fn ray_aabb(origin: Vec3, dir: Vec3, bmin: Vec3, bmax: Vec3) -> Option<f32> {
    let mut tmin = 0.0f32;
    let mut tmax = f32::MAX;
    for i in 0..3 {
        let o = origin[i];
        let d = dir[i];
        if d.abs() < 1e-6 {
            if o < bmin[i] || o > bmax[i] {
                return None;
            }
        } else {
            let inv_d = 1.0 / d;
            let mut t1 = (bmin[i] - o) * inv_d;
            let mut t2 = (bmax[i] - o) * inv_d;
            if t1 > t2 {
                std::mem::swap(&mut t1, &mut t2);
            }
            tmin = tmin.max(t1);
            tmax = tmax.min(t2);
            if tmin > tmax {
                return None;
            }
        }
    }
    Some(tmin)
}

fn validate_snapshot(snap: &SceneSnapshot) -> Result<(), SceneError> {
    if snap.nodes.len() > MAX_SCENE_NODES {
        return Err(SceneError::InvalidScene(format!(
            "scene exceeds the {MAX_SCENE_NODES}-node limit"
        )));
    }
    if !snap.nodes.contains_key(snap.root) {
        return Err(SceneError::InvalidScene("root node does not exist".into()));
    }
    if snap.nodes[snap.root].parent.is_some() {
        return Err(SceneError::InvalidScene("root node has a parent".into()));
    }

    let expected_edges = snap.nodes.len().saturating_sub(1);
    let mut edge_count = 0usize;
    let mut listed_edges = std::collections::HashSet::with_capacity(expected_edges);
    for (parent_id, node) in snap.nodes.iter() {
        for child_id in &node.children {
            edge_count = edge_count.saturating_add(1);
            if edge_count > expected_edges {
                return Err(SceneError::InvalidScene(
                    "scene hierarchy has too many child references".into(),
                ));
            }
            if !listed_edges.insert((parent_id, *child_id)) {
                return Err(SceneError::InvalidScene(format!(
                    "node {:?} lists a child more than once",
                    parent_id
                )));
            }
        }
    }
    if edge_count != expected_edges {
        return Err(SceneError::InvalidScene(
            "scene hierarchy has missing child references".into(),
        ));
    }

    for (id, node) in snap.nodes.iter() {
        if !node.transform.translation.is_finite()
            || node.transform.translation.abs().max_element() > 1.0e6
            || normalize_quaternion(node.transform.rotation).is_none()
            || !node.transform.scale.is_finite()
            || node.transform.scale.abs().max_element() > 1.0e6
        {
            return Err(SceneError::InvalidScene(format!(
                "node {:?} has a non-finite transform or invalid rotation quaternion",
                id
            )));
        }
        if let Some(physics) = &node.physics {
            let scaled_half_extents =
                physics.half_extents * node.transform.scale.abs().max(Vec3::splat(0.01));
            if !physics.half_extents.is_finite()
                || !physics.initial_velocity.is_finite()
                || physics.initial_velocity.abs().max_element() > 1.0e4
                || !physics.restitution.is_finite()
                || !physics.friction.is_finite()
                || !scaled_half_extents.is_finite()
                || scaled_half_extents.min_element() <= 0.0
                || scaled_half_extents.max_element() > 1.0e6
                || physics.half_extents.x < 0.0
                || physics.half_extents.y < 0.0
                || physics.half_extents.z < 0.0
                || !(0.0..=1.0).contains(&physics.restitution)
                || !(0.0..=1.0).contains(&physics.friction)
            {
                return Err(SceneError::InvalidScene(format!(
                    "node {:?} has non-finite physics values",
                    id
                )));
            }
        }
        if let Some(light) = &node.light {
            if light.color.iter().any(|v| !v.is_finite()) || !light.intensity.is_finite() {
                return Err(SceneError::InvalidScene(format!(
                    "node {:?} has non-finite light values",
                    id
                )));
            }
            if let LightKind::Point { range } = light.kind {
                if !range.is_finite() {
                    return Err(SceneError::InvalidScene(format!(
                        "node {:?} has a non-finite light range",
                        id
                    )));
                }
            }
        }
        if let Some(mesh) = &node.mesh_renderer {
            if mesh.material.base_color.iter().any(|v| !v.is_finite())
                || !mesh.material.metallic.is_finite()
                || !mesh.material.roughness.is_finite()
                || mesh.morph_weights.iter().any(|v| !v.is_finite())
            {
                return Err(SceneError::InvalidScene(format!(
                    "node {:?} has non-finite material values",
                    id
                )));
            }
        }
        if let Some(skeleton) = &node.skeleton {
            skeleton::validate_component(skeleton)?;
        }
        if let Some(sensor) = &node.raycast_sensor {
            validate_raycast_sensor(sensor).map_err(|error| {
                SceneError::InvalidScene(format!(
                    "node {:?} has an invalid raycast sensor: {error}",
                    id
                ))
            })?;
        }
        if let Some(lidar) = &node.lidar_3d {
            validate_lidar_3d(lidar).map_err(|error| {
                SceneError::InvalidScene(format!(
                    "node {:?} has an invalid 3D lidar: {error}",
                    id
                ))
            })?;
        }
        if let Some(camera) = &node.depth_camera {
            validate_depth_camera(camera).map_err(|error| {
                SceneError::InvalidScene(format!(
                    "node {:?} has an invalid depth camera: {error}",
                    id
                ))
            })?;
        }
        if let Some(joint) = &node.joint {
            validate_joint(joint).map_err(|error| {
                SceneError::InvalidScene(format!("node {:?} has an invalid joint: {error}", id))
            })?;
            if !snap.nodes.contains_key(joint.parent) {
                return Err(SceneError::InvalidScene(format!(
                    "node {:?} joint references a missing parent",
                    id
                )));
            }
            if joint.parent == id {
                return Err(SceneError::InvalidScene(format!(
                    "node {:?} joint references itself as parent",
                    id
                )));
            }
        }

        if id != snap.root {
            let parent = node
                .parent
                .ok_or_else(|| SceneError::InvalidScene(format!("node {:?} has no parent", id)))?;
            let parent_node = snap.nodes.get(parent).ok_or_else(|| {
                SceneError::InvalidScene(format!("node {:?} references a missing parent", id))
            })?;
            if !listed_edges.contains(&(parent, id)) {
                return Err(SceneError::InvalidScene(format!(
                    "parent of node {:?} does not list it as a child",
                    id
                )));
            }
        }

        for child in &node.children {
            let child_node = snap.nodes.get(*child).ok_or_else(|| {
                SceneError::InvalidScene(format!("node {:?} references a missing child", id))
            })?;
            if child_node.parent != Some(id) {
                return Err(SceneError::InvalidScene(format!(
                    "child {:?} does not refer back to its parent",
                    child
                )));
            }
        }

        let mut visited = std::collections::HashSet::new();
        let mut current = Some(id);
        while let Some(ancestor) = current {
            if visited.len() > 64 {
                return Err(SceneError::InvalidScene(format!(
                    "node {:?} exceeds the supported hierarchy depth",
                    id
                )));
            }
            if !visited.insert(ancestor) {
                return Err(SceneError::InvalidScene(format!(
                    "cycle in parent chain at node {:?}",
                    ancestor
                )));
            }
            if ancestor == snap.root {
                break;
            }
            current = snap.nodes.get(ancestor).and_then(|n| n.parent);
        }
        if !visited.contains(&snap.root) {
            return Err(SceneError::InvalidScene(format!(
                "node {:?} is not connected to the root",
                id
            )));
        }
    }
    Ok(())
}

/// Normalizes quaternions without overflowing on large, finite components.
/// `None` denotes a non-finite or zero quaternion.
fn normalize_quaternion(rotation: Quat) -> Option<Quat> {
    if !rotation.is_finite() {
        return None;
    }
    let scale = rotation
        .x
        .abs()
        .max(rotation.y.abs())
        .max(rotation.z.abs())
        .max(rotation.w.abs());
    if scale == 0.0 || !scale.is_finite() {
        return None;
    }
    let scaled = Quat::from_xyzw(
        rotation.x / scale,
        rotation.y / scale,
        rotation.z / scale,
        rotation.w / scale,
    );
    let length = scaled.length();
    if length == 0.0 || !length.is_finite() {
        return None;
    }
    Some(Quat::from_xyzw(
        scaled.x / length,
        scaled.y / length,
        scaled.z / length,
        scaled.w / length,
    ))
}

/// Converts a normalized quaternion to Rapier's scaled-axis angular-vector form.
fn quaternion_to_scaled_axis(rotation: Quat) -> AngVector<Real> {
    let rotation = normalize_quaternion(rotation).unwrap_or(Quat::IDENTITY);
    let (axis, angle) = rotation.to_axis_angle();
    AngVector::new(axis.x * angle, axis.y * angle, axis.z * angle)
}

impl Default for SceneWorld {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn invalid_snapshot_does_not_replace_live_scene() {
        let mut world = SceneWorld::new();
        let existing = world.spawn_node("Existing", None);
        let mut invalid = world.snapshot();
        invalid.nodes.remove(invalid.root);

        assert!(world.try_restore(invalid).is_err());
        assert!(world.nodes.contains_key(existing));
        assert!(world.nodes.contains_key(world.root));
    }

    #[test]
    fn invalid_physics_values_are_rejected_from_snapshots() {
        let mut world = SceneWorld::new();
        let id = world.spawn_node("Bad body", None);
        world.nodes[id].physics = Some(PhysicsComponent {
            half_extents: Vec3::new(-1.0, 1.0, 1.0),
            ..Default::default()
        });

        assert!(matches!(
            world.try_restore(world.snapshot()),
            Err(SceneError::InvalidScene(_))
        ));
    }

    #[test]
    fn invalid_step_delta_is_ignored() {
        let mut world = SceneWorld::new();
        let id = world.spawn_node("Body", None);
        world.add_dynamic_box(id, Vec3::splat(0.5));
        let before = world.integration_parameters.dt;

        world.step_physics(f32::NAN);
        world.step_physics(f32::INFINITY);
        world.step_physics(0.0);

        assert_eq!(world.integration_parameters.dt, before);
    }

    #[test]
    fn physics_body_uses_normalized_quaternion_scaled_axis() {
        let mut world = SceneWorld::new();
        let id = world.spawn_node("Quarter turn", None);
        world.nodes[id].transform.rotation = Quat::from_rotation_y(std::f32::consts::FRAC_PI_2);
        world.nodes[id].physics = Some(PhysicsComponent::default());
        world.rebuild_physics();

        let handle = world.nodes[id].rigid_body.unwrap();
        let rotation = world.rigid_body_set[handle].rotation();
        assert!((rotation.angle() - std::f32::consts::FRAC_PI_2).abs() < 1e-5);
        let rotated_x = rotation.transform_vector(&vector![1.0, 0.0, 0.0]);
        assert!((rotated_x.z + 1.0).abs() < 1e-5);
    }

    #[test]
    fn invalid_quaternion_falls_back_to_identity_for_physics() {
        let mut world = SceneWorld::new();
        let id = world.spawn_node("Invalid rotation", None);
        world.nodes[id].transform.rotation = Quat::from_xyzw(0.0, 0.0, 0.0, 0.0);
        world.nodes[id].physics = Some(PhysicsComponent::default());
        world.rebuild_physics();

        let handle = world.nodes[id].rigid_body.unwrap();
        assert!(world.rigid_body_set[handle].rotation().angle() < 1e-6);
    }

    #[test]
    fn restore_normalizes_valid_non_unit_quaternion() {
        let mut world = SceneWorld::new();
        let id = world.spawn_node("Scaled rotation", None);
        let mut snapshot = world.snapshot();
        let quarter_turn = Quat::from_rotation_y(std::f32::consts::FRAC_PI_2);
        snapshot.nodes[id].transform.rotation = Quat::from_xyzw(
            quarter_turn.x * 3.0,
            quarter_turn.y * 3.0,
            quarter_turn.z * 3.0,
            quarter_turn.w * 3.0,
        );

        world.try_restore(snapshot).unwrap();
        assert!((world.nodes[id].transform.rotation.length() - 1.0).abs() < 1e-6);
    }

    #[test]
    fn restore_rejects_zero_quaternion_without_changing_world() {
        let mut world = SceneWorld::new();
        let existing = world.spawn_node("Existing", None);
        let mut snapshot = world.snapshot();
        snapshot.nodes[existing].transform.rotation = Quat::from_xyzw(0.0, 0.0, 0.0, 0.0);

        assert!(matches!(
            world.try_restore(snapshot),
            Err(SceneError::InvalidScene(_))
        ));
        assert!(world.nodes.contains_key(existing));
        assert_eq!(world.nodes[existing].transform.rotation, Quat::IDENTITY);
    }

    #[test]
    fn revolute_joint_motor_steps_child_body() {
        let mut world = SceneWorld::new();
        world.gravity = vector![0.0, 0.0, 0.0];
        let base = world.spawn_node("Base", None);
        world.nodes[base].physics = Some(PhysicsComponent {
            body_type: PhysicsBodyType::Static,
            half_extents: Vec3::splat(0.25),
            ..Default::default()
        });
        let link = world.spawn_node("Link", None);
        world.nodes[link].transform.translation = Vec3::new(1.0, 0.0, 0.0);
        world.nodes[link].physics = Some(PhysicsComponent {
            body_type: PhysicsBodyType::Dynamic,
            half_extents: Vec3::new(0.5, 0.25, 0.25),
            ..Default::default()
        });
        world.nodes[link].joint = Some(JointComponent {
            parent: base,
            kind: JointKind::Revolute { axis: Vec3::Y },
            local_anchor_parent: Vec3::new(1.0, 0.0, 0.0),
            local_anchor_child: Vec3::ZERO,
            limits: None,
            motor: Some(JointMotor {
                target_pos: 1.0,
                target_vel: 0.0,
                stiffness: 100.0,
                damping: 10.0,
                max_force: 1000.0,
            }),
        });
        world.rebuild_physics();
        assert_eq!(world.impulse_joint_set.len(), 1);

        for _ in 0..120 {
            world.step_physics(1.0 / 60.0);
        }
        let (_, angle) = world.nodes[link].transform.rotation.to_axis_angle();
        assert!(angle.abs() > 0.1, "joint motor did not rotate the link: {angle}");

        assert!(world.set_joint_motor_by_name("Link", -1.0, 0.0, 100.0, 10.0, 1000.0));
        assert!(!world.set_joint_motor_by_name("Missing", 0.0, 0.0, 1.0, 1.0, 1.0));
    }

    #[test]
    fn invalid_joint_components_are_rejected_by_snapshot_validation() {
        let mut world = SceneWorld::new();
        let parent = world.spawn_node("Parent", None);
        let child = world.spawn_node("Child", None);
        world.nodes[child].joint = Some(JointComponent {
            parent,
            kind: JointKind::Revolute { axis: Vec3::ZERO },
            local_anchor_parent: Vec3::ZERO,
            local_anchor_child: Vec3::ZERO,
            limits: None,
            motor: None,
        });
        assert!(world.try_restore(world.snapshot()).is_err());

        world.nodes[child].joint = Some(JointComponent {
            parent,
            kind: JointKind::Revolute { axis: Vec3::Y },
            local_anchor_parent: Vec3::ZERO,
            local_anchor_child: Vec3::ZERO,
            limits: Some([1.0, -1.0]),
            motor: None,
        });
        assert!(world.try_restore(world.snapshot()).is_err());

        world.nodes[child].joint = Some(JointComponent {
            parent,
            kind: JointKind::Prismatic { axis: Vec3::X },
            local_anchor_parent: Vec3::ZERO,
            local_anchor_child: Vec3::ZERO,
            limits: None,
            motor: Some(JointMotor {
                target_pos: 0.0,
                target_vel: 0.0,
                stiffness: -1.0,
                damping: 0.0,
                max_force: 10.0,
            }),
        });
        assert!(world.try_restore(world.snapshot()).is_err());
    }

    #[test]
    fn contact_sensor_detects_box_landing_on_floor() {
        let mut world = SceneWorld::new();
        let floor = world.spawn_node("Floor", None);
        world.nodes[floor].transform.translation = Vec3::new(0.0, -0.5, 0.0);
        world.nodes[floor].physics = Some(PhysicsComponent {
            body_type: PhysicsBodyType::Static,
            half_extents: Vec3::new(5.0, 0.5, 5.0),
            ..Default::default()
        });
        let box_node = world.spawn_node("Box", None);
        world.nodes[box_node].transform.translation = Vec3::new(0.0, 1.5, 0.0);
        world.nodes[box_node].physics = Some(PhysicsComponent {
            body_type: PhysicsBodyType::Dynamic,
            half_extents: Vec3::splat(0.5),
            ..Default::default()
        });
        world.rebuild_physics();
        assert!(!world.is_in_contact(box_node));

        for _ in 0..180 {
            world.step_physics(1.0 / 60.0);
        }
        assert!(world.is_in_contact(box_node));
        let contacts = world.contacts(box_node);
        assert!(!contacts.is_empty());
        assert!(contacts.iter().any(|c| c.other == Some(floor)));
        assert!(contacts.iter().any(|c| c.total_impulse > 0.0));
        assert!(contacts.iter().any(|c| c.normal.y.abs() > 0.8));
    }

    #[test]
    fn load_urdf_str_parses_two_link_arm_with_revolute_joint() {
        let urdf = r#"<?xml version="1.0"?>
<robot name="arm">
  <link name="base_link">
    <collision><geometry><box size="0.2 0.2 0.2"/></geometry></collision>
  </link>
  <link name="upper_arm">
    <collision><geometry><box size="0.2 0.2 1.0"/></geometry></collision>
  </link>
  <joint name="shoulder" type="revolute">
    <parent link="base_link"/>
    <child link="upper_arm"/>
    <origin xyz="0 0 0.2" rpy="0 0 0"/>
    <axis xyz="0 1 0"/>
    <limit lower="-1.57" upper="1.57" effort="10" velocity="1"/>
  </joint>
</robot>"#;
        let world = load_urdf_str(urdf).unwrap();
        let base = world.find_node_by_name("base_link").unwrap();
        let arm = world.find_node_by_name("upper_arm").unwrap();
        assert_eq!(
            world.nodes[arm].transform.translation,
            Vec3::new(0.0, 0.0, 0.2)
        );
        let joint = world.nodes[arm].joint.as_ref().unwrap();
        assert_eq!(joint.parent, base);
        assert!(
            matches!(joint.kind, JointKind::Revolute { axis } if (axis - Vec3::Y).length() < 1e-6)
        );
        assert_eq!(joint.limits, Some([-1.57, 1.57]));
        assert_eq!(world.impulse_joint_set.len(), 1);
    }
}
