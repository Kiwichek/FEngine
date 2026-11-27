pub mod mesh;

use std::collections::HashMap;
use std::path::Path;

use fengine_math::{Mat4, Quat, Transform, Vec3};
pub use kinesis;
use kinesis::{BehaviorPreset, BoneId, KinesisCharacter, KinesisConfig};
use rapier3d::prelude::*;
use serde::{Deserialize, Serialize};
use slotmap::{new_key_type, SlotMap};
use thiserror::Error;

new_key_type! {
    pub struct NodeId;
}

#[derive(Debug, Error)]
pub enum SceneError {
    #[error("failed to load glTF from {0}: {1}")]
    GltfLoad(String, String),
    #[error("failed to serialize/deserialize scene: {0}")]
    Serde(String),
    #[error("IO error: {0}")]
    Io(#[from] std::io::Error),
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
pub struct RagdollComponent {
    pub preset: BehaviorPreset,
    pub muscle_strength: f32,
    pub balance_strength: f32,
    pub grab_enabled: bool,
    pub auto_get_up: bool,
}

impl Default for RagdollComponent {
    fn default() -> Self {
        Self {
            preset: BehaviorPreset::Normal,
            muscle_strength: 1.0,
            balance_strength: 1.0,
            grab_enabled: true,
            auto_get_up: true,
        }
    }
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
    pub ragdoll: Option<RagdollComponent>,
    #[serde(skip)]
    pub rigid_body: Option<RigidBodyHandle>,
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
            ragdoll: None,
            rigid_body: None,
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
    pub ragdolls: HashMap<NodeId, KinesisCharacter>,
}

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
            ragdolls: HashMap::new(),
        }
    }

    pub fn snapshot(&self) -> SceneSnapshot {
        SceneSnapshot {
            nodes: self.nodes.clone(),
            root: self.root,
        }
    }

    pub fn restore(&mut self, snap: SceneSnapshot) {
        self.nodes = snap.nodes;
        self.root = snap.root;
        self.rebuild_physics();
    }

    pub fn save_json(&self, path: impl AsRef<Path>) -> Result<(), SceneError> {
        let snap = self.snapshot();
        let json = serde_json::to_string_pretty(&snap)
            .map_err(|e| SceneError::Serde(e.to_string()))?;
        std::fs::write(path, json)?;
        Ok(())
    }

    pub fn load_json(&mut self, path: impl AsRef<Path>) -> Result<(), SceneError> {
        let json = std::fs::read_to_string(path)?;
        let snap: SceneSnapshot =
            serde_json::from_str(&json).map_err(|e| SceneError::Serde(e.to_string()))?;
        self.restore(snap);
        Ok(())
    }

    pub fn spawn_node(&mut self, name: impl Into<String>, parent: Option<NodeId>) -> NodeId {
        let parent_id = parent.unwrap_or(self.root);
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
            if let Some(ch) = self.ragdolls.remove(&node_id) {
                ch.rig.despawn(
                    &mut self.rigid_body_set,
                    &mut self.island_manager,
                    &mut self.collider_set,
                    &mut self.impulse_joint_set,
                    &mut self.multibody_joint_set,
                );
            }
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
        self.ragdolls.clear();

        let ids: Vec<NodeId> = self.nodes.keys().collect();
        for id in ids {
            let Some(node) = self.nodes.get(id).cloned() else {
                continue;
            };
            if !node.enabled {
                continue;
            }
            if let Some(rag) = node.ragdoll.as_ref() {
                let fwd = node.transform.rotation * Vec3::Z;
                let yaw = fwd.x.atan2(fwd.z);
                let mut cfg = KinesisConfig::default();
                cfg.apply_preset(rag.preset);
                cfg.muscle_strength = rag.muscle_strength;
                cfg.balance_strength = rag.balance_strength;
                cfg.grab_enabled = rag.grab_enabled;
                cfg.auto_get_up = rag.auto_get_up;
                let ch = KinesisCharacter::spawn(
                    node.transform.translation,
                    yaw,
                    cfg,
                    &mut self.rigid_body_set,
                    &mut self.collider_set,
                    &mut self.impulse_joint_set,
                );
                self.ragdolls.insert(id, ch);
            }
            let Some(phys) = node.physics else {
                if let Some(n) = self.nodes.get_mut(id) {
                    n.rigid_body = None;
                }
                continue;
            };

            let pos = node.transform.translation;
            let rot = node.transform.rotation;
            let builder = match phys.body_type {
                PhysicsBodyType::Dynamic => RigidBodyBuilder::dynamic(),
                PhysicsBodyType::Static => RigidBodyBuilder::fixed(),
                PhysicsBodyType::Kinematic => RigidBodyBuilder::kinematic_position_based(),
            };
            let rb = builder
                .translation(vector![pos.x, pos.y, pos.z])
                .rotation(AngVector::new(rot.x, rot.y, rot.z))
                .linvel(vector![
                    phys.initial_velocity.x,
                    phys.initial_velocity.y,
                    phys.initial_velocity.z
                ])
                .build();
            let he = phys.half_extents * node.transform.scale.abs().max(Vec3::splat(0.01));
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
    }

    /// Steps Rapier3D physics + Kinesis active ragdolls and syncs transforms back to scene nodes.
    pub fn step_physics(&mut self, dt: f32) {
        let clamped_dt = dt.clamp(1.0 / 240.0, 1.0 / 15.0);
        self.query_pipeline.update(&self.collider_set);
        // Resolve hand and foot contacts between controller ticks, including at low render rates.
        let substeps = if self.ragdolls.is_empty() {
            1
        } else {
            (clamped_dt * 60.0).ceil() as u32
        };
        if substeps == 1 {
            self.advance_physics(clamped_dt);
        } else {
            // A position-driven platform's requested pose is its end-of-frame pose.
            let moving_platforms: Vec<_> = self.rigid_body_set.iter()
                .filter(|(_, rb)| rb.body_type() == RigidBodyType::KinematicPositionBased
                    && rb.position() != rb.next_position())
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

        for (id, node) in self.nodes.iter_mut() {
            if let Some(ch) = self.ragdolls.get(&id) {
                if let Some(pelvis) = self.rigid_body_set.get(ch.rig.body(BoneId::Pelvis)) {
                    let t = pelvis.translation();
                    node.transform.translation = Vec3::new(t.x, t.y - 0.92, t.z);
                }
                continue;
            }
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

    fn advance_physics(&mut self, dt: f32) {
        self.integration_parameters.dt = dt;

        for ch in self.ragdolls.values_mut() {
            ch.step(
                dt,
                &mut self.rigid_body_set,
                &self.collider_set,
                &mut self.impulse_joint_set,
                &self.query_pipeline,
            );
        }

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

    /// Raycasts against Rapier3D colliders and identifies any hit Kinesis active ragdoll bone.
    pub fn raycast_ragdoll_bone(
        &self,
        ray_origin: Vec3,
        ray_dir: Vec3,
    ) -> Option<(NodeId, BoneId, Vec3, f32)> {
        let dir = ray_dir.normalize_or_zero();
        if dir.length_squared() < 1e-6 {
            return None;
        }
        let ray = Ray::new(
            point![ray_origin.x, ray_origin.y, ray_origin.z],
            vector![dir.x, dir.y, dir.z],
        );
        let (col_h, toi) = self.query_pipeline.cast_ray(
            &self.rigid_body_set,
            &self.collider_set,
            &ray,
            250.0,
            true,
            QueryFilter::new().exclude_sensors(),
        )?;
        let hit_point = ray_origin + dir * toi;
        for (&node_id, ch) in &self.ragdolls {
            if let Some(bone) = ch.rig.bone_for_collider(col_h) {
                return Some((node_id, bone, hit_point, toi));
            }
        }
        None
    }

    pub fn shove_ragdoll(&mut self, node_id: Option<NodeId>, dir: Vec3, strength: f32) {
        for (&id, ch) in self.ragdolls.iter_mut() {
            if node_id.is_none() || node_id == Some(id) {
                ch.apply_shove(dir, strength, &mut self.rigid_body_set);
            }
        }
    }

    pub fn hit_ragdoll_bone(
        &mut self,
        node_id: Option<NodeId>,
        bone: BoneId,
        impulse: Vec3,
        hit_point: Option<Vec3>,
    ) {
        for (&id, ch) in self.ragdolls.iter_mut() {
            if node_id.is_none() || node_id == Some(id) {
                let pt = hit_point.unwrap_or_else(|| {
                    self.rigid_body_set
                        .get(ch.rig.body(bone))
                        .map(|rb| {
                            let t = rb.position().translation;
                            Vec3::new(t.x, t.y, t.z)
                        })
                        .unwrap_or(Vec3::ZERO)
                });
                ch.apply_hit_impulse(bone, impulse, pt, &mut self.rigid_body_set);
            }
        }
    }

    pub fn car_hit_ragdoll(&mut self, node_id: Option<NodeId>, dir: Vec3, speed: f32) {
        for (&id, ch) in self.ragdolls.iter_mut() {
            if node_id.is_none() || node_id == Some(id) {
                ch.trigger_car_hit(dir, speed, &mut self.rigid_body_set);
            }
        }
    }

    pub fn set_ragdoll_preset(&mut self, node_id: Option<NodeId>, preset: BehaviorPreset) {
        for (id, node) in self.nodes.iter_mut() {
            if node_id.is_some() && node_id != Some(id) {
                continue;
            }
            if let Some(rag) = node.ragdoll.as_mut() {
                let mut cfg = KinesisConfig::default();
                cfg.apply_preset(preset);
                rag.preset = preset;
                rag.muscle_strength = cfg.muscle_strength;
                rag.balance_strength = cfg.balance_strength;
            }
        }
        for (&id, ch) in self.ragdolls.iter_mut() {
            if node_id.is_none() || node_id == Some(id) {
                ch.config.apply_preset(preset);
            }
        }
    }

    pub fn sync_ragdoll_config_from_node(&mut self, node_id: NodeId) {
        if let (Some(node), Some(ch)) = (self.nodes.get(node_id), self.ragdolls.get_mut(&node_id)) {
            if let Some(rag) = node.ragdoll.as_ref() {
                ch.config.apply_preset(rag.preset);
                ch.config.muscle_strength = rag.muscle_strength;
                ch.config.balance_strength = rag.balance_strength;
                ch.config.grab_enabled = rag.grab_enabled;
                ch.config.auto_get_up = rag.auto_get_up;
            }
        }
    }

    pub fn force_ragdoll_get_up(&mut self, node_id: Option<NodeId>) {
        for (&id, ch) in self.ragdolls.iter_mut() {
            if node_id.is_none() || node_id == Some(id) {
                ch.force_get_up();
            }
        }
    }

    pub fn release_ragdoll_grabs(&mut self, node_id: Option<NodeId>) {
        for (&id, ch) in self.ragdolls.iter_mut() {
            if node_id.is_none() || node_id == Some(id) {
                ch.release_grabs(&mut self.impulse_joint_set);
            }
        }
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
        let mut closest: Option<(NodeId, f32)> = None;
        for (id, node) in self.nodes.iter() {
            if id == self.root || !node.enabled {
                continue;
            }
            if node.mesh_renderer.is_none() && node.light.is_none() && node.ragdoll.is_none() {
                continue;
            }
            let world_mat = self.world_matrix(id);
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
            } else if node.ragdoll.is_some() {
                (Vec3::new(-0.45, 0.0, -0.35), Vec3::new(0.45, 1.80, 0.35))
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
    pub fn import_gltf_hierarchy(&mut self, path: impl AsRef<Path>) -> Result<Vec<NodeId>, SceneError> {
        let path_ref = path.as_ref();
        let path_str = path_ref.to_string_lossy().to_string();
        let (doc, _, _) = gltf::import(path_ref)
            .map_err(|e| SceneError::GltfLoad(path_str.clone(), e.to_string()))?;

        let mut spawned = Vec::new();
        for g_node in doc.nodes() {
            let name = g_node.name().unwrap_or("GltfNode").to_string();
            let id = self.spawn_node(name, Some(self.root));
            let (t, r, s) = g_node.transform().decomposed();
            if let Some(node) = self.nodes.get_mut(id) {
                node.transform.translation = Vec3::from_array(t);
                node.transform.rotation = Quat::from_array(r);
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
                    });
                }
            }
            spawned.push(id);
        }
        Ok(spawned)
    }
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

impl Default for SceneWorld {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ragdoll_and_moving_platform_advance_at_physics_rate() {
        let mut world = SceneWorld::new();
        let actor = world.spawn_node("Actor", None);
        world.nodes[actor].ragdoll = Some(RagdollComponent::default());
        world.nodes[actor].transform.translation.y = 3.0;
        let platform = world.spawn_node("Platform", None);
        world.nodes[platform].physics = Some(PhysicsComponent {
            body_type: PhysicsBodyType::Kinematic,
            ..Default::default()
        });
        world.rebuild_physics();

        let h = world.nodes[platform].rigid_body.unwrap();
        let frame_dt = 1.0 / 15.0;
        world.rigid_body_set[h].set_next_kinematic_translation(vector![frame_dt, 0.0, 0.0]);
        world.step_physics(frame_dt);
        assert!((world.rigid_body_set[h].translation().x - frame_dt).abs() < 1e-5);
        assert!((world.rigid_body_set[h].linvel().x - 1.0).abs() < 1e-4);
        assert!((world.ragdolls[&actor].time - frame_dt).abs() < 1e-5);
        assert!(world.integration_parameters.dt <= 1.0 / 60.0);
    }

    #[test]
    fn test_scene_ragdoll_snapshot_raycast_and_step() {
        let mut world = SceneWorld::new();
        let ground = world.spawn_node("Ground", None);
        if let Some(n) = world.nodes.get_mut(ground) {
            n.transform.translation = Vec3::new(0.0, -0.5, 0.0);
            n.physics = Some(PhysicsComponent {
                body_type: PhysicsBodyType::Static,
                half_extents: Vec3::new(15.0, 0.5, 15.0),
                ..Default::default()
            });
        }
        let actor = world.spawn_node("KinesisActor", None);
        if let Some(n) = world.nodes.get_mut(actor) {
            n.ragdoll = Some(RagdollComponent::default());
        }
        world.rebuild_physics();

        assert!(world.ragdolls.contains_key(&actor));
        for _ in 0..30 {
            world.step_physics(1.0 / 60.0);
        }

        // Raycast right into Chest height (~1.30m) from front (+Z toward origin)
        let hit = world.raycast_ragdoll_bone(Vec3::new(0.0, 1.30, 3.0), Vec3::new(0.0, 0.0, -1.0));
        assert!(hit.is_some(), "Should hit standing ragdoll chest/torso bone");
        let (hit_id, hit_bone, _, _) = hit.unwrap();
        assert_eq!(hit_id, actor);
        assert!(matches!(hit_bone, BoneId::Chest | BoneId::Spine | BoneId::Head | BoneId::Pelvis));

        // JSON snapshot / restore preserves RagdollComponent & respawns ragdoll cleanly
        let json = serde_json::to_string(&world.snapshot()).unwrap();
        let snap: SceneSnapshot = serde_json::from_str(&json).unwrap();
        let mut restored = SceneWorld::new();
        restored.restore(snap);
        assert_eq!(restored.ragdolls.len(), 1);
    }
}
