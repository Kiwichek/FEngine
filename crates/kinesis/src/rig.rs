use glam::{Mat4, Quat, Vec3};
use rapier3d::na;
use rapier3d::prelude::*;
use serde::{Deserialize, Serialize};

/// All 16 anatomical rigid-body bones in the `kinesis` humanoid rig (connected by 15 joints).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[repr(usize)]
pub enum BoneId {
    Pelvis = 0,
    Spine = 1,
    Chest = 2,
    Head = 3,
    LeftUpperArm = 4,
    LeftForearm = 5,
    LeftHand = 6,
    RightUpperArm = 7,
    RightForearm = 8,
    RightHand = 9,
    LeftThigh = 10,
    LeftShin = 11,
    LeftFoot = 12,
    RightThigh = 13,
    RightShin = 14,
    RightFoot = 15,
}

impl BoneId {
    pub const COUNT: usize = 16;

    pub const ALL: [BoneId; Self::COUNT] = [
        Self::Pelvis,
        Self::Spine,
        Self::Chest,
        Self::Head,
        Self::LeftUpperArm,
        Self::LeftForearm,
        Self::LeftHand,
        Self::RightUpperArm,
        Self::RightForearm,
        Self::RightHand,
        Self::LeftThigh,
        Self::LeftShin,
        Self::LeftFoot,
        Self::RightThigh,
        Self::RightShin,
        Self::RightFoot,
    ];

    pub fn name(self) -> &'static str {
        match self {
            Self::Pelvis => "Pelvis",
            Self::Spine => "Spine",
            Self::Chest => "Chest",
            Self::Head => "Head",
            Self::LeftUpperArm => "LeftUpperArm",
            Self::LeftForearm => "LeftForearm",
            Self::LeftHand => "LeftHand",
            Self::RightUpperArm => "RightUpperArm",
            Self::RightForearm => "RightForearm",
            Self::RightHand => "RightHand",
            Self::LeftThigh => "LeftThigh",
            Self::LeftShin => "LeftShin",
            Self::LeftFoot => "LeftFoot",
            Self::RightThigh => "RightThigh",
            Self::RightShin => "RightShin",
            Self::RightFoot => "RightFoot",
        }
    }

    pub fn from_name(s: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|b| b.name().eq_ignore_ascii_case(s))
    }

    pub fn parent(self) -> Option<Self> {
        match self {
            Self::Pelvis => None,
            Self::Spine => Some(Self::Pelvis),
            Self::Chest => Some(Self::Spine),
            Self::Head => Some(Self::Chest),
            Self::LeftUpperArm => Some(Self::Chest),
            Self::LeftForearm => Some(Self::LeftUpperArm),
            Self::LeftHand => Some(Self::LeftForearm),
            Self::RightUpperArm => Some(Self::Chest),
            Self::RightForearm => Some(Self::RightUpperArm),
            Self::RightHand => Some(Self::RightForearm),
            Self::LeftThigh => Some(Self::Pelvis),
            Self::LeftShin => Some(Self::LeftThigh),
            Self::LeftFoot => Some(Self::LeftShin),
            Self::RightThigh => Some(Self::Pelvis),
            Self::RightShin => Some(Self::RightThigh),
            Self::RightFoot => Some(Self::RightShin),
        }
    }

    pub fn is_leg(self) -> bool {
        matches!(
            self,
            Self::LeftThigh
                | Self::LeftShin
                | Self::LeftFoot
                | Self::RightThigh
                | Self::RightShin
                | Self::RightFoot
        )
    }

    pub fn is_arm(self) -> bool {
        matches!(
            self,
            Self::LeftUpperArm
                | Self::LeftForearm
                | Self::LeftHand
                | Self::RightUpperArm
                | Self::RightForearm
                | Self::RightHand
        )
    }
}

/// Visual/physical shape metadata for a bone (useful for rendering in engines/editors).
#[derive(Debug, Clone, Copy)]
pub struct BoneShapeSpec {
    pub half_extents: Vec3,
    pub mass: f32,
    pub color: [f32; 4],
}

/// World-space transform & size of a single bone for rendering.
#[derive(Debug, Clone, Copy)]
pub struct BoneTransform {
    pub bone: BoneId,
    pub position: Vec3,
    pub rotation: Quat,
    pub half_extents: Vec3,
    pub color: [f32; 4],
}

impl BoneTransform {
    pub fn model_matrix(&self) -> Mat4 {
        if !self.half_extents.is_finite() {
            return Mat4::IDENTITY;
        }
        let size = self.half_extents.abs().min(Vec3::splat(1.0e6)) * 2.0;
        Mat4::from_scale_rotation_translation(
            size,
            normalize_quat_or_identity(self.rotation),
            bounded_world_position(self.position),
        )
    }
}

/// A single active anatomical joint connecting `parent -> child`.
#[derive(Debug, Clone)]
pub struct BoneJoint {
    pub parent: BoneId,
    pub child: BoneId,
    pub handle: ImpulseJointHandle,
    pub stiffness_scale: f32,
    pub max_torque: f32,
}

/// Complete spawned physics skeleton in Rapier3D.
pub struct HumanoidRig {
    pub bodies: [RigidBodyHandle; BoneId::COUNT],
    pub colliders: [ColliderHandle; BoneId::COUNT],
    pub joints: Vec<BoneJoint>,
    pub specs: [BoneShapeSpec; BoneId::COUNT],
    pub total_mass: f32,
}

impl HumanoidRig {
    pub fn body(&self, bone: BoneId) -> RigidBodyHandle {
        self.bodies[bone as usize]
    }

    pub fn collider(&self, bone: BoneId) -> ColliderHandle {
        self.colliders[bone as usize]
    }

    pub fn contains_collider(&self, handle: ColliderHandle) -> bool {
        self.colliders.contains(&handle)
    }

    pub fn bone_for_collider(&self, handle: ColliderHandle) -> Option<BoneId> {
        self.colliders
            .iter()
            .position(|&c| c == handle)
            .map(|i| BoneId::ALL[i])
    }

    pub fn bone_for_body(&self, handle: RigidBodyHandle) -> Option<BoneId> {
        self.bodies
            .iter()
            .position(|&b| b == handle)
            .map(|i| BoneId::ALL[i])
    }

    /// Computes full-body Center of Mass and COM Linear Velocity across all 16 limbs.
    pub fn compute_com(&self, bodies: &RigidBodySet) -> (Vec3, Vec3) {
        let mut weighted_pos = Vec3::ZERO;
        let mut weighted_vel = Vec3::ZERO;
        let mut mass_sum = 0.0f32;
        let mut robust_pos = [0.0f64; 3];
        let mut robust_vel = [0.0f64; 3];
        let mut robust_mass = 0.0f64;

        for &bone in &BoneId::ALL {
            if let Some(rb) = bodies.get(self.body(bone)) {
                let raw_mass = rb.mass();
                let raw_pos = rb.position().translation.vector;
                let raw_vel = rb.linvel();
                if !raw_mass.is_finite() || raw_mass < 0.0
                    || !raw_pos.x.is_finite() || !raw_pos.y.is_finite() || !raw_pos.z.is_finite()
                    || !raw_vel.x.is_finite() || !raw_vel.y.is_finite() || !raw_vel.z.is_finite()
                {
                    continue;
                }
                let m = raw_mass.max(0.01);
                let p = na_vec_to_glam(rb.position().translation.vector);
                let v = na_vec_to_glam(*rb.linvel());
                weighted_pos += p * m;
                weighted_vel += v * m;
                mass_sum += m;

                let robust_m = f64::from(m);
                robust_mass += robust_m;
                for axis in 0..3 {
                    robust_pos[axis] += f64::from(p[axis]) * robust_m;
                    robust_vel[axis] += f64::from(v[axis]) * robust_m;
                }
            }
        }

        if mass_sum.is_finite() && mass_sum > 0.0
            && weighted_pos.is_finite() && weighted_vel.is_finite()
        {
            return (weighted_pos / mass_sum, weighted_vel / mass_sum);
        }

        if !robust_mass.is_finite() || robust_mass <= 0.0 {
            return (Vec3::ZERO, Vec3::ZERO);
        }
        let bounded_component = |value: f64| {
            if value.is_finite() {
                value.clamp(-1.0e6, 1.0e6) as f32
            } else {
                0.0
            }
        };
        (
            Vec3::new(
                bounded_component(robust_pos[0] / robust_mass),
                bounded_component(robust_pos[1] / robust_mass),
                bounded_component(robust_pos[2] / robust_mass),
            ),
            Vec3::new(
                bounded_component(robust_vel[0] / robust_mass),
                bounded_component(robust_vel[1] / robust_mass),
                bounded_component(robust_vel[2] / robust_mass),
            ),
        )
    }

    /// Exports world transforms for all 16 bones (for rendering or skinning).
    pub fn bone_transforms(&self, bodies: &RigidBodySet) -> [BoneTransform; BoneId::COUNT] {
        let mut out = [BoneTransform {
            bone: BoneId::Pelvis,
            position: Vec3::ZERO,
            rotation: Quat::IDENTITY,
            half_extents: Vec3::splat(0.1),
            color: [0.8, 0.8, 0.8, 1.0],
        }; BoneId::COUNT];

        for &bone in &BoneId::ALL {
            let idx = bone as usize;
            out[idx].bone = bone;
            let spec = self.specs[idx];
            let half_extents = if spec.half_extents.is_finite() {
                spec.half_extents.abs().clamp(Vec3::splat(0.001), Vec3::splat(1.0e6))
            } else {
                Vec3::splat(0.1)
            };
            let color = spec.color.map(|channel| {
                if channel.is_finite() { channel } else { 0.8 }
            });
            if let Some(rb) = bodies.get(self.bodies[idx]) {
                let iso = rb.position();
                let position = na_vec_to_glam(iso.translation.vector);
                let rotation = na_rot_to_glam(*rb.rotation());
                if !position.is_finite() || !rotation.is_finite() {
                    continue;
                }
                out[idx] = BoneTransform {
                    bone,
                    position,
                    rotation,
                    half_extents,
                    color,
                };
            }
        }
        out
    }

    /// Removes all rigid bodies, colliders, and joints belonging to this character.
    pub fn despawn(
        &self,
        bodies: &mut RigidBodySet,
        islands: &mut IslandManager,
        colliders: &mut ColliderSet,
        impulse_joints: &mut ImpulseJointSet,
        multibody_joints: &mut MultibodyJointSet,
    ) {
        for j in &self.joints {
            if impulse_joints.get(j.handle).is_some() {
                impulse_joints.remove(j.handle, true);
            }
        }
        for &rb in &self.bodies {
            if bodies.get(rb).is_some() {
                bodies.remove(rb, islands, colliders, impulse_joints, multibody_joints, true);
            }
        }
    }
}

pub fn glam_to_na_vec(v: Vec3) -> Vector<Real> {
    let v = if v.is_finite() { v } else { Vec3::ZERO };
    vector![v.x, v.y, v.z]
}

pub fn na_vec_to_glam(v: Vector<Real>) -> Vec3 {
    let v = Vec3::new(v.x, v.y, v.z);
    if v.is_finite() { v } else { Vec3::ZERO }
}

pub fn na_point_to_glam(p: Point<Real>) -> Vec3 {
    let p = Vec3::new(p.x, p.y, p.z);
    if p.is_finite() { p } else { Vec3::ZERO }
}

pub fn glam_to_na_rot(q: Quat) -> Rotation<Real> {
    let q = normalize_quat_or_identity(q);
    Rotation::from_quaternion(na::Quaternion::new(q.w, q.x, q.y, q.z))
}

pub fn na_rot_to_glam(r: Rotation<Real>) -> Quat {
    let q = r.into_inner();
    normalize_quat_or_identity(Quat::from_xyzw(q.i, q.j, q.k, q.w))
}

pub fn glam_to_iso(pos: Vec3, rot: Quat) -> Isometry<Real> {
    let pos = bounded_world_position(pos);
    Isometry::from_parts(na::Translation3::new(pos.x, pos.y, pos.z), glam_to_na_rot(rot))
}

fn bounded_world_position(pos: Vec3) -> Vec3 {
    if !pos.is_finite() {
        return Vec3::ZERO;
    }
    let scale = pos.abs().max_element();
    if scale > 1.0e6 {
        pos * (1.0e6 / scale)
    } else {
        pos
    }
}

fn normalize_quat_or_identity(q: Quat) -> Quat {
    if !q.is_finite() {
        return Quat::IDENTITY;
    }
    let length_squared = q.length_squared();
    if length_squared.is_finite() && length_squared > f32::MIN_POSITIVE {
        return q.normalize();
    }
    let scale = q
        .to_array()
        .into_iter()
        .map(f32::abs)
        .fold(0.0f32, f32::max);
    if scale <= f32::MIN_POSITIVE {
        return Quat::IDENTITY;
    }
    let scaled = q / scale;
    let length = scaled.length();
    if length.is_finite() && length > f32::MIN_POSITIVE {
        scaled / length
    } else {
        Quat::IDENTITY
    }
}

/// Spawns a 1.78m tall 16-bone / 15-joint anatomical humanoid at `feet_origin` facing `+Z` rotated by `yaw_rad`.
pub fn spawn_humanoid_rig(
    feet_origin: Vec3,
    yaw_rad: f32,
    bodies: &mut RigidBodySet,
    colliders: &mut ColliderSet,
    joints: &mut ImpulseJointSet,
) -> HumanoidRig {
    let feet_origin = bounded_world_position(feet_origin);
    let yaw_rad = if yaw_rad.is_finite() {
        yaw_rad.rem_euclid(std::f32::consts::TAU)
    } else {
        0.0
    };
    let yaw_rot = Quat::from_rotation_y(yaw_rad);
    let to_world = |local_pos: Vec3| -> Vec3 { feet_origin + yaw_rot * local_pos };

    // Rest-pose local bone centers (feet resting cleanly at y = 0, facing +Z)
    let rest_centers: [Vec3; BoneId::COUNT] = [
        Vec3::new(0.0, 0.92, 0.0),    // Pelvis
        Vec3::new(0.0, 1.11, 0.0),    // Spine
        Vec3::new(0.0, 1.33, 0.0),    // Chest
        Vec3::new(0.0, 1.62, 0.0),    // Head
        Vec3::new(-0.32, 1.40, 0.0),  // LeftUpperArm
        Vec3::new(-0.58, 1.40, 0.0),  // LeftForearm
        Vec3::new(-0.78, 1.40, 0.0),  // LeftHand
        Vec3::new(0.32, 1.40, 0.0),   // RightUpperArm
        Vec3::new(0.58, 1.40, 0.0),   // RightForearm
        Vec3::new(0.78, 1.40, 0.0),   // RightHand
        Vec3::new(-0.10, 0.66, 0.0),  // LeftThigh
        Vec3::new(-0.10, 0.28, 0.0),  // LeftShin
        Vec3::new(-0.10, 0.045, 0.04),// LeftFoot
        Vec3::new(0.10, 0.66, 0.0),   // RightThigh
        Vec3::new(0.10, 0.28, 0.0),   // RightShin
        Vec3::new(0.10, 0.045, 0.04), // RightFoot
    ];

    let specs: [BoneShapeSpec; BoneId::COUNT] = [
        BoneShapeSpec { half_extents: Vec3::new(0.13, 0.08, 0.09), mass: 14.0, color: [0.22, 0.28, 0.42, 1.0] }, // Pelvis
        BoneShapeSpec { half_extents: Vec3::new(0.12, 0.09, 0.08), mass: 11.0, color: [0.26, 0.42, 0.62, 1.0] }, // Spine
        BoneShapeSpec { half_extents: Vec3::new(0.15, 0.12, 0.10), mass: 16.0, color: [0.24, 0.48, 0.72, 1.0] }, // Chest
        BoneShapeSpec { half_extents: Vec3::new(0.095, 0.11, 0.10), mass: 5.0,  color: [0.88, 0.74, 0.64, 1.0] }, // Head
        BoneShapeSpec { half_extents: Vec3::new(0.13, 0.045, 0.045), mass: 2.3, color: [0.24, 0.48, 0.72, 1.0] }, // L UpperArm
        BoneShapeSpec { half_extents: Vec3::new(0.12, 0.038, 0.038), mass: 1.5, color: [0.86, 0.72, 0.62, 1.0] }, // L Forearm
        BoneShapeSpec { half_extents: Vec3::new(0.06, 0.035, 0.045), mass: 0.6, color: [0.88, 0.74, 0.64, 1.0] }, // L Hand
        BoneShapeSpec { half_extents: Vec3::new(0.13, 0.045, 0.045), mass: 2.3, color: [0.24, 0.48, 0.72, 1.0] }, // R UpperArm
        BoneShapeSpec { half_extents: Vec3::new(0.12, 0.038, 0.038), mass: 1.5, color: [0.86, 0.72, 0.62, 1.0] }, // R Forearm
        BoneShapeSpec { half_extents: Vec3::new(0.06, 0.035, 0.045), mass: 0.6, color: [0.88, 0.74, 0.64, 1.0] }, // R Hand
        BoneShapeSpec { half_extents: Vec3::new(0.065, 0.18, 0.065), mass: 7.5, color: [0.20, 0.24, 0.34, 1.0] }, // L Thigh
        BoneShapeSpec { half_extents: Vec3::new(0.052, 0.18, 0.052), mass: 4.2, color: [0.20, 0.24, 0.34, 1.0] }, // L Shin
        BoneShapeSpec { half_extents: Vec3::new(0.052, 0.042, 0.11), mass: 1.3, color: [0.14, 0.14, 0.16, 1.0] }, // L Foot
        BoneShapeSpec { half_extents: Vec3::new(0.065, 0.18, 0.065), mass: 7.5, color: [0.20, 0.24, 0.34, 1.0] }, // R Thigh
        BoneShapeSpec { half_extents: Vec3::new(0.052, 0.18, 0.052), mass: 4.2, color: [0.20, 0.24, 0.34, 1.0] }, // R Shin
        BoneShapeSpec { half_extents: Vec3::new(0.052, 0.042, 0.11), mass: 1.3, color: [0.14, 0.14, 0.16, 1.0] }, // R Foot
    ];

    // Collision group: GROUP_2 for character limbs, interacting with everything EXCEPT GROUP_2
    // (jointed adjacent parts never clip; ground/props/cars use GROUP_1).
    let limb_groups = InteractionGroups::new(Group::GROUP_2, !Group::GROUP_2);

    let mut body_handles = [RigidBodyHandle::invalid(); BoneId::COUNT];
    let mut col_handles = [ColliderHandle::invalid(); BoneId::COUNT];
    let mut total_mass = 0.0f32;

    for &bone in &BoneId::ALL {
        let idx = bone as usize;
        let spec = specs[idx];
        total_mass += spec.mass;

        let rb = RigidBodyBuilder::dynamic()
            .position(glam_to_iso(to_world(rest_centers[idx]), yaw_rot))
            .linear_damping(0.25)
            .angular_damping(0.5)
            .can_sleep(false)
            .build();
        let rb_handle = bodies.insert(rb);

        let he = spec.half_extents;
        let friction = if matches!(bone, BoneId::LeftFoot | BoneId::RightFoot) {
            1.25
        } else {
            0.7
        };

        let col = if bone.is_arm() && !matches!(bone, BoneId::LeftHand | BoneId::RightHand) {
            let r = he.y.min(he.z);
            let hh = (he.x - r).max(0.02);
            ColliderBuilder::capsule_x(hh, r)
        } else if matches!(
            bone,
            BoneId::LeftThigh | BoneId::LeftShin | BoneId::RightThigh | BoneId::RightShin
        ) {
            let r = he.x.min(he.z);
            let hh = (he.y - r).max(0.02);
            ColliderBuilder::capsule_y(hh, r)
        } else {
            ColliderBuilder::cuboid(he.x, he.y, he.z)
        }
        .mass(spec.mass)
        .friction(friction)
        .restitution(0.05)
        .collision_groups(limb_groups)
        .build();

        let col_handle = colliders.insert_with_parent(col, rb_handle, bodies);
        body_handles[idx] = rb_handle;
        col_handles[idx] = col_handle;
    }

    // Anatomical joints (anchor_world in local rest pose, limits [x, y, z] radians, stiffness_scale, max_torque)
    struct JointDef {
        parent: BoneId,
        child: BoneId,
        anchor_local: Vec3,
        limits: [[f32; 2]; 3],
        stiffness_scale: f32,
        max_torque: f32,
    }

    let joint_defs = [
        JointDef {
            parent: BoneId::Pelvis,
            child: BoneId::Spine,
            anchor_local: Vec3::new(0.0, 1.01, 0.0),
            limits: [[-0.55, 0.75], [-0.45, 0.45], [-0.45, 0.45]],
            stiffness_scale: 2.8,
            max_torque: 440.0,
        },
        JointDef {
            parent: BoneId::Spine,
            child: BoneId::Chest,
            anchor_local: Vec3::new(0.0, 1.21, 0.0),
            limits: [[-0.50, 0.65], [-0.45, 0.45], [-0.40, 0.40]],
            stiffness_scale: 2.6,
            max_torque: 400.0,
        },
        JointDef {
            parent: BoneId::Chest,
            child: BoneId::Head,
            anchor_local: Vec3::new(0.0, 1.49, 0.0),
            limits: [[-0.65, 0.65], [-0.95, 0.95], [-0.55, 0.55]],
            stiffness_scale: 2.0,
            max_torque: 140.0,
        },
        // Left Arm
        JointDef {
            parent: BoneId::Chest,
            child: BoneId::LeftUpperArm,
            anchor_local: Vec3::new(-0.18, 1.40, 0.0),
            limits: [[-1.6, 1.6], [-1.7, 1.7], [-2.2, 1.5]],
            stiffness_scale: 1.5,
            max_torque: 140.0,
        },
        JointDef {
            parent: BoneId::LeftUpperArm,
            child: BoneId::LeftForearm,
            anchor_local: Vec3::new(-0.45, 1.40, 0.0),
            limits: [[-0.2, 0.2], [-0.05, 2.35], [-0.2, 0.2]],
            stiffness_scale: 1.3,
            max_torque: 95.0,
        },
        JointDef {
            parent: BoneId::LeftForearm,
            child: BoneId::LeftHand,
            anchor_local: Vec3::new(-0.71, 1.40, 0.0),
            limits: [[-0.7, 0.7], [-0.8, 0.8], [-0.8, 0.8]],
            stiffness_scale: 0.9,
            max_torque: 45.0,
        },
        // Right Arm
        JointDef {
            parent: BoneId::Chest,
            child: BoneId::RightUpperArm,
            anchor_local: Vec3::new(0.18, 1.40, 0.0),
            limits: [[-1.6, 1.6], [-1.7, 1.7], [-1.5, 2.2]],
            stiffness_scale: 1.5,
            max_torque: 140.0,
        },
        JointDef {
            parent: BoneId::RightUpperArm,
            child: BoneId::RightForearm,
            anchor_local: Vec3::new(0.45, 1.40, 0.0),
            limits: [[-0.2, 0.2], [-2.35, 0.05], [-0.2, 0.2]],
            stiffness_scale: 1.3,
            max_torque: 95.0,
        },
        JointDef {
            parent: BoneId::RightForearm,
            child: BoneId::RightHand,
            anchor_local: Vec3::new(0.71, 1.40, 0.0),
            limits: [[-0.7, 0.7], [-0.8, 0.8], [-0.8, 0.8]],
            stiffness_scale: 0.9,
            max_torque: 45.0,
        },
        // Left Leg
        JointDef {
            parent: BoneId::Pelvis,
            child: BoneId::LeftThigh,
            anchor_local: Vec3::new(-0.10, 0.86, 0.0),
            limits: [[-1.8, 1.1], [-0.6, 0.6], [-0.55, 0.75]],
            stiffness_scale: 2.8,
            max_torque: 550.0,
        },
        JointDef {
            parent: BoneId::LeftThigh,
            child: BoneId::LeftShin,
            anchor_local: Vec3::new(-0.10, 0.47, 0.0),
            limits: [[-0.05, 2.35], [-0.15, 0.15], [-0.15, 0.15]],
            stiffness_scale: 2.8,
            max_torque: 520.0,
        },
        JointDef {
            parent: BoneId::LeftShin,
            child: BoneId::LeftFoot,
            anchor_local: Vec3::new(-0.10, 0.09, 0.0),
            limits: [[-0.75, 0.75], [-0.35, 0.35], [-0.45, 0.45]],
            stiffness_scale: 2.2,
            max_torque: 260.0,
        },
        // Right Leg
        JointDef {
            parent: BoneId::Pelvis,
            child: BoneId::RightThigh,
            anchor_local: Vec3::new(0.10, 0.86, 0.0),
            limits: [[-1.8, 1.1], [-0.6, 0.6], [-0.75, 0.55]],
            stiffness_scale: 2.8,
            max_torque: 550.0,
        },
        JointDef {
            parent: BoneId::RightThigh,
            child: BoneId::RightShin,
            anchor_local: Vec3::new(0.10, 0.47, 0.0),
            limits: [[-0.05, 2.35], [-0.15, 0.15], [-0.15, 0.15]],
            stiffness_scale: 2.8,
            max_torque: 520.0,
        },
        JointDef {
            parent: BoneId::RightShin,
            child: BoneId::RightFoot,
            anchor_local: Vec3::new(0.10, 0.09, 0.0),
            limits: [[-0.75, 0.75], [-0.35, 0.35], [-0.45, 0.45]],
            stiffness_scale: 2.2,
            max_torque: 260.0,
        },
    ];

    let mut bone_joints = Vec::with_capacity(joint_defs.len());
    for def in joint_defs {
        let p_offset = def.anchor_local - rest_centers[def.parent as usize];
        let c_offset = def.anchor_local - rest_centers[def.child as usize];

        let mut joint = GenericJoint::new(JointAxesMask::LOCKED_SPHERICAL_AXES);
        joint.set_contacts_enabled(false);
        joint.set_local_anchor1(point![p_offset.x, p_offset.y, p_offset.z]);
        joint.set_local_anchor2(point![c_offset.x, c_offset.y, c_offset.z]);
        joint.set_limits(JointAxis::AngX, def.limits[0]);
        joint.set_limits(JointAxis::AngY, def.limits[1]);
        joint.set_limits(JointAxis::AngZ, def.limits[2]);

        let handle = joints.insert(
            body_handles[def.parent as usize],
            body_handles[def.child as usize],
            joint,
            true,
        );
        bone_joints.push(BoneJoint {
            parent: def.parent,
            child: def.child,
            handle,
            stiffness_scale: def.stiffness_scale,
            max_torque: def.max_torque,
        });
    }

    HumanoidRig {
        bodies: body_handles,
        colliders: col_handles,
        joints: bone_joints,
        specs,
        total_mass,
    }
}
