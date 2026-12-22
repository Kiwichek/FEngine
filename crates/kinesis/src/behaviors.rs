use glam::{EulerRot, Quat, Vec3};
use rapier3d::prelude::*;
use serde::{Deserialize, Serialize};

use crate::pd::{
    apply_joint_pd_servo, apply_world_upright_torque, solve_two_bone_arm_ik,
    solve_two_bone_arm_ik_projected,
};
use crate::rig::{
    glam_to_iso, glam_to_na_vec, na_point_to_glam, na_rot_to_glam, na_vec_to_glam, BoneId,
    HumanoidRig,
};

const MAX_HIT_REACTIONS: usize = 128;
const MAX_CONTROLLER_DT: f32 = 1.0 / 15.0;
const MAX_BODY_POSITION: f32 = 1.0e6;
const MAX_BODY_LINEAR_SPEED: f32 = 1.0e4;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum BehaviorPreset {
    Normal,
    Drunk,
    Aggressive,
    Injured,
    Limp,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum BehaviorState {
    BalancedStanding,
    Staggering,
    AirborneBrace,
    Grabbing,
    GroundedWrithe,
    GettingUp,
    Limp,
}

impl BehaviorState {
    pub fn label(self) -> &'static str {
        match self {
            Self::BalancedStanding => "Balanced Standing",
            Self::Staggering => "Staggering / Stepping",
            Self::AirborneBrace => "Airborne / Brace for Impact",
            Self::Grabbing => "Grabbing / Hanging",
            Self::GroundedWrithe => "Grounded / Curl & Writhe",
            Self::GettingUp => "Procedural Get-Up",
            Self::Limp => "Limp Ragdoll",
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct KinesisConfig {
    pub preset: BehaviorPreset,
    pub muscle_strength: f32,
    pub balance_strength: f32,
    pub natural_frequency: f32,
    pub damping_ratio: f32,
    pub step_threshold: f32,
    pub grab_enabled: bool,
    pub grab_radius: f32,
    pub grab_max_hold_secs: f32,
    pub auto_get_up: bool,
    pub get_up_delay: f32,
    pub drunk_sway_intensity: f32,
}

impl Default for KinesisConfig {
    fn default() -> Self {
        Self {
            preset: BehaviorPreset::Normal,
            muscle_strength: 1.0,
            balance_strength: 1.0,
            natural_frequency: 13.5,
            damping_ratio: 0.88,
            step_threshold: 0.16,
            grab_enabled: true,
            grab_radius: 0.85,
            grab_max_hold_secs: 2.2,
            auto_get_up: true,
            get_up_delay: 1.65,
            drunk_sway_intensity: 0.0,
        }
    }
}

fn bounded_config(value: f32, fallback: f32, min: f32, max: f32) -> f32 {
    if value.is_finite() {
        value.clamp(min, max)
    } else {
        fallback
    }
}

fn clamp_vec_length(value: Vec3, max_length: f32) -> Vec3 {
    if !value.is_finite() || !max_length.is_finite() || max_length <= 0.0 {
        return Vec3::ZERO;
    }
    let scale = value.abs().max_element();
    if scale <= max_length {
        let length = value.length();
        if length.is_finite() && length > max_length {
            value * (max_length / length)
        } else {
            value
        }
    } else {
        let scaled = value / scale;
        let length = scaled.length();
        if length.is_finite() && length > 0.0 {
            scaled * (max_length / length)
        } else {
            Vec3::ZERO
        }
    }
}

impl KinesisConfig {
    fn sanitize(&mut self) {
        let defaults = Self::default();
        self.muscle_strength =
            bounded_config(self.muscle_strength, defaults.muscle_strength, 0.0, 2.5);
        self.balance_strength =
            bounded_config(self.balance_strength, defaults.balance_strength, 0.0, 2.0);
        self.natural_frequency = bounded_config(
            self.natural_frequency,
            defaults.natural_frequency,
            0.0,
            40.0,
        );
        self.damping_ratio = bounded_config(self.damping_ratio, defaults.damping_ratio, 0.0, 3.0);
        self.step_threshold =
            bounded_config(self.step_threshold, defaults.step_threshold, 0.0, 2.0);
        self.grab_radius = bounded_config(self.grab_radius, defaults.grab_radius, 0.0, 5.0);
        self.grab_max_hold_secs = bounded_config(
            self.grab_max_hold_secs,
            defaults.grab_max_hold_secs,
            0.0,
            60.0,
        );
        self.get_up_delay = bounded_config(self.get_up_delay, defaults.get_up_delay, 0.0, 120.0);
        self.drunk_sway_intensity = bounded_config(
            self.drunk_sway_intensity,
            defaults.drunk_sway_intensity,
            0.0,
            3.0,
        );
    }

    pub fn apply_preset(&mut self, preset: BehaviorPreset) {
        self.preset = preset;
        match preset {
            BehaviorPreset::Normal => {
                self.muscle_strength = 1.0;
                self.balance_strength = 1.0;
                self.drunk_sway_intensity = 0.0;
                self.step_threshold = 0.16;
            }
            BehaviorPreset::Drunk => {
                self.muscle_strength = 0.72;
                self.balance_strength = 0.62;
                self.drunk_sway_intensity = 1.0;
                self.step_threshold = 0.11;
            }
            BehaviorPreset::Aggressive => {
                self.muscle_strength = 1.25;
                self.balance_strength = 1.3;
                self.drunk_sway_intensity = 0.0;
                self.step_threshold = 0.20;
            }
            BehaviorPreset::Injured => {
                self.muscle_strength = 0.55;
                self.balance_strength = 0.50;
                self.drunk_sway_intensity = 0.25;
                self.step_threshold = 0.12;
            }
            BehaviorPreset::Limp => {
                self.muscle_strength = 0.0;
                self.balance_strength = 0.0;
                self.drunk_sway_intensity = 0.0;
            }
        }
    }
}

#[derive(Debug, Clone)]
pub struct HitReactionEvent {
    pub bone: BoneId,
    pub world_dir: Vec3,
    pub intensity: f32,
    pub remaining_secs: f32,
    pub hit_local_offset: Vec3,
}

#[derive(Debug, Clone, Default)]
pub struct KinesisDebugInfo {
    pub state: Option<BehaviorState>,
    pub com: Vec3,
    pub com_vel: Vec3,
    pub capture_point: Vec3,
    pub support_center: Vec3,
    pub left_grounded: bool,
    pub right_grounded: bool,
    pub predicted_impact: Option<Vec3>,
    pub grab_targets: [Option<Vec3>; 2],
}

struct GrabConstraint {
    joint_handle: ImpulseJointHandle,
    collider: ColliderHandle,
    held_secs: f32,
    load_ratio: f32,
    strain: f32,
    previous_dt: f32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum StepSide {
    Left,
    Right,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum GetUpPhase {
    SideProp { left: bool },
    RollToProne,
    HandsAndKnees,
    HalfKneelPlant,
    DriveToStand,
}

struct StepState {
    active_side: StepSide,
    phase: f32,
    stepping: bool,
    step_dir_local: Vec3,
}

impl Default for StepState {
    fn default() -> Self {
        Self {
            active_side: StepSide::Left,
            phase: 0.0,
            stepping: false,
            step_dir_local: Vec3::Z,
        }
    }
}

#[derive(Clone, Copy)]
struct SupportContact {
    collider: ColliderHandle,
    point: Point<Real>,
    normal: Vec3,
}

impl SupportContact {
    fn can_plant_foot(
        self,
        foot: &RigidBody,
        sole: &Collider,
        bodies: &RigidBodySet,
        colliders: &ColliderSet,
    ) -> bool {
        let Some(surface) = colliders.get(self.collider) else {
            return false;
        };
        let ground_velocity = surface
            .parent()
            .and_then(|h| bodies.get(h))
            .map_or(Vector::zeros(), |body| body.velocity_at_point(&self.point));
        let relative = na_vec_to_glam(foot.velocity_at_point(&self.point) - ground_velocity);
        let sliding = relative - self.normal * relative.dot(self.normal);
        let traction = surface.friction().min(sole.friction()).clamp(0.0, 1.0);
        let slip_speed = 0.40 + 1.20 * traction;
        sliding.length_squared() < slip_speed * slip_speed
    }
}

#[derive(Clone, Copy)]
struct PalmAnchor {
    collider: ColliderHandle,
    local_point: Point<Real>,
}

struct EnvironmentSense {
    com: Vec3,
    com_vel: Vec3,
    support_relative_com_vel: Vec3,
    capture_point: Vec3,
    support_center: Vec3,
    support_velocity: Vec3,
    left_grounded: bool,
    right_grounded: bool,
    foot_contacts: [Option<SupportContact>; 2],
    palm_contacts: [Option<SupportContact>; 2],
    forearm_contact: Option<SupportContact>,
    pelvis_pos: Vec3,
    pelvis_rot: Quat,
    pelvis_up_dot: f32,
    pelvis_ground_dist: f32,
    standing_clearance: bool,
    predicted_impact: Option<Vec3>,
}

fn empty_environment_sense(
    com: Vec3,
    com_vel: Vec3,
    pelvis_pos: Vec3,
    pelvis_rot: Quat,
) -> EnvironmentSense {
    EnvironmentSense {
        com,
        com_vel,
        support_relative_com_vel: com_vel,
        capture_point: com,
        support_center: pelvis_pos,
        support_velocity: Vec3::ZERO,
        left_grounded: false,
        right_grounded: false,
        foot_contacts: [None; 2],
        palm_contacts: [None; 2],
        forearm_contact: None,
        pelvis_pos,
        pelvis_rot,
        pelvis_up_dot: (pelvis_rot * Vec3::Y).y,
        pelvis_ground_dist: 25.0,
        standing_clearance: false,
        predicted_impact: None,
    }
}

/// Complete Kinesis active ragdoll controller for one character.
pub struct KinesisCharacter {
    pub rig: HumanoidRig,
    pub config: KinesisConfig,
    pub state: BehaviorState,
    spawn_origin: Vec3,
    pub facing_yaw: f32,
    pub time: f32,
    step: StepState,
    hit_reactions: Vec<HitReactionEvent>,
    bone_injury_timer: [f32; BoneId::COUNT],
    ground_still_timer: f32,
    knockdown_time: f32,
    previous_vertical_speed: f32,
    feet_were_supported: bool,
    landing_compression: f32,
    stance_settle: f32,
    get_up_timer: f32,
    get_up_phase: GetUpPhase,
    get_up_phase_time: f32,
    get_up_lead_left: bool,
    get_up_stand: f32,
    palm_load_time: f32,
    transfer_time: f32,
    kneeling_height: f32,
    unstable_foot_time: f32,
    palm_anchors: [Option<PalmAnchor>; 2],
    grab_cooldown: f32,
    released_rail: Option<ColliderHandle>,
    left_grab: Option<GrabConstraint>,
    right_grab: Option<GrabConstraint>,
    pub debug: KinesisDebugInfo,
}

impl KinesisCharacter {
    fn safe_rig_mass(&self) -> f32 {
        bounded_config(self.rig.total_mass, 80.8, 1.0, 10_000.0)
    }

    pub fn spawn(
        feet_origin: Vec3,
        facing_yaw: f32,
        config: KinesisConfig,
        bodies: &mut RigidBodySet,
        colliders: &mut ColliderSet,
        joints: &mut ImpulseJointSet,
    ) -> Self {
        let mut config = config;
        config.sanitize();
        let facing_yaw = if facing_yaw.is_finite() {
            facing_yaw.rem_euclid(std::f32::consts::TAU)
        } else {
            0.0
        };
        let spawn_origin = if feet_origin.is_finite() {
            let scale = feet_origin.abs().max_element();
            if scale > 1.0e6 {
                feet_origin * (1.0e6 / scale)
            } else {
                feet_origin
            }
        } else {
            Vec3::ZERO
        };
        let rig =
            crate::rig::spawn_humanoid_rig(feet_origin, facing_yaw, bodies, colliders, joints);
        let initial_state =
            if config.preset == BehaviorPreset::Limp || config.muscle_strength <= 0.05 {
                BehaviorState::Limp
            } else {
                BehaviorState::BalancedStanding
            };
        Self {
            rig,
            config,
            state: initial_state,
            spawn_origin,
            facing_yaw,
            time: 0.0,
            step: StepState::default(),
            hit_reactions: Vec::new(),
            bone_injury_timer: [0.0; BoneId::COUNT],
            ground_still_timer: 0.0,
            knockdown_time: 0.0,
            previous_vertical_speed: 0.0,
            feet_were_supported: false,
            landing_compression: 0.0,
            stance_settle: 0.0,
            get_up_timer: 0.0,
            get_up_phase: GetUpPhase::RollToProne,
            get_up_phase_time: 0.0,
            get_up_lead_left: true,
            get_up_stand: 0.0,
            palm_load_time: 0.0,
            transfer_time: 0.0,
            kneeling_height: 0.0,
            unstable_foot_time: 0.0,
            palm_anchors: [None; 2],
            grab_cooldown: 0.0,
            released_rail: None,
            left_grab: None,
            right_grab: None,
            debug: KinesisDebugInfo::default(),
        }
    }

    /// Triggers a localized GTA IV-style directional bullet / hit reaction on `bone`.
    pub fn apply_hit_impulse(
        &mut self,
        bone: BoneId,
        impulse: Vec3,
        hit_world_point: Vec3,
        bodies: &mut RigidBodySet,
    ) {
        if !impulse.is_finite() {
            return;
        }
        let impulse = clamp_vec_length(impulse, 250.0);
        if bodies.get(self.rig.body(bone)).is_none() {
            return;
        }
        self.react_to_impulse(bone, impulse, hit_world_point, bodies);
        // A localized impact can buckle the stance before a recovery step lands.
        let threshold = if bone.is_leg() {
            0.44
        } else if bone.is_arm() {
            0.88
        } else {
            0.64
        };
        let severity = impulse.length() / (self.safe_rig_mass() * threshold);
        if severity >= 1.0 {
            self.knockdown_time = self.knockdown_time.max((0.8 * severity).min(1.8));
        }
    }

    fn react_to_impulse(
        &mut self,
        bone: BoneId,
        impulse: Vec3,
        hit_world_point: Vec3,
        bodies: &mut RigidBodySet,
    ) {
        if !impulse.is_finite() {
            return;
        }
        let handle = self.rig.body(bone);
        let mut local_offset = Vec3::ZERO;
        if let Some(rb) = bodies.get_mut(handle) {
            let pos = na_vec_to_glam(rb.position().translation.vector);
            local_offset = if hit_world_point.is_finite() {
                clamp_vec_length(hit_world_point - pos, 5.0)
            } else {
                Vec3::ZERO
            };
            let hit_world_point = pos + local_offset;
            rb.apply_impulse_at_point(
                glam_to_na_vec(impulse),
                point![hit_world_point.x, hit_world_point.y, hit_world_point.z],
                true,
            );
        }

        let mag = impulse.length();
        let intensity = (mag / 18.0).clamp(0.25, 1.5);
        if self.hit_reactions.len() >= MAX_HIT_REACTIONS {
            self.hit_reactions.remove(0);
        }
        self.hit_reactions.push(HitReactionEvent {
            bone,
            world_dir: impulse.normalize_or_zero(),
            intensity,
            remaining_secs: 0.85,
            hit_local_offset: local_offset,
        });

        // Temporary neuromuscular weakening on hit limb (e.g. knee buckle on leg shot)
        self.bone_injury_timer[bone as usize] = 0.9;
        if let Some(parent) = bone.parent() {
            self.bone_injury_timer[parent as usize] = 0.55;
        }
    }

    /// Shoves the character horizontally in the chest/pelvis (tests stagger & recovery stepping).
    pub fn apply_shove(&mut self, dir: Vec3, strength: f32, bodies: &mut RigidBodySet) {
        if !dir.is_finite() || !strength.is_finite() {
            return;
        }
        let dir = clamp_vec_length(dir, 1.0);
        let strength = strength.clamp(-250.0, 250.0);
        if strength.abs() > self.safe_rig_mass() * 1.6 {
            self.knockdown_time = self.knockdown_time.max(1.0);
        }
        let d = clamp_vec_length(Vec3::new(dir.x, 0.12, dir.z), 1.0);
        for (bone, weight) in [(BoneId::Chest, 0.55), (BoneId::Pelvis, 0.45)] {
            if let Some(rb) = bodies.get(self.rig.body(bone)) {
                let p = na_vec_to_glam(rb.position().translation.vector);
                self.react_to_impulse(bone, d * (strength * weight), p, bodies);
            }
        }
    }

    /// Simulates a GTA IV car impact: leg sweep + upward hood-toss impulse + brief stun.
    pub fn trigger_car_hit(&mut self, car_dir: Vec3, speed: f32, bodies: &mut RigidBodySet) {
        if !car_dir.is_finite() || !speed.is_finite() || speed <= 0.0 {
            return;
        }
        let speed = speed.min(100.0);
        let fwd = clamp_vec_length(Vec3::new(car_dir.x, 0.0, car_dir.z), 1.0);
        let leg_imp = (fwd * 1.1 + Vec3::Y * 0.55) * (speed * 9.0);
        let pelvis_imp = (fwd * 0.8 + Vec3::Y * 0.75) * (speed * 14.0);

        for bone in [BoneId::LeftThigh, BoneId::RightThigh, BoneId::Pelvis] {
            if let Some(rb) = bodies.get(self.rig.body(bone)) {
                let p = na_vec_to_glam(rb.position().translation.vector);
                let imp = if bone == BoneId::Pelvis {
                    pelvis_imp
                } else {
                    leg_imp
                };
                self.apply_hit_impulse(bone, imp, p, bodies);
            }
        }
        self.bone_injury_timer[BoneId::Pelvis as usize] = 1.5;
        self.bone_injury_timer[BoneId::LeftThigh as usize] = 1.6;
        self.bone_injury_timer[BoneId::RightThigh as usize] = 1.6;
        self.bone_injury_timer[BoneId::LeftShin as usize] = 1.6;
        self.bone_injury_timer[BoneId::RightShin as usize] = 1.6;
        self.state = BehaviorState::AirborneBrace;
    }

    pub fn release_grabs(&mut self, joints: &mut ImpulseJointSet) {
        if let Some(g) = self.left_grab.take() {
            if joints.get(g.joint_handle).is_some() {
                joints.remove(g.joint_handle, true);
            }
        }
        if let Some(g) = self.right_grab.take() {
            if joints.get(g.joint_handle).is_some() {
                joints.remove(g.joint_handle, true);
            }
        }
        self.grab_cooldown = 0.6;
        self.released_rail = None;
        self.debug.grab_targets = [None, None];
        if self.state == BehaviorState::Grabbing {
            self.state = BehaviorState::Staggering;
        }
        self.debug.state = Some(self.state);
    }

    pub fn force_get_up(&mut self) {
        if !matches!(self.state, BehaviorState::Limp | BehaviorState::GettingUp) {
            self.state = BehaviorState::GettingUp;
            self.get_up_timer = 0.0;
            self.get_up_phase = GetUpPhase::RollToProne;
            self.get_up_phase_time = 0.0;
            self.get_up_stand = 0.0;
        }
    }

    fn begin_get_up(&mut self, sense: &EnvironmentSense, bodies: &RigidBodySet) {
        let chest_rot = bodies
            .get(self.rig.body(BoneId::Chest))
            .map(|rb| na_rot_to_glam(*rb.rotation()))
            .unwrap_or(sense.pelvis_rot);
        let pelvis_fwd_y = (sense.pelvis_rot * Vec3::Z).y;
        let chest_fwd_y = (chest_rot * Vec3::Z).y;

        self.state = BehaviorState::GettingUp;
        self.get_up_timer = 0.0;
        self.get_up_phase_time = 0.0;
        self.get_up_stand = 0.0;
        self.ground_still_timer = 0.0;

        // Pick lead leg from current foot placement or alternate naturally
        let lf_y = bodies
            .get(self.rig.body(BoneId::LeftFoot))
            .map(|rb| rb.position().translation.y)
            .unwrap_or(0.0);
        let rf_y = bodies
            .get(self.rig.body(BoneId::RightFoot))
            .map(|rb| rb.position().translation.y)
            .unwrap_or(0.0);
        self.get_up_lead_left = if (lf_y - rf_y).abs() > 0.04 {
            lf_y > rf_y
        } else {
            ((self.time * 3.0) as u32) % 2 == 0
        };

        self.palm_load_time = 0.0;
        self.transfer_time = 0.0;
        self.palm_anchors = [None; 2];
        let shoulder_line_y = (chest_rot * Vec3::X).y;
        self.get_up_phase = if shoulder_line_y.abs() > 0.74 {
            let left = shoulder_line_y > 0.0;
            if self.arm_capacity(left) > 0.65 {
                GetUpPhase::SideProp { left }
            } else {
                GetUpPhase::HandsAndKnees
            }
        } else if pelvis_fwd_y > 0.15 || chest_fwd_y > 0.20 {
            GetUpPhase::RollToProne
        } else {
            GetUpPhase::HandsAndKnees
        };
    }

    /// Main per-physics-step update: senses environment, runs behavior FSM, computes procedural
    /// target pose + 2-bone IK + balance torques + PD joint muscles.
    pub fn step(
        &mut self,
        dt: f32,
        bodies: &mut RigidBodySet,
        colliders: &ColliderSet,
        joints: &mut ImpulseJointSet,
        query_pipeline: &QueryPipeline,
    ) {
        if !dt.is_finite() || dt <= 0.0 {
            return;
        }
        // Callers should split long frames into matching Rapier substeps. Rejecting an
        // oversized controller step here is safer than applying impulses for a different dt.
        if dt > MAX_CONTROLLER_DT {
            return;
        }
        self.config.sanitize();
        self.facing_yaw = if self.facing_yaw.is_finite() {
            self.facing_yaw.rem_euclid(std::f32::consts::TAU)
        } else {
            0.0
        };
        let rig_is_present = self
            .rig
            .bodies
            .iter()
            .all(|handle| bodies.get(*handle).is_some())
            && self.rig.colliders.iter().all(|handle| {
                colliders.get(*handle).is_some_and(|collider| {
                    collider
                        .parent()
                        .is_some_and(|parent| bodies.get(parent).is_some())
                })
            })
            && self
                .rig
                .joints
                .iter()
                .all(|joint| joints.get(joint.handle).is_some());
        if !rig_is_present {
            self.release_grabs(joints);
            self.state = BehaviorState::Limp;
            self.debug = KinesisDebugInfo {
                state: Some(BehaviorState::Limp),
                ..KinesisDebugInfo::default()
            };
            return;
        }
        if self.repair_invalid_rig_state(bodies, joints) {
            self.debug = KinesisDebugInfo {
                state: Some(self.state),
                ..KinesisDebugInfo::default()
            };
            return;
        }
        self.time = if self.time.is_finite() {
            self.time.rem_euclid(10_000.0) + dt
        } else {
            dt
        };
        self.grab_cooldown = (self.grab_cooldown - dt).max(0.0);

        // Decay hit reactions & local bone injury timers
        for hr in &mut self.hit_reactions {
            hr.remaining_secs -= dt;
        }
        self.hit_reactions.retain(|hr| hr.remaining_secs > 0.0);
        for t in &mut self.bone_injury_timer {
            *t = (*t - dt).max(0.0);
        }

        let sense = self.sense_environment(bodies, colliders, query_pipeline);
        let starting_get_up = self.state != BehaviorState::GettingUp || self.get_up_timer == 0.0;
        self.update_state_machine(&sense, dt, joints);
        if self.state == BehaviorState::GettingUp && starting_get_up {
            self.begin_get_up(&sense, bodies);
            self.get_up_timer = dt;
        }

        if self.state == BehaviorState::Limp {
            self.debug = KinesisDebugInfo {
                state: Some(BehaviorState::Limp),
                com: sense.com,
                com_vel: sense.com_vel,
                capture_point: sense.capture_point,
                support_center: sense.support_center,
                left_grounded: sense.left_grounded,
                right_grounded: sense.right_grounded,
                predicted_impact: sense.predicted_impact,
                grab_targets: [None, None],
            };
            return;
        }

        let rail_exit = self.released_rail.and_then(|handle| {
            let rail = colliders.get(handle)?;
            let head = bodies.get(self.rig.body(BoneId::Head))?;
            let head_pos = na_vec_to_glam(*head.translation());
            let foot_y = sense.support_center.y;
            let rail_bounds = rail.compute_aabb();
            if rail_bounds.mins.y < foot_y + 0.75 || rail_bounds.mins.y > foot_y + 1.75 {
                return None;
            }
            rail_exit_offset(head_pos, &rail_bounds)
                .or_else(|| rail_exit_offset(sense.pelvis_pos, &rail_bounds))
        });
        if rail_exit.is_none() {
            self.released_rail = None;
        }

        // Build target local rotations for every child joint
        let mut target_pose = default_standing_local_pose();
        let mut grab_targets = [None, None];

        match self.state {
            BehaviorState::BalancedStanding | BehaviorState::Staggering => {
                self.apply_balance_and_stepping(&sense, rail_exit, &mut target_pose, dt, bodies);
                if self.config.grab_enabled && self.state == BehaviorState::Staggering {
                    grab_targets = self.update_grab_reflex(
                        &sense,
                        &mut target_pose,
                        dt,
                        bodies,
                        colliders,
                        joints,
                        query_pipeline,
                    );
                }
            }
            BehaviorState::AirborneBrace => {
                self.apply_airborne_brace(&sense, &mut target_pose, bodies);
                if self.config.grab_enabled {
                    grab_targets = self.update_grab_reflex(
                        &sense,
                        &mut target_pose,
                        dt,
                        bodies,
                        colliders,
                        joints,
                        query_pipeline,
                    );
                }
            }
            BehaviorState::Grabbing => {
                grab_targets = self.update_grab_reflex(
                    &sense,
                    &mut target_pose,
                    dt,
                    bodies,
                    colliders,
                    joints,
                    query_pipeline,
                );
                // Extend the legs toward the floor before transferring weight off the hand.
                let tuck = ((sense.pelvis_ground_dist - 0.58) / 0.72).clamp(0.0, 1.0);
                target_pose[BoneId::LeftThigh as usize] =
                    Quat::from_rotation_x(-0.05 - 0.40 * tuck);
                target_pose[BoneId::LeftShin as usize] = Quat::from_rotation_x(0.10 + 0.75 * tuck);
                target_pose[BoneId::RightThigh as usize] =
                    Quat::from_rotation_x(-0.05 - 0.30 * tuck);
                target_pose[BoneId::RightShin as usize] = Quat::from_rotation_x(0.10 + 0.65 * tuck);
            }
            BehaviorState::GroundedWrithe => {
                self.apply_curl_and_writhe(&sense, &mut target_pose);
                // While tipping from standing, a hand can still intercept the fall.
                // Once the trunk is down the protective curled pose takes over.
                if self.knockdown_time > 0.0 && sense.com_vel.y < -0.6 {
                    let reach = ((sense.pelvis_ground_dist - 0.42) / 0.42).clamp(0.0, 1.0);
                    let motion = sense.pelvis_rot.conjugate() * sense.com_vel;
                    // On a backward collapse the existing crossed arms guard the head.
                    if motion.z > -motion.x.abs() {
                        self.brace_for_fall(&mut target_pose, bodies, 0.42 * reach);
                    }
                }
            }
            BehaviorState::GettingUp => {
                self.apply_procedural_get_up(
                    &sense,
                    &mut target_pose,
                    dt,
                    bodies,
                    colliders,
                    query_pipeline,
                );
            }
            BehaviorState::Limp => {}
        }

        // Layer localized bullet/hit flinch & wound-clutch reactions on top
        self.apply_hit_reaction_overlays(&sense, &mut target_pose, bodies);

        // Drive all 15 joints with inertia-scaled Quaternion PD muscle servos
        let base_freq = self.config.natural_frequency * self.config.muscle_strength.max(0.0);
        let zeta = self.config.damping_ratio;
        let state_stiffness_mul = match self.state {
            BehaviorState::BalancedStanding => 1.0,
            BehaviorState::Staggering => 0.90,
            BehaviorState::AirborneBrace => 0.78,
            BehaviorState::Grabbing => 0.85,
            BehaviorState::GroundedWrithe if self.knockdown_time > 0.0 => 0.18,
            BehaviorState::GroundedWrithe => 0.48,
            BehaviorState::GettingUp => 1.15,
            BehaviorState::Limp => 0.0,
        };

        for joint in &self.rig.joints {
            let child_idx = joint.child as usize;
            let injury_mul = if self.bone_injury_timer[child_idx] > 0.0 {
                0.28
            } else {
                1.0
            };
            // Let the shoulder and elbow yield to the catch before pulling into a hang.
            let grip = match joint.child {
                BoneId::LeftUpperArm | BoneId::LeftForearm => self.left_grab.as_ref(),
                BoneId::RightUpperArm | BoneId::RightForearm => self.right_grab.as_ref(),
                _ => None,
            };
            let catch_strength = grip.map_or(1.0, |g| 0.25 + 0.75 * (g.held_secs / 0.22).min(1.0));
            let freq = base_freq
                * joint.stiffness_scale
                * state_stiffness_mul
                * injury_mul
                * catch_strength;
            let max_t = joint.max_torque * self.config.muscle_strength.max(0.2) * catch_strength;

            apply_joint_pd_servo(
                self.rig.body(joint.parent),
                self.rig.body(joint.child),
                &self.rig.specs[child_idx],
                target_pose[child_idx],
                freq,
                zeta,
                max_t,
                dt,
                bodies,
            );
        }

        self.debug = KinesisDebugInfo {
            state: Some(self.state),
            com: sense.com,
            com_vel: sense.com_vel,
            capture_point: sense.capture_point,
            support_center: sense.support_center,
            left_grounded: sense.left_grounded,
            right_grounded: sense.right_grounded,
            predicted_impact: sense.predicted_impact,
            grab_targets,
        };
    }

    /// Repair non-finite or physically unreasonable dynamic state before it reaches
    /// Rapier queries or controller math. A character with a corrupt transform is reset
    /// as a whole to its spawn pose so joint anchors remain mutually consistent.
    fn repair_invalid_rig_state(
        &mut self,
        bodies: &mut RigidBodySet,
        joints: &mut ImpulseJointSet,
    ) -> bool {
        let invalid_position = self.rig.bodies.iter().any(|handle| {
            bodies.get(*handle).is_some_and(|body| {
                let position = body.translation();
                !position.x.is_finite()
                    || !position.y.is_finite()
                    || !position.z.is_finite()
                    || position.x.abs().max(position.y.abs()).max(position.z.abs())
                        > MAX_BODY_POSITION
                    || {
                        let rotation = body.rotation().quaternion();
                        let norm_squared = rotation.coords.norm_squared();
                        !rotation.coords.iter().all(|v| v.is_finite())
                            || !norm_squared.is_finite()
                            || (norm_squared - 1.0).abs() > 1.0e-3
                    }
            })
        });
        if invalid_position {
            self.release_grabs(joints);
            let yaw = Quat::from_rotation_y(self.facing_yaw);
            for &bone in &BoneId::ALL {
                let Some(body) = bodies.get_mut(self.rig.body(bone)) else {
                    return true;
                };
                let local = match bone {
                    BoneId::Pelvis => Vec3::new(0.0, 0.92, 0.0),
                    BoneId::Spine => Vec3::new(0.0, 1.11, 0.0),
                    BoneId::Chest => Vec3::new(0.0, 1.33, 0.0),
                    BoneId::Head => Vec3::new(0.0, 1.62, 0.0),
                    BoneId::LeftUpperArm => Vec3::new(-0.32, 1.40, 0.0),
                    BoneId::LeftForearm => Vec3::new(-0.58, 1.40, 0.0),
                    BoneId::LeftHand => Vec3::new(-0.78, 1.40, 0.0),
                    BoneId::RightUpperArm => Vec3::new(0.32, 1.40, 0.0),
                    BoneId::RightForearm => Vec3::new(0.58, 1.40, 0.0),
                    BoneId::RightHand => Vec3::new(0.78, 1.40, 0.0),
                    BoneId::LeftThigh => Vec3::new(-0.10, 0.66, 0.0),
                    BoneId::LeftShin => Vec3::new(-0.10, 0.28, 0.0),
                    BoneId::LeftFoot => Vec3::new(-0.10, 0.045, 0.04),
                    BoneId::RightThigh => Vec3::new(0.10, 0.66, 0.0),
                    BoneId::RightShin => Vec3::new(0.10, 0.28, 0.0),
                    BoneId::RightFoot => Vec3::new(0.10, 0.045, 0.04),
                };
                let position = self.spawn_origin + yaw * local;
                body.set_position(glam_to_iso(position, yaw), true);
                body.set_linvel(Vector::zeros(), true);
                body.set_angvel(Vector::zeros(), true);
            }
            self.state = if self.config.preset == BehaviorPreset::Limp
                || self.config.muscle_strength <= 0.05
            {
                BehaviorState::Limp
            } else {
                BehaviorState::BalancedStanding
            };
            self.ground_still_timer = 0.0;
            self.knockdown_time = 0.0;
            self.step.stepping = false;
            self.palm_anchors = [None; 2];
            return true;
        }

        for &handle in &self.rig.bodies {
            let Some(body) = bodies.get_mut(handle) else {
                return true;
            };
            let raw_linear = *body.linvel();
            let raw_angular = *body.angvel();
            let linear = Vec3::new(raw_linear.x, raw_linear.y, raw_linear.z);
            let angular = Vec3::new(raw_angular.x, raw_angular.y, raw_angular.z);
            let safe_linear = if linear.is_finite() {
                clamp_vec_length(linear, MAX_BODY_LINEAR_SPEED)
            } else {
                Vec3::ZERO
            };
            let safe_angular = if angular.is_finite() {
                angular
            } else {
                Vec3::ZERO
            };
            if safe_linear != linear {
                body.set_linvel(glam_to_na_vec(safe_linear), true);
            }
            if !angular.is_finite() {
                body.set_angvel(glam_to_na_vec(safe_angular), true);
            }
        }
        false
    }

    fn sense_environment(
        &self,
        bodies: &RigidBodySet,
        colliders: &ColliderSet,
        query_pipeline: &QueryPipeline,
    ) -> EnvironmentSense {
        let (com, com_vel) = self.rig.compute_com(bodies);

        let pelvis_rb = bodies.get(self.rig.body(BoneId::Pelvis));
        let (pelvis_pos, pelvis_rot) = pelvis_rb
            .map(|rb| {
                (
                    na_vec_to_glam(rb.position().translation.vector),
                    na_rot_to_glam(*rb.rotation()),
                )
            })
            .unwrap_or((Vec3::new(0.0, 0.92, 0.0), Quat::IDENTITY));
        let pelvis_up_dot = (pelvis_rot * Vec3::Y).y;

        let exclude_self = |h: ColliderHandle, _c: &Collider| !self.rig.contains_collider(h);
        let Some(pelvis_collider) = colliders.get(self.rig.collider(BoneId::Pelvis)) else {
            return empty_environment_sense(com, com_vel, pelvis_pos, pelvis_rot);
        };
        let filter = QueryFilter::new()
            .groups(pelvis_collider.collision_groups())
            .exclude_sensors()
            .predicate(&exclude_self);

        // Probe the oriented collider so a planted toe or heel can carry weight.
        let supported = |bone| {
            colliders.get(self.rig.collider(bone)).and_then(|col| {
                query_pipeline
                    .cast_shape(
                        bodies,
                        colliders,
                        col.position(),
                        &vector![0.0, -1.0, 0.0],
                        col.shape(),
                        rapier3d::parry::query::ShapeCastOptions {
                            max_time_of_impact: 0.025,
                            ..Default::default()
                        },
                        filter,
                    )
                    .and_then(|(collider, hit)| {
                        (hit.normal1.y > 0.5 && colliders.get(collider).is_some()).then_some(
                            SupportContact {
                                collider,
                                point: hit.witness1,
                                normal: na_vec_to_glam(*hit.normal1),
                            },
                        )
                    })
            })
        };
        let foot_position = |bone| {
            bodies
                .get(self.rig.body(bone))
                .map(|rb| na_vec_to_glam(*rb.translation()))
                .unwrap_or(pelvis_pos)
        };
        let lf_pos = foot_position(BoneId::LeftFoot);
        let rf_pos = foot_position(BoneId::RightFoot);
        let foot_contacts = [BoneId::LeftFoot, BoneId::RightFoot].map(supported);
        let left_grounded = foot_contacts[0].is_some();
        let right_grounded = foot_contacts[1].is_some();
        let palm_contacts = if self.state == BehaviorState::GettingUp {
            [BoneId::LeftHand, BoneId::RightHand].map(supported)
        } else {
            [None; 2]
        };

        let forearm_contact = match (self.state, self.get_up_phase) {
            (BehaviorState::GettingUp, GetUpPhase::SideProp { left }) => supported(if left {
                BoneId::LeftForearm
            } else {
                BoneId::RightForearm
            }),
            _ => None,
        };

        let support_center = match (left_grounded, right_grounded) {
            (true, false) => lf_pos,
            (false, true) => rf_pos,
            _ => (lf_pos + rf_pos) * 0.5,
        };

        let mut support_velocity = Vec3::ZERO;
        for contact in foot_contacts.iter().flatten() {
            if let Some(surface) = colliders
                .get(contact.collider)
                .and_then(Collider::parent)
                .and_then(|h| bodies.get(h))
            {
                support_velocity += na_vec_to_glam(surface.velocity_at_point(&contact.point));
            }
        }
        if left_grounded && right_grounded {
            support_velocity *= 0.5;
        }
        let support_relative_com_vel = com_vel - support_velocity;

        // Ground distance & predicted landing spot under Pelvis (up to 25m)
        let ray_dir_vec = (Vec3::new(0.0, -1.0, 0.0) + com_vel * 0.25).normalize_or_zero();
        let pelvis_ray = Ray::new(
            point![pelvis_pos.x, pelvis_pos.y, pelvis_pos.z],
            glam_to_na_vec(ray_dir_vec),
        );
        let down = Ray::new(pelvis_ray.origin, vector![0.0, -1.0, 0.0]);
        let pelvis_ground_dist = query_pipeline
            .cast_ray(bodies, colliders, &down, 25.0, true, filter)
            .map_or(25.0, |(_, distance)| distance);
        let mut standing_clearance = true;
        if self.state == BehaviorState::GettingUp && pelvis_ground_dist < 1.2 {
            let floor = pelvis_pos.y - pelvis_ground_dist;
            let head_top = floor + 1.77;
            let head_room = Ball::new(0.13);
            let base = floor + 0.88;
            if query_pipeline
                .cast_shape(
                    bodies,
                    colliders,
                    &Isometry::translation(pelvis_pos.x, base, pelvis_pos.z),
                    &Vector::y(),
                    &head_room,
                    rapier3d::parry::query::ShapeCastOptions {
                        max_time_of_impact: head_top - base - 0.13,
                        ..Default::default()
                    },
                    filter,
                )
                .is_some()
            {
                standing_clearance = false;
            }
        }
        let predicted_impact = if let Some((_, hit)) = query_pipeline.cast_ray_and_get_normal(
            bodies,
            colliders,
            &pelvis_ray,
            25.0,
            true,
            filter,
        ) {
            let p = pelvis_pos + ray_dir_vec * hit.time_of_impact;
            Some(p)
        } else {
            None
        };

        // Inverted pendulum Capture Point: CP = COM_xz + v_xz * sqrt(h / g)
        let h = (pelvis_pos.y - support_center.y).clamp(0.4, 1.3);
        let omega_inv = (h / 9.81_f32).sqrt();
        let capture_point = Vec3::new(
            com.x + support_relative_com_vel.x * omega_inv,
            support_center.y,
            com.z + support_relative_com_vel.z * omega_inv,
        );

        EnvironmentSense {
            support_velocity,
            foot_contacts,
            palm_contacts,
            forearm_contact,
            com,
            com_vel,
            support_relative_com_vel,
            capture_point,
            support_center,
            left_grounded,
            right_grounded,
            pelvis_pos,
            pelvis_rot,
            pelvis_up_dot,
            pelvis_ground_dist,
            standing_clearance,
            predicted_impact,
        }
    }

    fn update_state_machine(
        &mut self,
        sense: &EnvironmentSense,
        dt: f32,
        joints: &mut ImpulseJointSet,
    ) {
        self.stance_settle = (self.stance_settle - dt).max(0.0);
        let previous_vy = self.previous_vertical_speed;
        self.previous_vertical_speed = sense.support_relative_com_vel.y;
        let any_foot = sense.left_grounded || sense.right_grounded;
        let touched_down = any_foot && !self.feet_were_supported;
        self.feet_were_supported = any_foot;
        self.landing_compression = (self.landing_compression - dt * 1.45).max(0.0);
        self.knockdown_time = (self.knockdown_time - dt).max(0.0);
        if self.config.preset == BehaviorPreset::Limp || self.config.muscle_strength <= 0.05 {
            self.release_grabs(joints);
            self.state = BehaviorState::Limp;
            return;
        }

        if self.left_grab.is_some() || self.right_grab.is_some() {
            self.state = BehaviorState::Grabbing;
            return;
        }

        // Rapier may already have absorbed the landing impulse by the next tick.
        // Compare the last airborne velocity with contact or abrupt deceleration.
        let landing_speed = -previous_vy;
        let body_impact = self.state == BehaviorState::AirborneBrace
            && sense.support_relative_com_vel.y - previous_vy > 1.8;
        if touched_down || body_impact {
            if landing_speed > 4.4 {
                self.knockdown_time = self.knockdown_time.max((landing_speed * 0.20).min(2.4));
                self.landing_compression = 0.0;
            } else if touched_down && sense.pelvis_up_dot > 0.65 {
                let compression = ((landing_speed - 0.65) / 3.3).clamp(0.0, 1.0);
                self.landing_compression = self.landing_compression.max(compression);
            }
        }
        if self.knockdown_time > 0.0 && (any_foot || sense.pelvis_ground_dist < 1.15) {
            self.state = BehaviorState::GroundedWrithe;
            self.ground_still_timer = 0.0;
            self.step.stepping = false;
            return;
        }
        let falling = !any_foot && (sense.pelvis_ground_dist > 1.25 || sense.com_vel.y < -2.3);

        if falling {
            self.state = BehaviorState::AirborneBrace;
            self.ground_still_timer = 0.0;
            return;
        }

        if self.state == BehaviorState::GettingUp {
            // Keep the supported kneel under an obstruction and retry when clearance returns.
            if self.get_up_phase != GetUpPhase::HalfKneelPlant || sense.standing_clearance {
                self.get_up_timer += dt;
            }
            if sense.pelvis_up_dot > 0.84
                && sense.pelvis_ground_dist > 0.81
                && (sense.com_vel.y - sense.support_velocity.y).abs() < 0.30
                && any_foot
                && self.get_up_stand > 0.85
                && sense.standing_clearance
            {
                let f = sense.pelvis_rot * Vec3::Z;
                if f.x * f.x + f.z * f.z > 0.05 {
                    self.facing_yaw = f.x.atan2(f.z);
                }
                self.state = BehaviorState::BalancedStanding;
                self.step.stepping = false;
                self.stance_settle = 1.0;
                self.ground_still_timer = 0.0;
            } else if self.get_up_timer > 7.0 {
                // Retry or settle if blocked
                self.state = BehaviorState::GroundedWrithe;
                self.ground_still_timer = 0.0;
                self.get_up_stand = 0.0;
            }
            return;
        }

        // Trigger GroundedWrithe / auto get-up with hysteresis (don't abort writhe just because
        // a tumbling limb momentarily lifts pelvis_up_dot past 0.36).
        let already_writhe = self.state == BehaviorState::GroundedWrithe;
        let collapsed_low = sense.pelvis_up_dot < 0.36
            || (!any_foot && sense.pelvis_ground_dist < 0.48)
            || (already_writhe && !(sense.pelvis_up_dot > 0.84 && sense.pelvis_ground_dist > 0.72));
        let stuck_stooped = any_foot
            && (sense.pelvis_up_dot < 0.56 || sense.pelvis_ground_dist < 0.58)
            && sense.support_relative_com_vel.length() < 0.65;

        if collapsed_low {
            self.state = BehaviorState::GroundedWrithe;
            let speed = sense.support_relative_com_vel.length();
            if self.config.auto_get_up && speed < 0.75 {
                self.ground_still_timer += dt;
                if self.ground_still_timer >= self.config.get_up_delay {
                    self.state = BehaviorState::GettingUp;
                    self.get_up_timer = 0.0;
                    self.get_up_stand = 0.0;
                    self.ground_still_timer = 0.0;
                }
            } else {
                self.ground_still_timer = 0.0;
            }
            return;
        }

        if stuck_stooped && self.config.auto_get_up {
            self.ground_still_timer += dt;
            if self.ground_still_timer >= 0.65 {
                self.state = BehaviorState::GettingUp;
                self.get_up_timer = 0.0;
                self.get_up_stand = 0.0;
                self.ground_still_timer = 0.0;
                return;
            }
        } else {
            self.ground_still_timer = 0.0;
        }

        let cp_err = Vec3::new(
            sense.capture_point.x - sense.support_center.x,
            0.0,
            sense.capture_point.z - sense.support_center.z,
        )
        .length();

        if cp_err > self.config.step_threshold || self.config.drunk_sway_intensity > 0.35 {
            self.state = BehaviorState::Staggering;
        } else {
            self.state = BehaviorState::BalancedStanding;
        }
    }

    fn apply_balance_and_stepping(
        &mut self,
        sense: &EnvironmentSense,
        rail_exit: Option<Vec3>,
        pose: &mut [Quat; BoneId::COUNT],
        dt: f32,
        bodies: &mut RigidBodySet,
    ) {
        let pelvis_injured = if self.bone_injury_timer[BoneId::Pelvis as usize] > 0.0
            || self.bone_injury_timer[BoneId::LeftThigh as usize] > 0.2
            || self.bone_injury_timer[BoneId::RightThigh as usize] > 0.2
        {
            0.35
        } else {
            1.0
        };
        let ground_auth = match (sense.left_grounded, sense.right_grounded) {
            (true, true) => 1.0,
            (true, false) | (false, true) => 0.75,
            (false, false) => 0.0,
        } * self.config.balance_strength.clamp(0.0, 1.5)
            * pelvis_injured;

        // Drunk sway offset on Capture Point & target pitch/roll
        let drunk = self.config.drunk_sway_intensity;
        let sway_x = if drunk > 0.01 {
            (self.time * 2.1).sin() * 0.22 * drunk + (self.time * 3.7).cos() * 0.10 * drunk
        } else {
            0.0
        };
        let sway_z = if drunk > 0.01 {
            (self.time * 1.6).cos() * 0.18 * drunk
        } else {
            0.0
        };

        let yaw_rot = Quat::from_rotation_y(self.facing_yaw);
        let cp_delta = Vec3::new(
            sense.capture_point.x - sense.support_center.x + sway_x,
            0.0,
            sense.capture_point.z - sense.support_center.z + sway_z,
        );
        let local_cp = yaw_rot.conjugate() * cp_delta;

        // Counter-lean torso subtly opposite velocity/drift to keep COM upright over support
        let duck = if rail_exit.is_some() { 0.70 } else { 0.0 };
        let crouch = self.landing_compression.max(duck);
        let lean_pitch = (-local_cp.z * 0.14).clamp(-0.22, 0.22) + crouch * 0.42;
        let lean_roll = (local_cp.x * 0.14).clamp(-0.22, 0.22);
        let target_pelvis_rot =
            yaw_rot * Quat::from_euler(EulerRot::YXZ, 0.0, lean_pitch * 0.3, lean_roll * 0.3);
        let target_chest_rot =
            yaw_rot * Quat::from_euler(EulerRot::YXZ, 0.0, lean_pitch * 0.5, lean_roll * 0.5);
        let target_head_rot = yaw_rot
            * Quat::from_euler(EulerRot::YXZ, 0.0, lean_pitch * 0.2 + 0.02, lean_roll * 0.2);

        apply_world_upright_torque(
            self.rig.body(BoneId::Pelvis),
            target_pelvis_rot,
            22.0,
            0.90,
            480.0,
            ground_auth,
            dt,
            bodies,
        );
        apply_world_upright_torque(
            self.rig.body(BoneId::Chest),
            target_chest_rot,
            22.0,
            0.90,
            400.0,
            ground_auth,
            dt,
            bodies,
        );
        apply_world_upright_torque(
            self.rig.body(BoneId::Head),
            target_head_rot,
            18.0,
            0.90,
            120.0,
            ground_auth,
            dt,
            bodies,
        );

        // Horizontal & vertical leg-extension ground-reaction balance (active only while feet touch ground)
        if ground_auth > 0.01 {
            // Ankle pivot sits ~2.5cm behind foot box center
            let stance_anchor = sense.support_center - yaw_rot * Vec3::new(0.0, 0.0, 0.025);
            let chest_pos = bodies
                .get(self.rig.body(BoneId::Chest))
                .map(|rb| na_vec_to_glam(rb.position().translation.vector))
                .unwrap_or(sense.pelvis_pos + Vec3::Y * 0.41);

            let pelvis_err_xz = Vec3::new(
                stance_anchor.x - sense.pelvis_pos.x - sway_x * 0.5,
                0.0,
                stance_anchor.z - sense.pelvis_pos.z - sway_z * 0.5,
            );
            let chest_err_xz = Vec3::new(
                stance_anchor.x - chest_pos.x - sway_x * 0.6,
                0.0,
                stance_anchor.z - chest_pos.z - sway_z * 0.6,
            );
            let vel_xz = Vec3::new(
                sense.support_relative_com_vel.x,
                0.0,
                sense.support_relative_com_vel.z,
            );
            let stagger_damp = if self.state == BehaviorState::Staggering {
                0.35
            } else {
                1.0
            };
            let max_f = self.safe_rig_mass() * 9.81 * 0.45 * ground_auth;
            let mut pelvis_horiz =
                (pelvis_err_xz * 420.0 - vel_xz * 80.0) * ground_auth * stagger_damp;
            let mut chest_horiz =
                (chest_err_xz * 420.0 - vel_xz * 65.0) * ground_auth * stagger_damp;
            if let Some(exit) = rail_exit {
                let clearance_force = (exit * 1050.0 - vel_xz * 100.0).clamp_length_max(max_f);
                pelvis_horiz = clearance_force * 0.65;
                chest_horiz = clearance_force * 0.35;
            }
            if pelvis_horiz.length_squared() > max_f * max_f {
                pelvis_horiz = pelvis_horiz.normalize_or_zero() * max_f;
            }
            if chest_horiz.length_squared() > max_f * max_f {
                chest_horiz = chest_horiz.normalize_or_zero() * max_f;
            }

            // Anti-buckle vertical leg extension force (active whenever standing or recovering from stoop)
            let target_pelvis_y =
                sense.support_center.y + 0.875 - 0.24 * crouch - 0.035 * self.stance_settle;
            let y_err = target_pelvis_y - sense.pelvis_pos.y;
            let gravity_ff = self.safe_rig_mass() * 9.81 * 0.62;
            let velocity_y = sense.com_vel.y - sense.support_velocity.y;
            let step_scale = if self.step.stepping { 0.85 } else { 1.0 };
            let leg_ext_y = if y_err > -0.06 && sense.pelvis_up_dot > 0.35 {
                ((gravity_ff + y_err * 3200.0 - velocity_y * (260.0 + 570.0 * self.stance_settle))
                    * ground_auth
                    * step_scale)
                    .clamp(-150.0, 1250.0)
            } else {
                0.0
            };

            if self.stance_settle > 0.0 {
                let contact_count = u8::from(sense.left_grounded) + u8::from(sense.right_grounded);
                let reaction =
                    -leg_ext_y.max(0.0) * self.stance_settle * dt / f32::from(contact_count);
                for (foot, grounded) in [
                    (BoneId::LeftFoot, sense.left_grounded),
                    (BoneId::RightFoot, sense.right_grounded),
                ] {
                    if grounded {
                        bodies[self.rig.body(foot)]
                            .apply_impulse(vector![0.0, reaction, 0.0], true);
                    }
                }
            }
            if let Some(pelvis) = bodies.get_mut(self.rig.body(BoneId::Pelvis)) {
                pelvis.apply_impulse(
                    glam_to_na_vec(
                        Vec3::new(pelvis_horiz.x, leg_ext_y * 0.65, pelvis_horiz.z) * dt,
                    ),
                    true,
                );
            }
            if let Some(chest) = bodies.get_mut(self.rig.body(BoneId::Chest)) {
                chest.apply_impulse(
                    glam_to_na_vec(Vec3::new(chest_horiz.x, leg_ext_y * 0.35, chest_horiz.z) * dt),
                    true,
                );
            }
        }

        // Procedural Recovery Stepping (Stagger gait)
        let cp_dist = Vec3::new(local_cp.x, 0.0, local_cp.z).length();
        if !self.step.stepping && (rail_exit.is_some() || cp_dist > self.config.step_threshold) {
            self.step.stepping = true;
            self.step.phase = 0.0;
            self.step.step_dir_local = Vec3::new(local_cp.x, 0.0, local_cp.z).normalize_or_zero();
            // Just after a rise, a small balance error only needs a short shuffle.
            let stride = (cp_dist / 0.50).clamp(0.20, 1.0);
            self.step.step_dir_local *= 1.0 - self.stance_settle * (1.0 - stride);
            if let Some(exit) = rail_exit {
                self.step.step_dir_local = yaw_rot.conjugate() * exit.normalize_or_zero() * 0.50;
            }
            self.step.active_side = if self.step.active_side == StepSide::Left {
                StepSide::Right
            } else {
                StepSide::Left
            };
        }

        if self.step.stepping {
            let step_speed = if drunk > 0.3 { 2.4 } else { 3.3 };
            self.step.phase += dt * step_speed;
            let p = self.step.phase.clamp(0.0, 1.0);
            let lift = (p * std::f32::consts::PI).sin() * self.step.step_dir_local.length();
            let stride_z = (self.step.step_dir_local.z * 0.75 * p).clamp(-0.65, 0.75);
            let stride_x = (self.step.step_dir_local.x * 0.55 * p).clamp(-0.45, 0.45);

            let (swing_thigh, swing_shin, stance_thigh) = match self.step.active_side {
                StepSide::Left => (BoneId::LeftThigh, BoneId::LeftShin, BoneId::RightThigh),
                StepSide::Right => (BoneId::RightThigh, BoneId::RightShin, BoneId::LeftThigh),
            };

            pose[swing_thigh as usize] =
                Quat::from_euler(EulerRot::YXZ, 0.0, -stride_z - 0.55 * lift, stride_x);
            pose[swing_shin as usize] = Quat::from_rotation_x(1.05 * lift + 0.15);
            pose[stance_thigh as usize] = Quat::from_rotation_x(0.18 * p);

            // Counter-swing arms naturally while stumbling
            let arm_swing = 0.45 * lift;
            if self.step.active_side == StepSide::Left {
                pose[BoneId::RightUpperArm as usize] =
                    pose[BoneId::RightUpperArm as usize] * Quat::from_rotation_y(arm_swing);
                pose[BoneId::LeftUpperArm as usize] =
                    pose[BoneId::LeftUpperArm as usize] * Quat::from_rotation_y(arm_swing);
            } else {
                pose[BoneId::LeftUpperArm as usize] =
                    pose[BoneId::LeftUpperArm as usize] * Quat::from_rotation_y(-arm_swing);
                pose[BoneId::RightUpperArm as usize] =
                    pose[BoneId::RightUpperArm as usize] * Quat::from_rotation_y(-arm_swing);
            }

            if self.step.phase >= 1.0 {
                self.step.stepping = false;
            }
        }

        // Yield at the loaded hip, knee and ankle together as the foot takes weight.
        for (supported, thigh, shin, foot) in [
            (
                sense.left_grounded,
                BoneId::LeftThigh,
                BoneId::LeftShin,
                BoneId::LeftFoot,
            ),
            (
                sense.right_grounded,
                BoneId::RightThigh,
                BoneId::RightShin,
                BoneId::RightFoot,
            ),
        ] {
            if supported && crouch > 0.0 {
                let bend = crouch;
                pose[thigh as usize] *= Quat::from_rotation_x(-0.78 * bend);
                pose[shin as usize] *= Quat::from_rotation_x(1.44 * bend);
                pose[foot as usize] *= Quat::from_rotation_x(-0.66 * bend);
            }
        }
    }

    fn apply_airborne_brace(
        &self,
        sense: &EnvironmentSense,
        pose: &mut [Quat; BoneId::COUNT],
        bodies: &RigidBodySet,
    ) {
        // Tuck head slightly to protect skull
        pose[BoneId::Head as usize] = Quat::from_rotation_x(0.45);
        pose[BoneId::Spine as usize] = Quat::from_rotation_x(0.25);

        // Bring the feet under the pelvis shortly before an upright touchdown.
        let time_to_contact = (sense.pelvis_ground_dist - 0.9).max(0.0)
            / (-sense.support_relative_com_vel.y).max(0.1);
        let prepare =
            (1.0 - time_to_contact / 0.32).clamp(0.0, 1.0) * sense.pelvis_up_dot.clamp(0.0, 1.0);
        let wm = (self.time * 9.0).sin() * 0.45 * (1.0 - prepare);
        let hip = -0.45 + 0.27 * prepare;
        let knee = 0.85 - 0.49 * prepare;
        pose[BoneId::LeftThigh as usize] = Quat::from_rotation_x(hip + wm);
        pose[BoneId::RightThigh as usize] = Quat::from_rotation_x(hip - wm);
        pose[BoneId::LeftShin as usize] = Quat::from_rotation_x(knee);
        pose[BoneId::RightShin as usize] = Quat::from_rotation_x(knee);

        // Reach arms toward predicted ground impact point (Brace for Impact!)
        if let Some(impact) = sense.predicted_impact {
            let chest_inv = sense.pelvis_rot.conjugate();
            let l_shoulder = sense.pelvis_pos + Vec3::new(-0.18, 0.45, 0.0);
            let r_shoulder = sense.pelvis_pos + Vec3::new(0.18, 0.45, 0.0);
            let l_target = impact + Vec3::new(-0.28, 0.12, 0.15);
            let r_target = impact + Vec3::new(0.28, 0.12, 0.15);
            // The ray-based landing point can be several arm-lengths away during a fast
            // lateral fall. Keep each brace target in that shoulder's reachable workspace
            // so the near and far hands retain distinct directions instead of both extending
            // almost identically toward a distant point.
            let (lu, lf) = solve_two_bone_arm_ik_projected(
                l_shoulder,
                l_target,
                0.26,
                0.24,
                Vec3::NEG_X,
                Vec3::Y,
            );
            let (ru, rf) =
                solve_two_bone_arm_ik_projected(r_shoulder, r_target, 0.26, 0.24, Vec3::X, Vec3::Y);
            pose[BoneId::LeftUpperArm as usize] = chest_inv * lu;
            pose[BoneId::LeftForearm as usize] = lu.conjugate() * lf;
            pose[BoneId::RightUpperArm as usize] = chest_inv * ru;
            pose[BoneId::RightForearm as usize] = ru.conjugate() * rf;
        } else {
            // High fall windmill arms
            let aw = (self.time * 11.0).sin() * 0.7;
            pose[BoneId::LeftUpperArm as usize] = Quat::from_euler(EulerRot::YXZ, aw, 0.0, -0.35);
            pose[BoneId::RightUpperArm as usize] = Quat::from_euler(EulerRot::YXZ, -aw, 0.0, 0.35);
            pose[BoneId::LeftForearm as usize] = Quat::from_rotation_y(0.65);
            pose[BoneId::RightForearm as usize] = Quat::from_rotation_y(-0.65);
        }
        // Begin to brace a fraction of a second before touchdown, including from rest.
        let clearance = (sense.pelvis_ground_dist - 0.7).max(0.0);
        let vy = sense.support_relative_com_vel.y;
        let seconds = (vy + (vy * vy + 2.0 * 9.81 * clearance).sqrt()) / 9.81;
        let urgency = (1.0 - seconds / 0.55).clamp(0.0, 1.0);
        self.brace_for_fall(pose, bodies, urgency);
    }

    fn brace_for_fall(
        &self,
        pose: &mut [Quat; BoneId::COUNT],
        bodies: &RigidBodySet,
        urgency: f32,
    ) {
        let chest = &bodies[self.rig.body(BoneId::Chest)];
        let rotation = na_rot_to_glam(*chest.rotation());
        // Shoulder velocity captures a tip-over even when the pelvis is almost stationary.
        let velocity = na_vec_to_glam(*chest.linvel());
        let travel = rotation.conjugate() * Vec3::new(velocity.x, 0.0, velocity.z);
        let tilt = rotation.conjugate() * Vec3::NEG_Y;
        let direction = (Vec3::new(travel.x, 0.0, travel.z) / 2.6 + Vec3::new(tilt.x, 0.0, tilt.z))
            .clamp_length_max(1.0);
        let urgency = urgency * ((direction.length() - 0.18) / 0.82).clamp(0.0, 1.0);
        if urgency <= 0.0 {
            return;
        }
        let backward = (-direction.z).max(0.0);
        pose[BoneId::Head as usize] *= Quat::from_rotation_x(0.18 * backward * urgency);
        for (upper, forearm, side) in [
            (BoneId::LeftUpperArm, BoneId::LeftForearm, -1.0),
            (BoneId::RightUpperArm, BoneId::RightForearm, 1.0),
        ] {
            let outward = Vec3::X * side;
            let across = direction.x * side;
            let catch = Vec3::new(
                side * 0.15 + direction.x * 0.27,
                -0.38 + direction.z.max(0.0) * 0.20,
                0.10 + direction.z.max(0.0) * 0.45,
            );
            // The downhill arm reaches on a sideways fall; on the back, both elbows fold.
            let guard = Vec3::new(side * 0.12, 0.02, 0.22);
            let target = catch.lerp(guard, backward.max((-across).max(0.0)));
            let (u, f) =
                solve_two_bone_arm_ik(Vec3::ZERO, target, 0.27, 0.33, outward, outward - Vec3::Z);
            pose[upper as usize] = pose[upper as usize].slerp(u, urgency);
            pose[forearm as usize] = pose[forearm as usize].slerp(u.conjugate() * f, urgency);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn update_grab_reflex(
        &mut self,
        sense: &EnvironmentSense,
        pose: &mut [Quat; BoneId::COUNT],
        dt: f32,
        bodies: &mut RigidBodySet,
        colliders: &ColliderSet,
        joints: &mut ImpulseJointSet,
        query_pipeline: &QueryPipeline,
    ) -> [Option<Vec3>; 2] {
        let mut out_targets = [None, None];
        let rig = &self.rig;
        let injury_timers = &self.bone_injury_timer;
        let rig_mass = self.safe_rig_mass();
        let muscle_strength = self.config.muscle_strength;
        let grab_enabled = self.config.grab_enabled;
        let grab_radius = self.config.grab_radius;
        let grab_max_hold_secs = self.config.grab_max_hold_secs;
        let grab_cooldown = self.grab_cooldown;
        let exclude_self = |h: ColliderHandle, _c: &Collider| !rig.contains_collider(h);
        let filter = QueryFilter::new()
            .exclude_sensors()
            .predicate(&exclude_self);

        let chest_rot = bodies
            .get(self.rig.body(BoneId::Chest))
            .map(|rb| na_rot_to_glam(*rb.rotation()))
            .unwrap_or(sense.pelvis_rot);

        let chest = &bodies[self.rig.body(BoneId::Chest)];
        let chest_pos = na_vec_to_glam(*chest.translation());
        // When the loaded arm is in trouble, aim the free hand at the same rail.
        let assist = |grip: &GrabConstraint| (grip.load_ratio > 0.55).then_some(grip.collider);
        let left_assist = self.right_grab.as_ref().and_then(assist);
        let right_assist = self.left_grab.as_ref().and_then(assist);
        let mut released = None;
        let mut process_hand = |hand_bone: BoneId,
                                upper_bone: BoneId,
                                lower_bone: BoneId,
                                rest_dir: Vec3,
                                assist_collider: Option<ColliderHandle>,
                                grab_slot: &mut Option<GrabConstraint>,
                                target_out: &mut Option<Vec3>| {
            let shoulder = chest_pos + chest_rot * Vec3::new(rest_dir.x * 0.18, 0.07, 0.0);
            let hand_handle = rig.body(hand_bone);
            let hand = &bodies[hand_handle];
            let palm = &colliders[rig.collider(hand_bone)];
            let hand_pos = na_vec_to_glam(*hand.translation());

            let target = if let Some(grip) = grab_slot {
                grip.held_secs += dt;
                let anchor = joints.get(grip.joint_handle).and_then(|joint| {
                    let support = bodies.get(joint.body2)?;
                    let collider = colliders.get(grip.collider)?;
                    if collider.parent() != Some(joint.body2) || collider.is_sensor() {
                        return None;
                    }
                    let injury = injury_timers[hand_bone as usize]
                        .max(injury_timers[lower_bone as usize])
                        .clamp(0.0, 1.0);
                    let capacity =
                        rig_mass * 9.81 * muscle_strength.max(0.2) * (1.0 - 0.6 * injury);
                    let impulse = joint.impulses.fixed_rows::<3>(0).norm();
                    let previous_dt = bounded_config(grip.previous_dt, dt, 1.0e-5, 0.1);
                    let load = if impulse.is_finite() && capacity.is_finite() && capacity > 0.0 {
                        (impulse / (previous_dt * capacity)).clamp(0.0, 100.0)
                    } else {
                        100.0
                    };
                    grip.previous_dt = dt;
                    grip.load_ratio += (load - grip.load_ratio) * (1.0 - (-dt / 0.075).exp());
                    if !grip.load_ratio.is_finite() {
                        grip.load_ratio = 100.0;
                    }
                    // Integrate excess load so a brief catch is tolerable but sustained strain slips.
                    grip.strain = (grip.strain + (grip.load_ratio - 1.10) * dt).max(0.0);
                    if !grip.strain.is_finite() {
                        grip.strain = f32::MAX;
                    }
                    let support_anchor =
                        na_point_to_glam(support.position() * joint.data.local_anchor2());
                    let hand_anchor =
                        na_point_to_glam(hand.position() * joint.data.local_anchor1());
                    Some((support_anchor, hand_anchor.distance(support_anchor)))
                });
                let standing = (sense.left_grounded || sense.right_grounded)
                    && sense.pelvis_up_dot > 0.72
                    && grip.held_secs > 0.6;
                match anchor {
                    Some((pt, anchor_error))
                        if grab_enabled
                            && !standing
                            && grip.strain < 0.15
                            && grip.held_secs < grab_max_hold_secs
                            && anchor_error < 0.42 =>
                    {
                        pt
                    }
                    _ => {
                        if joints.get(grip.joint_handle).is_some() {
                            joints.remove(grip.joint_handle, true);
                        }
                        released = Some(grip.collider);
                        *grab_slot = None;
                        return;
                    }
                }
            } else {
                if grab_cooldown > 0.0 || !grab_enabled || grab_radius <= 0.0 {
                    return;
                }
                let mut best: Option<(ColliderHandle, RigidBodyHandle, Vec3, f32)> = None;
                let search = if assist_collider.is_some() {
                    shoulder
                } else {
                    hand_pos
                };
                query_pipeline.intersections_with_shape(
                    bodies,
                    colliders,
                    &Isometry::translation(search.x, search.y, search.z),
                    &Ball::new(grab_radius),
                    filter.groups(palm.collision_groups()),
                    |handle| {
                        let Some(collider) = colliders.get(handle) else {
                            return true;
                        };
                        if let Some(body) =
                            collider.parent().filter(|body| bodies.get(*body).is_some())
                        {
                            let proj = collider.shape().project_point(
                                collider.position(),
                                &point![search.x, search.y, search.z],
                                false,
                            );
                            let p = na_point_to_glam(proj.point);
                            if p.y > sense.support_center.y + 0.35 {
                                if let Some(pt) =
                                    graspable_rim(collider, p, hand_pos, chest_rot * rest_dir)
                                {
                                    let distance = pt.distance(hand_pos);
                                    let cost = distance
                                        + if assist_collider.is_some_and(|h| h != handle) {
                                            0.65
                                        } else {
                                            0.0
                                        };
                                    let is_better = best.as_ref().map_or(true, |current| {
                                        cost.total_cmp(&current.3).is_lt()
                                            || (cost == current.3
                                                && handle.0.into_raw_parts()
                                                    < current.0 .0.into_raw_parts())
                                    });
                                    if pt.distance(shoulder) < 0.65 && is_better {
                                        best = Some((handle, body, pt, cost));
                                    }
                                }
                            }
                        }
                        true
                    },
                );
                let Some((handle, support_handle, pt, _)) = best else {
                    return;
                };
                let Some(support) = bodies.get(support_handle) else {
                    return;
                };
                let surface_point = point![pt.x, pt.y, pt.z];
                let palm_point = palm
                    .shape()
                    .project_point(palm.position(), &surface_point, true)
                    .point;
                let relative_speed = (hand.velocity_at_point(&palm_point)
                    - support.velocity_at_point(&surface_point))
                .norm();
                // Let the wrist reach the rim before closing. Matching anchors avoid a positional snap.
                if (palm_point - surface_point).norm() < 0.05 && relative_speed < 4.5 {
                    let mut joint = GenericJoint::new(JointAxesMask::LOCKED_SPHERICAL_AXES);
                    joint.set_contacts_enabled(false);
                    joint
                        .set_local_anchor1(hand.position().inverse_transform_point(&surface_point));
                    joint.set_local_anchor2(
                        support.position().inverse_transform_point(&surface_point),
                    );
                    *grab_slot = Some(GrabConstraint {
                        joint_handle: joints.insert(hand_handle, support_handle, joint, true),
                        collider: handle,
                        held_secs: 0.0,
                        load_ratio: 0.0,
                        strain: 0.0,
                        previous_dt: dt,
                    });
                }
                pt
            };
            *target_out = Some(target);
            let pole = chest_rot * (rest_dir - Vec3::Z);
            let (upper, lower) =
                solve_two_bone_arm_ik(shoulder, target, 0.27, 0.33, rest_dir, pole);
            pose[upper_bone as usize] = chest_rot.conjugate() * upper;
            pose[lower_bone as usize] = upper.conjugate() * lower;
        };

        process_hand(
            BoneId::LeftHand,
            BoneId::LeftUpperArm,
            BoneId::LeftForearm,
            Vec3::NEG_X,
            left_assist,
            &mut self.left_grab,
            &mut out_targets[0],
        );
        process_hand(
            BoneId::RightHand,
            BoneId::RightUpperArm,
            BoneId::RightForearm,
            Vec3::X,
            right_assist,
            &mut self.right_grab,
            &mut out_targets[1],
        );

        if let Some(collider) = released {
            self.grab_cooldown = 2.6;
            if self.left_grab.is_none() && self.right_grab.is_none() {
                self.released_rail = Some(collider);
                self.stance_settle = self.stance_settle.max(0.70);
                self.step.stepping = false;
            }
        }

        out_targets
    }

    fn apply_curl_and_writhe(&self, sense: &EnvironmentSense, pose: &mut [Quat; BoneId::COUNT]) {
        let speed = sense.com_vel.length();
        let curl = (speed / 3.0).clamp(0.25, 1.0);
        let writhe = (self.time * 4.5).sin() * 0.25 * (1.0 - curl * 0.5);

        pose[BoneId::Spine as usize] = Quat::from_euler(EulerRot::YXZ, writhe, 0.55 * curl, 0.0);
        pose[BoneId::Chest as usize] = Quat::from_rotation_x(0.45 * curl);
        pose[BoneId::Head as usize] = Quat::from_rotation_x(0.55 * curl);

        // Tuck arms across chest/head to protect skull while tumbling
        pose[BoneId::LeftUpperArm as usize] = Quat::from_euler(EulerRot::YXZ, 0.85, 0.0, 0.85);
        pose[BoneId::LeftForearm as usize] = Quat::from_rotation_y(1.75);
        pose[BoneId::RightUpperArm as usize] = Quat::from_euler(EulerRot::YXZ, -0.85, 0.0, -0.85);
        pose[BoneId::RightForearm as usize] = Quat::from_rotation_y(-1.75);

        pose[BoneId::LeftThigh as usize] = Quat::from_rotation_x(-0.85 * curl + writhe);
        pose[BoneId::LeftShin as usize] = Quat::from_rotation_x(1.35 * curl);
        pose[BoneId::RightThigh as usize] = Quat::from_rotation_x(-0.85 * curl - writhe);
        pose[BoneId::RightShin as usize] = Quat::from_rotation_x(1.35 * curl);
    }

    fn arm_capacity(&self, left: bool) -> f32 {
        let bones = if left {
            [BoneId::LeftUpperArm, BoneId::LeftForearm, BoneId::LeftHand]
        } else {
            [
                BoneId::RightUpperArm,
                BoneId::RightForearm,
                BoneId::RightHand,
            ]
        };
        let remaining = bones
            .into_iter()
            .map(|bone| self.bone_injury_timer[bone as usize])
            .fold(0.0, f32::max);
        1.0 - 0.78 * (remaining / 0.35).clamp(0.0, 1.0)
    }

    fn brace_palms(
        &mut self,
        sense: &EnvironmentSense,
        pose: &mut [Quat; BoneId::COUNT],
        bodies: &mut RigidBodySet,
        chest_pos: Vec3,
        chest_rot: Quat,
        facing_rot: Quat,
        colliders: &ColliderSet,
        query_pipeline: &QueryPipeline,
        push: f32,
        dt: f32,
    ) {
        // Ground-anchored 2-bone arm IK: plant hands onto the floor to push torso up
        let up = chest_rot * Vec3::Y;
        let fwd_xz = Vec3::new(up.x, 0.0, up.z);
        let fwd_xz = if fwd_xz.length_squared() > 0.04 {
            fwd_xz.normalize()
        } else {
            facing_rot * Vec3::Z
        };
        let right_xz = Vec3::Y.cross(fwd_xz).normalize_or_zero();
        let chest_inv = chest_rot.conjugate();

        let mut capacity = [self.arm_capacity(true), self.arm_capacity(false)];
        if let GetUpPhase::SideProp { left } = self.get_up_phase {
            capacity[usize::from(!left)] = 0.0;
        }
        let total_capacity: f32 = capacity
            .iter()
            .zip(&sense.palm_contacts)
            .filter(|(_, contact)| contact.is_some())
            .map(|(strength, _)| strength)
            .sum();
        let chest_vy = bodies[self.rig.body(BoneId::Chest)].linvel().y;
        let exclude_self = |h: ColliderHandle, _: &Collider| !self.rig.contains_collider(h);
        let Some(pelvis_collider) = colliders.get(self.rig.collider(BoneId::Pelvis)) else {
            return;
        };
        let filter = QueryFilter::new()
            .groups(pelvis_collider.collision_groups())
            .exclude_sensors()
            .predicate(&exclude_self);
        for (index, (upper, forearm, hand, side)) in [
            (
                BoneId::LeftUpperArm,
                BoneId::LeftForearm,
                BoneId::LeftHand,
                -1.0,
            ),
            (
                BoneId::RightUpperArm,
                BoneId::RightForearm,
                BoneId::RightHand,
                1.0,
            ),
        ]
        .into_iter()
        .enumerate()
        {
            if capacity[index] == 0.0 {
                continue;
            }
            let shoulder = chest_pos + chest_rot * Vec3::new(side * 0.18, 0.07, 0.0);
            let palm = &bodies[self.rig.body(hand)];
            let palm_pos = na_vec_to_glam(*palm.translation());
            let clearance = bounded_config(
                self.rig.specs[hand as usize].half_extents.y,
                0.035,
                0.005,
                0.25,
            );
            let (target, normal, surface_velocity, load) =
                if let Some(contact) = sense.palm_contacts[index] {
                    let Some(surface) = colliders.get(contact.collider) else {
                        self.palm_anchors[index] = None;
                        continue;
                    };
                    let anchor = self.palm_anchors[index]
                        .filter(|anchor| anchor.collider == contact.collider)
                        .unwrap_or_else(|| PalmAnchor {
                            collider: contact.collider,
                            local_point: surface.position().inverse_transform_point(&contact.point),
                        });
                    self.palm_anchors[index] = Some(anchor);
                    let point = surface.position() * anchor.local_point;
                    let velocity = surface
                        .parent()
                        .and_then(|parent| bodies.get(parent))
                        .map_or(Vec3::ZERO, |rb| {
                            na_vec_to_glam(rb.velocity_at_point(&point))
                        });
                    let target = na_point_to_glam(point) + contact.normal * clearance;
                    let load = ((point.y + 0.55 - chest_pos.y) * 1200.0
                        - (chest_vy - velocity.y) * 140.0)
                        .clamp(0.0, 380.0)
                        * push
                        * capacity[index]
                        / total_capacity.max(1.0);
                    (target, contact.normal, velocity, load)
                } else {
                    self.palm_anchors[index] = None;
                    let reach = shoulder + fwd_xz * 0.13 + right_xz * (side * 0.04);
                    let ray = Ray::new(point![reach.x, reach.y + 0.15, reach.z], -Vector::y());
                    let Some((_, hit)) = query_pipeline
                        .cast_ray_and_get_normal(bodies, colliders, &ray, 0.80, false, filter)
                    else {
                        continue;
                    };
                    if hit.normal.y <= 0.5 {
                        continue;
                    }
                    let normal = na_vec_to_glam(hit.normal);
                    let target =
                        na_point_to_glam(ray.point_at(hit.time_of_impact)) + normal * clearance;
                    (target, normal, Vec3::ZERO, 0.0)
                };
            let pole = right_xz * side - fwd_xz;
            let (u, f) = solve_two_bone_arm_ik(shoulder, target, 0.27, 0.33, Vec3::X * side, pole);
            pose[upper as usize] = chest_inv * u;
            pose[forearm as usize] = u.conjugate() * f;
            pose[hand as usize] =
                f.conjugate() * Quat::from_rotation_arc(Vec3::Y, normal) * facing_rot;

            // Internal arm effort: the floor reacts to the palm pressing down.
            let reach = (target - palm_pos) * 380.0
                + (surface_velocity - na_vec_to_glam(*palm.linvel())) * 18.0;
            let impulse = glam_to_na_vec((reach.clamp_length_max(75.0) - normal * load) * dt);
            bodies[self.rig.body(hand)].apply_impulse(impulse, true);
            bodies[self.rig.body(BoneId::Chest)].apply_impulse(-impulse, true);
        }
    }

    fn apply_procedural_get_up(
        &mut self,
        sense: &EnvironmentSense,
        pose: &mut [Quat; BoneId::COUNT],
        dt: f32,
        bodies: &mut RigidBodySet,
        colliders: &ColliderSet,
        query_pipeline: &QueryPipeline,
    ) {
        self.get_up_phase_time += dt;

        let chest_pos = bodies
            .get(self.rig.body(BoneId::Chest))
            .map(|rb| na_vec_to_glam(rb.position().translation.vector))
            .unwrap_or(sense.pelvis_pos + Vec3::Y * 0.4);
        let chest_rot = bodies
            .get(self.rig.body(BoneId::Chest))
            .map(|rb| na_rot_to_glam(*rb.rotation()))
            .unwrap_or(sense.pelvis_rot);

        let lf_pos = bodies
            .get(self.rig.body(BoneId::LeftFoot))
            .map(|rb| na_vec_to_glam(rb.position().translation.vector))
            .unwrap_or(sense.pelvis_pos);
        let rf_pos = bodies
            .get(self.rig.body(BoneId::RightFoot))
            .map(|rb| na_vec_to_glam(rb.position().translation.vector))
            .unwrap_or(sense.pelvis_pos);
        let feet_center = (lf_pos + rf_pos) * 0.5;
        let ground_y = sense.pelvis_pos.y - sense.pelvis_ground_dist;

        let pelvis_fwd_y = (sense.pelvis_rot * Vec3::Z).y;
        let chest_fwd_y = (chest_rot * Vec3::Z).y;
        let torso_height_diff = chest_pos.y - sense.pelvis_pos.y;

        // Shortest-arc upright rotations eliminate artificial yaw spin
        let chest_cur_up = (chest_rot * Vec3::Y).normalize_or_zero();
        let pelvis_cur_up = (sense.pelvis_rot * Vec3::Y).normalize_or_zero();
        let arc_chest = if chest_cur_up.y > -0.95 {
            Quat::from_rotation_arc(chest_cur_up, Vec3::Y) * chest_rot
        } else {
            chest_rot * Quat::from_rotation_x(std::f32::consts::PI)
        };
        let arc_pelvis = if pelvis_cur_up.y > -0.95 {
            Quat::from_rotation_arc(pelvis_cur_up, Vec3::Y) * sense.pelvis_rot
        } else {
            sense.pelvis_rot * Quat::from_rotation_x(std::f32::consts::PI)
        };
        let pelvis_fwd_xz =
            Vec3::new((arc_pelvis * Vec3::Z).x, 0.0, (arc_pelvis * Vec3::Z).z).normalize_or_zero();
        let facing_rot = if pelvis_fwd_xz.length_squared() > 0.1 {
            Quat::from_rotation_y(pelvis_fwd_xz.x.atan2(pelvis_fwd_xz.z))
        } else {
            Quat::from_rotation_y(self.facing_yaw)
        };

        let smoothstep = |x: f32| -> f32 {
            let t = x.clamp(0.0, 1.0);
            t * t * (3.0 - 2.0 * t)
        };
        let lead_left = self.get_up_lead_left;
        let sign = if lead_left { 1.0f32 } else { -1.0f32 };

        let (lead_thigh, lead_shin, lead_foot, trail_thigh, trail_shin, trail_foot) = if lead_left {
            (
                BoneId::LeftThigh,
                BoneId::LeftShin,
                BoneId::LeftFoot,
                BoneId::RightThigh,
                BoneId::RightShin,
                BoneId::RightFoot,
            )
        } else {
            (
                BoneId::RightThigh,
                BoneId::RightShin,
                BoneId::RightFoot,
                BoneId::LeftThigh,
                BoneId::LeftShin,
                BoneId::LeftFoot,
            )
        };
        let lead_pos = if lead_left { lf_pos } else { rf_pos };
        let trail_pos = if lead_left { rf_pos } else { lf_pos };
        let forward = facing_rot * Vec3::Z;
        let lead_grounded = if lead_left {
            sense.left_grounded
        } else {
            sense.right_grounded
        };

        let sole_is_stable = sense.foot_contacts[usize::from(!lead_left)].is_some_and(|contact| {
            contact.can_plant_foot(
                &bodies[self.rig.body(lead_foot)],
                &colliders[self.rig.collider(lead_foot)],
                bodies,
                colliders,
            )
        });
        if self.get_up_phase == GetUpPhase::DriveToStand && !sense.standing_clearance {
            self.get_up_phase = GetUpPhase::HalfKneelPlant;
            self.get_up_phase_time = dt;
            self.get_up_stand = 0.0;
            self.transfer_time = 0.0;
            self.palm_anchors = [None; 2];
        }
        // A rotating sole can lift briefly without sliding. Give the shoe time to settle,
        // then catch the body on the hands if the front leg still cannot carry it.
        if self.get_up_phase == GetUpPhase::DriveToStand && self.get_up_stand < 0.65 {
            if sole_is_stable {
                self.unstable_foot_time = 0.0;
            } else {
                self.unstable_foot_time += dt;
            }
            if self.unstable_foot_time >= 0.10 {
                self.get_up_phase = GetUpPhase::HandsAndKnees;
                self.palm_load_time = 0.0;
                self.palm_anchors = [None; 2];
                self.get_up_phase_time = dt;
                self.get_up_stand = 0.0;
            }
        }
        let pose_blend = smoothstep(self.get_up_phase_time / 0.24);
        match self.get_up_phase {
            GetUpPhase::SideProp { left } => {
                // Fold the lower arm beneath its shoulder while the free palm reaches across.
                let (upper, forearm, side) = if left {
                    (BoneId::LeftUpperArm, BoneId::LeftForearm, -1.0)
                } else {
                    (BoneId::RightUpperArm, BoneId::RightForearm, 1.0)
                };
                self.brace_palms(
                    sense,
                    pose,
                    bodies,
                    chest_pos,
                    chest_rot,
                    facing_rot,
                    colliders,
                    query_pipeline,
                    0.55,
                    dt,
                );
                let shoulder = chest_pos + chest_rot * Vec3::new(0.18 * side, 0.07, 0.0);
                let elbow_dir = (-Vec3::Y - chest_cur_up * 0.6).normalize_or_zero();
                let upper_world =
                    Quat::from_rotation_arc(chest_rot * (Vec3::X * side), elbow_dir) * chest_rot;
                pose[upper as usize] = chest_rot.conjugate() * upper_world;
                pose[forearm as usize] = Quat::from_rotation_y(-side * 1.55);
                pose[BoneId::LeftThigh as usize] = Quat::from_rotation_x(-0.85);
                pose[BoneId::RightThigh as usize] = Quat::from_rotation_x(-0.85);
                pose[BoneId::LeftShin as usize] = Quat::from_rotation_x(1.55);
                pose[BoneId::RightShin as usize] = Quat::from_rotation_x(1.55);

                if let Some(contact) = sense.forearm_contact {
                    let spread = (shoulder.y - contact.point.y).max(0.0);
                    let force = ((0.27 - spread) * 1300.0).clamp(0.0, 240.0);
                    let impulse =
                        glam_to_na_vec(contact.normal * force * self.arm_capacity(left) * dt);
                    bodies[self.rig.body(forearm)].apply_impulse(-impulse, true);
                    bodies[self.rig.body(BoneId::Chest)].apply_impulse_at_point(
                        impulse,
                        point![shoulder.x, shoulder.y, shoulder.z],
                        true,
                    );
                    self.palm_load_time += dt;
                }
                let can_transfer =
                    self.palm_load_time >= 0.20 && sense.palm_contacts.iter().any(Option::is_some);
                // A trapped elbow or a renewed hit calls for the two-hand placement instead.
                if can_transfer || self.arm_capacity(left) < 0.65 || self.get_up_phase_time >= 0.80
                {
                    self.get_up_phase = GetUpPhase::HandsAndKnees;
                    self.get_up_phase_time = 0.0;
                    self.palm_load_time = 0.0;
                }
            }
            GetUpPhase::RollToProne => {
                self.get_up_stand = 0.0;
                // Reach across chest with one arm and tuck opposite knee to roll onto side/stomach
                pose[BoneId::Spine as usize] =
                    Quat::from_euler(EulerRot::YXZ, 0.32 * sign, 0.18, 0.0);
                pose[BoneId::Chest as usize] =
                    Quat::from_euler(EulerRot::YXZ, 0.25 * sign, 0.14, 0.0);
                pose[BoneId::Head as usize] =
                    Quat::from_euler(EulerRot::YXZ, 0.35 * sign, 0.30, 0.0);

                if lead_left {
                    pose[BoneId::LeftUpperArm as usize] =
                        Quat::from_euler(EulerRot::YXZ, 1.05, 0.0, 0.55);
                    pose[BoneId::LeftForearm as usize] = Quat::from_rotation_y(1.0);
                    pose[BoneId::RightUpperArm as usize] =
                        Quat::from_euler(EulerRot::YXZ, 0.0, 0.0, -1.38);
                    pose[BoneId::RightForearm as usize] = Quat::from_rotation_y(-0.2);
                    pose[BoneId::LeftThigh as usize] = Quat::from_rotation_x(-1.10);
                    pose[BoneId::LeftShin as usize] = Quat::from_rotation_x(1.75);
                    pose[BoneId::RightThigh as usize] = Quat::from_rotation_x(-0.10);
                    pose[BoneId::RightShin as usize] = Quat::from_rotation_x(0.20);
                } else {
                    pose[BoneId::RightUpperArm as usize] =
                        Quat::from_euler(EulerRot::YXZ, -1.05, 0.0, -0.55);
                    pose[BoneId::RightForearm as usize] = Quat::from_rotation_y(-1.0);
                    pose[BoneId::LeftUpperArm as usize] =
                        Quat::from_euler(EulerRot::YXZ, 0.0, 0.0, 1.38);
                    pose[BoneId::LeftForearm as usize] = Quat::from_rotation_y(0.2);
                    pose[BoneId::RightThigh as usize] = Quat::from_rotation_x(-1.10);
                    pose[BoneId::RightShin as usize] = Quat::from_rotation_x(1.75);
                    pose[BoneId::LeftThigh as usize] = Quat::from_rotation_x(-0.10);
                    pose[BoneId::LeftShin as usize] = Quat::from_rotation_x(0.20);
                }

                // Weight-matched dt-scaled roll along longitudinal spine axis (~2.5 rad/s)
                let spine_axis = (chest_pos - sense.pelvis_pos).normalize_or_zero();
                let roll_axis = if spine_axis.length_squared() > 0.25 {
                    spine_axis
                } else {
                    (sense.pelvis_rot * Vec3::Y).normalize_or_zero()
                };
                let target_roll = 2.5 * sign;
                for &b in &[BoneId::Pelvis, BoneId::Chest] {
                    if let Some(rb) = bodies.get_mut(self.rig.body(b)) {
                        let cur_w = na_vec_to_glam(*rb.angvel());
                        let cur_roll = cur_w.dot(roll_axis);
                        let dw = (target_roll - cur_roll).clamp(-2.5, 2.5);
                        let torque = (dw * rb.mass() * 2.2).clamp(-65.0, 65.0);
                        rb.apply_torque_impulse(glam_to_na_vec(roll_axis * (torque * dt)), true);
                    }
                }

                if (pelvis_fwd_y < 0.12 && chest_fwd_y < 0.18) || self.get_up_phase_time > 1.35 {
                    self.get_up_phase = GetUpPhase::HandsAndKnees;
                    self.get_up_phase_time = 0.0;
                }
            }

            GetUpPhase::HandsAndKnees => {
                self.get_up_stand = 0.0;
                pose[BoneId::Spine as usize] = Quat::from_rotation_x(-0.08);
                pose[BoneId::Chest as usize] = Quat::from_rotation_x(-0.08);
                pose[BoneId::Head as usize] = Quat::from_rotation_x(-0.28);

                // Asymmetric knee tuck toward crawl/half-kneel preparation
                if lead_left {
                    pose[BoneId::LeftThigh as usize] = Quat::from_rotation_x(-1.32);
                    pose[BoneId::LeftShin as usize] = Quat::from_rotation_x(2.00);
                    pose[BoneId::LeftFoot as usize] = Quat::from_rotation_x(-0.40);
                    pose[BoneId::RightThigh as usize] = Quat::from_rotation_x(-1.05);
                    pose[BoneId::RightShin as usize] = Quat::from_rotation_x(1.80);
                    pose[BoneId::RightFoot as usize] = Quat::from_rotation_x(-0.55);
                } else {
                    pose[BoneId::RightThigh as usize] = Quat::from_rotation_x(-1.32);
                    pose[BoneId::RightShin as usize] = Quat::from_rotation_x(2.00);
                    pose[BoneId::RightFoot as usize] = Quat::from_rotation_x(-0.40);
                    pose[BoneId::LeftThigh as usize] = Quat::from_rotation_x(-1.05);
                    pose[BoneId::LeftShin as usize] = Quat::from_rotation_x(1.80);
                    pose[BoneId::LeftFoot as usize] = Quat::from_rotation_x(-0.55);
                }

                let planted = sense.palm_contacts.iter().any(Option::is_some);
                let push = smoothstep(self.palm_load_time / 0.42);
                self.brace_palms(
                    sense,
                    pose,
                    bodies,
                    chest_pos,
                    chest_rot,
                    facing_rot,
                    colliders,
                    query_pipeline,
                    push,
                    dt,
                );
                if planted {
                    self.palm_load_time += dt;
                } else {
                    self.palm_load_time = (self.palm_load_time - dt).max(0.0);
                }

                // Tilt torso up to angled quadruped / kneeling crouch (~35 deg pitch) instead of snapping vertical
                apply_world_upright_torque(
                    self.rig.body(BoneId::Pelvis),
                    arc_pelvis * Quat::from_rotation_x(1.05 - 0.55 * push),
                    11.0,
                    0.92,
                    290.0,
                    0.22 + 0.63 * push,
                    dt,
                    bodies,
                );
                apply_world_upright_torque(
                    self.rig.body(BoneId::Chest),
                    arc_chest * Quat::from_rotation_x(1.16 - 0.58 * push),
                    12.0,
                    0.92,
                    300.0,
                    0.22 + 0.68 * push,
                    dt,
                    bodies,
                );

                if planted
                    && self.palm_load_time >= 0.65
                    && chest_pos.y - ground_y > 0.33
                    && torso_height_diff > 0.08
                {
                    // Use the foot already in front after an asymmetric fall.
                    let separation = (lf_pos - rf_pos).dot(forward);
                    if separation.abs() > 0.08 {
                        self.get_up_lead_left = separation > 0.0;
                    } else if sense.left_grounded != sense.right_grounded {
                        self.get_up_lead_left = sense.left_grounded;
                    }
                    self.transfer_time = 0.0;
                    self.get_up_phase = GetUpPhase::HalfKneelPlant;
                    self.get_up_phase_time = 0.0;
                }
            }

            GetUpPhase::HalfKneelPlant => {
                self.get_up_stand = 0.0;
                let blend = smoothstep(self.get_up_phase_time / 0.45);

                // Fold the back leg and make room for the lead foot.
                pose[BoneId::Spine as usize] =
                    Quat::from_euler(EulerRot::YXZ, -0.14 * sign, 0.18, 0.0);
                pose[BoneId::Chest as usize] = Quat::from_rotation_x(0.12);
                pose[BoneId::Head as usize] = Quat::from_rotation_x(-0.18);

                pose[lead_thigh as usize] =
                    Quat::from_rotation_x(-1.68 * blend - 1.15 * (1.0 - blend));
                pose[lead_shin as usize] =
                    Quat::from_rotation_x(1.25 * blend + 1.95 * (1.0 - blend));
                pose[lead_foot as usize] = Quat::from_rotation_x(-0.10);

                pose[trail_thigh as usize] =
                    Quat::from_rotation_x(-0.35 * blend - 1.10 * (1.0 - blend));
                pose[trail_shin as usize] =
                    Quat::from_rotation_x(1.62 * blend + 1.85 * (1.0 - blend));
                pose[trail_foot as usize] = Quat::from_rotation_x(-0.60);

                // Maintain the palm plant while the lead leg moves under the hips.
                let remaining_palm_load = if sense.standing_clearance {
                    1.0 - 0.55 * smoothstep(self.transfer_time / 0.30)
                } else {
                    1.0
                };
                self.brace_palms(
                    sense,
                    pose,
                    bodies,
                    chest_pos,
                    chest_rot,
                    facing_rot,
                    colliders,
                    query_pipeline,
                    remaining_palm_load,
                    dt,
                );
                apply_world_upright_torque(
                    self.rig.body(BoneId::Pelvis),
                    arc_pelvis * Quat::from_rotation_x(0.65),
                    13.0,
                    0.92,
                    340.0,
                    0.90,
                    dt,
                    bodies,
                );
                apply_world_upright_torque(
                    self.rig.body(BoneId::Chest),
                    arc_chest * Quat::from_rotation_x(0.83),
                    14.0,
                    0.92,
                    340.0,
                    0.95,
                    dt,
                    bodies,
                );

                let stagger = (lead_pos - trail_pos).dot(forward);
                // Unweight the lead shoe and slide it past the back knee before loading it.
                let reach = (0.22 - stagger).max(0.0);
                if reach > 0.0 {
                    let rel_vel = bodies[self.rig.body(lead_foot)].linvel()
                        - bodies[self.rig.body(BoneId::Pelvis)].linvel();
                    let effort = (reach * 1050.0 - na_vec_to_glam(rel_vel).dot(forward) * 42.0)
                        .clamp(0.0, 160.0);
                    let advance = glam_to_na_vec((forward + Vec3::Y * 0.72) * effort * blend * dt);
                    bodies[self.rig.body(lead_foot)].apply_impulse(advance, true);
                    bodies[self.rig.body(BoneId::Pelvis)].apply_impulse(-advance, true);
                }
                let support = Vec3::new(lead_pos.x - sense.com.x, 0.0, lead_pos.z - sense.com.z);
                let velocity = Vec3::new(
                    sense.support_relative_com_vel.x,
                    0.0,
                    sense.support_relative_com_vel.z,
                );
                if lead_grounded {
                    let shift = (support * 550.0 - velocity * 125.0).clamp_length_max(210.0);
                    bodies[self.rig.body(BoneId::Pelvis)]
                        .apply_impulse(glam_to_na_vec(shift * dt), true);
                    bodies[self.rig.body(lead_foot)]
                        .apply_impulse(glam_to_na_vec(-shift * dt), true);
                }

                // A trailing toe can touch the floor even with both knees still down.
                // Wait for a staggered base and for the chest to come over the front leg.
                let chest_ahead = (chest_pos - sense.pelvis_pos).dot(forward);
                if sole_is_stable
                    && stagger > 0.11
                    && chest_ahead > 0.08
                    && sense.palm_contacts.iter().any(Option::is_some)
                {
                    self.transfer_time += dt;
                } else {
                    self.transfer_time = 0.0;
                }
                if sense.standing_clearance
                    && self.transfer_time >= 0.30
                    && self.get_up_phase_time >= 0.65
                {
                    self.unstable_foot_time = 0.0;
                    self.kneeling_height = sense.pelvis_ground_dist;
                    self.get_up_phase = GetUpPhase::DriveToStand;
                    self.get_up_phase_time = 0.0;
                    self.get_up_stand = 0.0;
                }
            }

            GetUpPhase::DriveToStand => {
                // Start over the lead foot. The back knee leaves the floor as the hips rise.
                let height_gain = sense.pelvis_ground_dist - self.kneeling_height;
                let leg_drive = smoothstep(self.get_up_phase_time / 1.65);
                // Scale the remaining travel for actors starting from a higher kneel.
                let travel = ((0.91 - self.kneeling_height) / 0.55).clamp(0.15, 1.0);
                let trail_step = smoothstep((height_gain / travel - 0.12) / 0.38);
                let straighten = smoothstep((height_gain / travel - 0.19) / 0.36);
                self.get_up_stand = leg_drive.min(straighten);

                let step_arc = (trail_step * std::f32::consts::PI).sin();
                // Lead leg straightens from half-kneel push-off
                pose[lead_thigh as usize] =
                    Quat::from_rotation_x(-1.68 * (1.0 - leg_drive) - 0.05 * leg_drive);
                pose[lead_shin as usize] =
                    Quat::from_rotation_x(1.25 * (1.0 - leg_drive) + 0.10 * leg_drive);
                pose[lead_foot as usize] =
                    Quat::from_rotation_x(-0.10 * (1.0 - leg_drive) - 0.05 * leg_drive);

                // Trailing leg pushes off toe, swings knee slightly forward mid-step, then plants cleanly
                pose[trail_thigh as usize] = Quat::from_rotation_x(
                    -0.35 * (1.0 - trail_step) - 0.05 * trail_step - 0.32 * step_arc,
                );
                pose[trail_shin as usize] = Quat::from_rotation_x(
                    1.62 * (1.0 - trail_step) + 0.10 * trail_step + 0.30 * step_arc,
                );
                pose[trail_foot as usize] =
                    Quat::from_rotation_x(-0.60 * (1.0 - trail_step) - 0.05 * trail_step);

                // Torso uncoils behind leg drive, arms drop smoothly from forward brace to relaxed sides
                let torso_lean = 0.84 * (1.0 - straighten);
                let spine_twist = -0.14 * sign * (1.0 - straighten);
                pose[BoneId::Spine as usize] =
                    Quat::from_euler(EulerRot::YXZ, spine_twist, torso_lean * 0.5, 0.0);
                pose[BoneId::Chest as usize] = Quat::from_rotation_x(torso_lean * 0.4);
                pose[BoneId::Head as usize] =
                    Quat::from_rotation_x(-0.14 * (1.0 - straighten) + 0.02 * straighten);

                // Rest the leading hand just above the knee during the loaded part of the rise.
                // The other arm stays free to counterbalance the shift onto one leg.
                let (upper, forearm, side) = if lead_left {
                    (BoneId::LeftUpperArm, BoneId::LeftForearm, -1.0)
                } else {
                    (BoneId::RightUpperArm, BoneId::RightForearm, 1.0)
                };
                let thigh = &bodies[self.rig.body(lead_thigh)];
                let palm_target = na_vec_to_glam(*thigh.translation())
                    + na_rot_to_glam(*thigh.rotation()) * Vec3::new(0.045 * side, -0.11, 0.085);
                let shoulder = chest_pos + chest_rot * Vec3::new(0.18 * side, 0.07, 0.0);
                let (u, f) = solve_two_bone_arm_ik(
                    shoulder,
                    palm_target,
                    0.27,
                    0.33,
                    Vec3::X * side,
                    facing_rot * Vec3::new(side, 0.0, -0.5),
                );
                pose[upper as usize] =
                    (chest_rot.conjugate() * u).slerp(pose[upper as usize], straighten);
                pose[forearm as usize] =
                    (u.conjugate() * f).slerp(pose[forearm as usize], straighten);

                apply_world_upright_torque(
                    self.rig.body(BoneId::Pelvis),
                    arc_pelvis * Quat::from_rotation_x(torso_lean * 0.76),
                    14.0,
                    0.92,
                    360.0,
                    0.95,
                    dt,
                    bodies,
                );
                apply_world_upright_torque(
                    self.rig.body(BoneId::Chest),
                    arc_chest * Quat::from_rotation_x(torso_lean),
                    15.0,
                    0.92,
                    340.0,
                    0.95,
                    dt,
                    bodies,
                );
                apply_world_upright_torque(
                    self.rig.body(BoneId::Head),
                    arc_chest,
                    14.0,
                    0.90,
                    110.0,
                    0.90,
                    dt,
                    bodies,
                );

                // Weight shifts from planted lead foot -> midpoint between feet; vertical drive ONLY when grounded
                let anchor = if sense.left_grounded && sense.right_grounded {
                    lead_pos.lerp(feet_center, trail_step)
                } else {
                    sense.support_center
                };
                let anchor_base = anchor - facing_rot * Vec3::new(0.0, 0.0, 0.025);
                let com_err_xz = Vec3::new(
                    anchor_base.x - sense.com.x,
                    0.0,
                    anchor_base.z - sense.com.z,
                );
                let vel_xz = Vec3::new(
                    sense.support_relative_com_vel.x,
                    0.0,
                    sense.support_relative_com_vel.z,
                );
                let center_force = if sense.left_grounded || sense.right_grounded {
                    (com_err_xz * 650.0 - vel_xz * 140.0).clamp_length_max(320.0)
                } else {
                    Vec3::ZERO
                };

                let target_height =
                    self.kneeling_height + (0.91 - self.kneeling_height) * leg_drive;
                let y_err = target_height - sense.pelvis_ground_dist;
                // As the legs extend, approach standing height with decreasing speed.
                // Unload the legs early enough for gravity to arrest the upward motion.
                let top = smoothstep((sense.pelvis_ground_dist - 0.60) / 0.25);
                let rise_speed = sense.com_vel.y - sense.support_velocity.y;
                let speed_damping = 320.0 + 800.0 * top;
                let foot_grounded = sense.left_grounded || sense.right_grounded;
                let lift_force = if lead_grounded || (trail_step > 0.5 && foot_grounded) {
                    ((self.safe_rig_mass() * 9.81 * 0.68 + y_err * 1900.0
                        - rise_speed * speed_damping)
                        * smoothstep(self.get_up_phase_time / 0.44))
                    .clamp(0.0, 920.0)
                } else {
                    0.0
                };
                let drive = glam_to_na_vec((center_force + Vec3::Y * lift_force) * dt);
                bodies[self.rig.body(BoneId::Pelvis)].apply_impulse(drive, true);
                let lead_share = if !lead_grounded {
                    0.0
                } else if sense.left_grounded && sense.right_grounded {
                    1.0 - 0.5 * trail_step
                } else {
                    1.0
                };
                bodies[self.rig.body(lead_foot)].apply_impulse(-drive * lead_share, true);
                bodies[self.rig.body(trail_foot)].apply_impulse(-drive * (1.0 - lead_share), true);

                // If knocked back onto ground mid-rise, smoothly re-enter roll/pushup
                if sense.pelvis_up_dot < 0.28 && self.get_up_phase_time > 0.35 {
                    self.palm_load_time = 0.0;
                    self.get_up_phase = if pelvis_fwd_y > 0.15 {
                        GetUpPhase::RollToProne
                    } else {
                        GetUpPhase::HandsAndKnees
                    };
                    self.get_up_phase_time = 0.0;
                    self.get_up_stand = 0.0;
                }
            }
        }
        if pose_blend < 1.0 {
            for joint in &self.rig.joints {
                if let (Some(parent), Some(child)) = (
                    bodies.get(self.rig.body(joint.parent)),
                    bodies.get(self.rig.body(joint.child)),
                ) {
                    let local = na_rot_to_glam(parent.rotation().inverse() * child.rotation());
                    let target = &mut pose[joint.child as usize];
                    *target = local.slerp(*target, pose_blend);
                }
            }
        }
    }

    fn apply_hit_reaction_overlays(
        &self,
        sense: &EnvironmentSense,
        pose: &mut [Quat; BoneId::COUNT],
        bodies: &RigidBodySet,
    ) {
        let chest_rot = bodies
            .get(self.rig.body(BoneId::Chest))
            .map(|rb| na_rot_to_glam(*rb.rotation()))
            .unwrap_or(sense.pelvis_rot);

        for hr in &self.hit_reactions {
            let fade = (hr.remaining_secs / 0.85).clamp(0.0, 1.0) * hr.intensity;
            let local_dir = sense.pelvis_rot.conjugate() * hr.world_dir;

            // Torso arches away from bullet impact
            let arch = Quat::from_euler(
                EulerRot::YXZ,
                (-local_dir.x * 0.45 * fade).clamp(-0.5, 0.5),
                (-local_dir.z * 0.55 * fade).clamp(-0.6, 0.6),
                (local_dir.x * 0.35 * fade).clamp(-0.4, 0.4),
            );
            pose[BoneId::Spine as usize] = pose[BoneId::Spine as usize] * arch;
            pose[BoneId::Chest as usize] = pose[BoneId::Chest as usize] * arch;

            // Clutch toward torso/arm wounds with opposite or nearest hand
            if matches!(
                hr.bone,
                BoneId::Chest | BoneId::Spine | BoneId::LeftUpperArm
            ) {
                if let Some(hit_rb) = bodies.get(self.rig.body(hr.bone)) {
                    let hit_pt =
                        na_vec_to_glam(hit_rb.position().translation.vector) + hr.hit_local_offset;
                    let shoulder = bodies
                        .get(self.rig.body(BoneId::RightUpperArm))
                        .map(|rb| na_vec_to_glam(rb.position().translation.vector))
                        .unwrap_or(sense.pelvis_pos);
                    let (ru, rf) =
                        solve_two_bone_arm_ik(shoulder, hit_pt, 0.26, 0.24, Vec3::X, Vec3::Z);
                    let target_ru = chest_rot.conjugate() * ru;
                    let target_rf = ru.conjugate() * rf;
                    pose[BoneId::RightUpperArm as usize] =
                        pose[BoneId::RightUpperArm as usize].slerp(target_ru, 0.7 * fade);
                    pose[BoneId::RightForearm as usize] =
                        pose[BoneId::RightForearm as usize].slerp(target_rf, 0.7 * fade);
                }
            }
        }
    }
}

// Clear the nearest side of a rail before extending into the space above the head.
fn rail_exit_offset(
    position: Vec3,
    bounds: &rapier3d::parry::bounding_volume::Aabb,
) -> Option<Vec3> {
    let head_margin = 0.21;
    let offsets = [
        Vec3::X * (bounds.mins.x - head_margin - position.x),
        Vec3::X * (bounds.maxs.x + head_margin - position.x),
        Vec3::Z * (bounds.mins.z - head_margin - position.z),
        Vec3::Z * (bounds.maxs.z + head_margin - position.z),
    ];
    if offsets[0].x > 0.0 || offsets[1].x < 0.0 || offsets[2].z > 0.0 || offsets[3].z < 0.0 {
        return None;
    }
    offsets
        .into_iter()
        .min_by(|a, b| a.length_squared().total_cmp(&b.length_squared()))
        .filter(|offset| offset.length_squared() < 0.50 * 0.50)
}

// Find a top surface with enough clearance beyond its rim for the fingers to curl over it.
fn graspable_rim(
    collider: &Collider,
    nearest: Vec3,
    hand: Vec3,
    outward_arm: Vec3,
) -> Option<Vec3> {
    let mut inward = nearest - hand;
    inward.y = 0.0;
    if inward.length_squared() < 1e-5 {
        inward = Vec3::new(outward_arm.x, 0.0, outward_arm.z);
    }
    let inward = inward.normalize_or_zero();
    let probe = |pos: Vec3| {
        let origin = point![pos.x, nearest.y + 0.14, pos.z];
        let ray = Ray::new(origin, vector![0.0, -1.0, 0.0]);
        collider
            .shape()
            .cast_ray_and_get_normal(collider.position(), &ray, 0.24, true)
            .filter(|hit| hit.time_of_impact > 0.0 && hit.normal.y > 0.45)
            .map(|hit| na_point_to_glam(ray.point_at(hit.time_of_impact)))
    };
    let top = probe(nearest + inward * 0.01)?;
    let open_edge = [Vec3::X, Vec3::NEG_X, Vec3::Z, Vec3::NEG_Z]
        .into_iter()
        .any(|dir| probe(top + dir * 0.12).is_none());
    open_edge.then_some(top)
}

/// Default natural standing joint-local rotations relative to parent rest frames.
pub fn default_standing_local_pose() -> [Quat; BoneId::COUNT] {
    let mut pose = [Quat::IDENTITY; BoneId::COUNT];
    // Natural relaxed upright poise (arms hang naturally just outside hips, slight elbow flex)
    pose[BoneId::Head as usize] = Quat::from_rotation_x(0.02);
    pose[BoneId::LeftUpperArm as usize] = Quat::from_euler(EulerRot::YXZ, 0.03, 0.0, 1.34);
    pose[BoneId::LeftForearm as usize] = Quat::from_rotation_y(0.24);
    pose[BoneId::RightUpperArm as usize] = Quat::from_euler(EulerRot::YXZ, -0.03, 0.0, -1.34);
    pose[BoneId::RightForearm as usize] = Quat::from_rotation_y(-0.24);

    // Subtle athletic micro-flex in knees & hips for responsive balance
    pose[BoneId::LeftThigh as usize] = Quat::from_rotation_x(-0.05);
    pose[BoneId::LeftShin as usize] = Quat::from_rotation_x(0.10);
    pose[BoneId::LeftFoot as usize] = Quat::from_rotation_x(-0.05);
    pose[BoneId::RightThigh as usize] = Quat::from_rotation_x(-0.05);
    pose[BoneId::RightShin as usize] = Quat::from_rotation_x(0.10);
    pose[BoneId::RightFoot as usize] = Quat::from_rotation_x(-0.05);
    pose
}
