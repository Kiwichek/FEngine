//! `kinesis` — Real-time procedural active ragdoll & neuromuscular character physics
//! built on top of `rapier3d` and `glam`.

pub mod behaviors;
pub mod pd;
pub mod rig;

pub use behaviors::{
    BehaviorPreset, BehaviorState, HitReactionEvent, KinesisCharacter, KinesisConfig,
    KinesisDebugInfo,
};
pub use rig::{BoneId, BoneShapeSpec, BoneTransform, HumanoidRig};
