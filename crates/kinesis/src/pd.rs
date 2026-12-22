use glam::{Mat3, Quat, Vec3};
use rapier3d::prelude::*;

use crate::rig::{glam_to_na_vec, na_rot_to_glam, na_vec_to_glam, BoneShapeSpec};

fn world_inv_inertia_mat(rb: &RigidBody) -> Mat3 {
    let s = rb.mass_properties().effective_world_inv_inertia_sqrt;
    let c0 = na_vec_to_glam(s * (s * vector![1.0, 0.0, 0.0]));
    let c1 = na_vec_to_glam(s * (s * vector![0.0, 1.0, 0.0]));
    let c2 = na_vec_to_glam(s * (s * vector![0.0, 0.0, 1.0]));
    Mat3::from_cols(c0, c1, c2)
}

fn finite_quat_or_identity(q: Quat) -> Quat {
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

fn safe_normalize(v: Vec3) -> Option<Vec3> {
    if !v.is_finite() {
        return None;
    }
    let scale = v.abs().max_element();
    if scale <= f32::MIN_POSITIVE {
        return None;
    }
    let scaled = v / scale;
    let length = scaled.length();
    (length.is_finite() && length > f32::MIN_POSITIVE).then_some(scaled / length)
}

fn clamp_length(v: Vec3, max_length: f32) -> Vec3 {
    let scale = v.abs().max_element();
    if scale <= max_length {
        let length = v.length();
        if length > max_length {
            v * (max_length / length)
        } else {
            v
        }
    } else if scale > 0.0 {
        let scaled = v / scale;
        scaled * (max_length / scaled.length())
    } else {
        Vec3::ZERO
    }
}

/// Exact reduced-inertia semi-implicit Quaternion PD internal muscle servo.
///
/// Uses Rapier's actual `effective_world_inv_inertia_sqrt` for both parent and child:
/// `I_eff = (I_child^-1 + I_parent^-1)^-1`, guaranteeing zero oscillation or explosion
/// regardless of limb mass ratio (e.g. 0.6kg Hand vs 16kg Chest) while conserving
/// angular momentum (`+impulse` on child, `-impulse` on parent).
pub fn apply_joint_pd_servo(
    parent_handle: RigidBodyHandle,
    child_handle: RigidBodyHandle,
    _child_spec: &BoneShapeSpec,
    target_local_rot: Quat,
    natural_freq: f32,
    damping_ratio: f32,
    max_torque: f32,
    dt: f32,
    bodies: &mut RigidBodySet,
) {
    if !natural_freq.is_finite()
        || natural_freq <= 0.01
        || !damping_ratio.is_finite()
        || !max_torque.is_finite()
        || !dt.is_finite()
        || dt <= 0.0
        || !target_local_rot.is_finite()
    {
        return;
    }
    let natural_freq = natural_freq.min(40.0);
    let damping_ratio = damping_ratio.clamp(0.0, 3.0);
    let max_torque = max_torque.clamp(0.0, 100_000.0);
    let dt = dt.min(0.1);
    let target_local_rot = finite_quat_or_identity(target_local_rot);

    let (parent_rot, parent_angvel, parent_inv_i) = {
        let Some(p) = bodies.get(parent_handle) else {
            return;
        };
        (
            na_rot_to_glam(*p.rotation()),
            na_vec_to_glam(*p.angvel()),
            world_inv_inertia_mat(p),
        )
    };
    let (child_rot, child_angvel, child_inv_i) = {
        let Some(c) = bodies.get(child_handle) else {
            return;
        };
        (
            na_rot_to_glam(*c.rotation()),
            na_vec_to_glam(*c.angvel()),
            world_inv_inertia_mat(c),
        )
    };
    if !parent_inv_i.is_finite() || !child_inv_i.is_finite() {
        return;
    }

    let desired_world_rot = (parent_rot * target_local_rot).normalize();
    let mut q_err = desired_world_rot * child_rot.conjugate();
    if q_err.w < 0.0 {
        q_err = -q_err;
    }
    let (axis, angle) = q_err.to_axis_angle();
    let angle = if angle.is_finite() { angle } else { 0.0 };

    // Semi-implicit critically damped PD: positional stiffness supports multi-bone chains
    // while keeping relative velocity damping bounded (0..0.65) and frame-rate independent (min=0).
    let stiffness_gain = (natural_freq * 1.0).clamp(1.0, 32.0);
    let desired_rel_w = axis * (angle * stiffness_gain).clamp(-10.5, 10.5);
    let rel_w = child_angvel - parent_angvel;

    let pos_blend = (natural_freq * dt * 1.9).min(0.80);
    let damp_blend = (damping_ratio * natural_freq * dt * 1.35).min(0.65);

    let inv_i_sum = child_inv_i + parent_inv_i;
    let eff_inertia = if inv_i_sum.determinant().abs() > 1e-10 {
        inv_i_sum.inverse()
    } else {
        Mat3::IDENTITY * 0.05
    };
    if !eff_inertia.is_finite() {
        return;
    }

    let imp_pos = eff_inertia * (desired_rel_w * pos_blend) * 2.0;
    let imp_damp = eff_inertia * (-rel_w * damp_blend);
    let impulse = imp_pos + imp_damp;
    let max_imp = max_torque * dt;
    let len_sq = impulse.length_squared();
    if !impulse.is_finite() {
        return;
    }
    let impulse = if len_sq.is_finite() && len_sq <= max_imp * max_imp {
        impulse
    } else {
        clamp_length(impulse, max_imp)
    };

    let na_imp = glam_to_na_vec(impulse);
    if let Some(c) = bodies.get_mut(child_handle) {
        c.apply_torque_impulse(na_imp, true);
    }
    if let Some(p) = bodies.get_mut(parent_handle) {
        p.apply_torque_impulse(-na_imp, true);
    }
}

/// Applies an inertia-matched world-space upright alignment PD torque to a core body
/// (`Pelvis` / `Chest`), scaled by `authority` (proportional to ground contact).
pub fn apply_world_upright_torque(
    handle: RigidBodyHandle,
    target_world_rot: Quat,
    natural_freq: f32,
    damping_ratio: f32,
    max_torque: f32,
    authority: f32,
    dt: f32,
    bodies: &mut RigidBodySet,
) {
    if !authority.is_finite()
        || authority <= 0.001
        || !natural_freq.is_finite()
        || natural_freq <= 0.01
        || !damping_ratio.is_finite()
        || !max_torque.is_finite()
        || max_torque <= 0.0
        || !dt.is_finite()
        || dt <= 0.0
        || !target_world_rot.is_finite()
    {
        return;
    }
    let authority = authority.clamp(0.0, 1.0);
    let natural_freq = natural_freq.clamp(0.0, 40.0);
    let damping_ratio = damping_ratio.clamp(0.0, 3.0);
    let max_torque = max_torque.clamp(0.0, 100_000.0);
    let dt = dt.min(0.1);
    let target_world_rot = finite_quat_or_identity(target_world_rot);
    let Some(rb) = bodies.get_mut(handle) else {
        return;
    };
    let cur_rot = na_rot_to_glam(*rb.rotation());
    let angvel = na_vec_to_glam(*rb.angvel());
    let inv_i = world_inv_inertia_mat(rb);
    if !inv_i.is_finite() {
        return;
    }
    let inertia = if inv_i.determinant().abs() > 1e-10 {
        inv_i.inverse()
    } else {
        Mat3::IDENTITY * 0.1
    };
    if !inertia.is_finite() {
        return;
    }

    let mut q_err = target_world_rot.normalize() * cur_rot.conjugate();
    if q_err.w < 0.0 {
        q_err = -q_err;
    }
    let (axis, angle) = q_err.to_axis_angle();
    let angle = if angle.is_finite() { angle } else { 0.0 };

    let desired_speed = (angle * natural_freq * 0.75).clamp(0.0, 5.2);
    let desired_w = axis * desired_speed;
    let auth = authority.clamp(0.0, 1.0);
    let pos_blend = (natural_freq * dt * 1.85).min(0.80) * auth;
    let damp_blend = (damping_ratio * natural_freq * dt * 1.35).min(0.65) * auth;

    // Velocity-capped upright torque: supply torso-scale inertia (~0.45 kg*m^2 floor) to beat
    // gravity from deep forward stoops, while damping uses exact local inertia so motion stays smooth.
    let speed_along = angvel.dot(axis);
    let imp_pos = if speed_along < desired_speed {
        let deficit = desired_w - axis * speed_along.max(0.0);
        let upright_inertia = inertia + Mat3::IDENTITY * 0.45;
        upright_inertia * (deficit * pos_blend) * 2.0
    } else {
        Vec3::ZERO
    };
    let imp_damp = inertia * (-angvel * damp_blend);
    let mut impulse = imp_pos + imp_damp;
    let max_imp = max_torque * auth * dt;
    if !impulse.is_finite() {
        return;
    }
    let len_sq = impulse.length_squared();
    if len_sq > max_imp * max_imp {
        impulse = if len_sq.is_finite() {
            impulse / len_sq.sqrt() * max_imp
        } else {
            clamp_length(impulse, max_imp)
        };
    }
    rb.apply_torque_impulse(glam_to_na_vec(impulse), true);
}

/// Analytical 2-bone IK solver for arms (`UpperArm` + `Forearm` reaching toward `target_pos`).
///
/// `rest_bone_dir` is the local axis along the arm in rest pose (`-X` for left arm, `+X` for right arm).
/// Returns desired `(upper_world_rot, lower_world_rot)`.
pub fn solve_two_bone_arm_ik(
    shoulder_pos: Vec3,
    target_pos: Vec3,
    upper_len: f32,
    lower_len: f32,
    rest_bone_dir: Vec3,
    pole_hint: Vec3,
) -> (Quat, Quat) {
    if !shoulder_pos.is_finite()
        || !target_pos.is_finite()
        || !upper_len.is_finite()
        || !lower_len.is_finite()
        || !rest_bone_dir.is_finite()
        || !pole_hint.is_finite()
        || upper_len <= 1e-5
        || lower_len <= 1e-5
    {
        return (Quat::IDENTITY, Quat::IDENTITY);
    }
    let upper_len = upper_len.clamp(0.05, 100.0);
    let lower_len = lower_len.clamp(0.05, 100.0);
    let Some(rest_bone_dir) = safe_normalize(rest_bone_dir) else {
        return (Quat::IDENTITY, Quat::IDENTITY);
    };
    let to_target = target_pos - shoulder_pos;
    let Some(target_dir) = safe_normalize(to_target) else {
        return (Quat::IDENTITY, Quat::IDENTITY);
    };
    let max_reach = (upper_len + lower_len) * 0.98;
    let min_reach = (upper_len - lower_len).abs().max(0.05).min(max_reach);
    let scale = to_target.abs().max_element();
    let raw_dist = if scale > max_reach {
        max_reach
    } else {
        to_target.length()
    };
    let dist = raw_dist.clamp(min_reach, max_reach);

    let cos_alpha = ((upper_len * upper_len + dist * dist - lower_len * lower_len)
        / (2.0 * upper_len * dist))
        .clamp(-1.0, 1.0);
    let alpha = cos_alpha.acos();

    let pole_hint = safe_normalize(pole_hint).unwrap_or_else(|| target_dir.any_orthogonal_vector());
    let projected_pole = pole_hint - target_dir * pole_hint.dot(target_dir);
    let bend_dir =
        safe_normalize(projected_pole).unwrap_or_else(|| target_dir.any_orthogonal_vector());

    let Some(upper_dir) = safe_normalize(target_dir * alpha.cos() + bend_dir * alpha.sin()) else {
        return (Quat::IDENTITY, Quat::IDENTITY);
    };
    let elbow_pos = shoulder_pos + upper_dir * upper_len;
    let lower_dir = safe_normalize(target_pos - elbow_pos).unwrap_or(upper_dir);

    let upper_rot = Quat::from_rotation_arc(rest_bone_dir, upper_dir);
    let lower_rot = Quat::from_rotation_arc(rest_bone_dir, lower_dir);
    (upper_rot, lower_rot)
}

/// Projects a target into the arm's reachable range before using the established IK pose mapping.
/// This is useful for predictive impact points, which may lie far beyond either arm's reach.
pub(crate) fn solve_two_bone_arm_ik_projected(
    shoulder_pos: Vec3,
    target_pos: Vec3,
    upper_len: f32,
    lower_len: f32,
    rest_bone_dir: Vec3,
    pole_hint: Vec3,
) -> (Quat, Quat) {
    if !shoulder_pos.is_finite()
        || !target_pos.is_finite()
        || !upper_len.is_finite()
        || !lower_len.is_finite()
        || !rest_bone_dir.is_finite()
        || !pole_hint.is_finite()
        || upper_len <= 1.0e-5
        || lower_len <= 1.0e-5
    {
        return (Quat::IDENTITY, Quat::IDENTITY);
    }

    let upper_len = upper_len.clamp(0.05, 100.0);
    let lower_len = lower_len.clamp(0.05, 100.0);
    let to_target = target_pos - shoulder_pos;
    let Some(target_dir) = safe_normalize(to_target).or_else(|| safe_normalize(rest_bone_dir))
    else {
        return (Quat::IDENTITY, Quat::IDENTITY);
    };
    let max_reach = (upper_len + lower_len) * 0.98;
    let min_reach = (upper_len - lower_len).abs().max(0.05).min(max_reach);
    let scale = to_target.abs().max_element();
    let distance = if scale > max_reach {
        max_reach
    } else {
        to_target.length()
    }
    .clamp(min_reach, max_reach);
    let projected_target = shoulder_pos + target_dir * distance;

    solve_two_bone_arm_ik(
        shoulder_pos,
        projected_target,
        upper_len,
        lower_len,
        rest_bone_dir,
        pole_hint,
    )
}

#[cfg(test)]
mod tests {
    use super::solve_two_bone_arm_ik_projected;
    use glam::Vec3;

    #[test]
    fn projected_arm_ik_reaches_near_and_far_targets_within_range() {
        let shoulder = Vec3::new(-0.4, 1.2, 0.7);
        let upper_len = 0.27_f32;
        let lower_len = 0.33_f32;
        let rest_dir = Vec3::NEG_X;
        let min_reach = (upper_len - lower_len).abs().max(0.05);
        let max_reach = (upper_len + lower_len) * 0.98;

        for target in [
            shoulder + Vec3::Y * 0.001,
            shoulder + Vec3::new(2.0, 0.4, -1.0),
        ] {
            let offset = target - shoulder;
            let direction = offset.try_normalize().unwrap_or(rest_dir);
            let expected = shoulder + direction * offset.length().clamp(min_reach, max_reach);
            let (upper, lower) = solve_two_bone_arm_ik_projected(
                shoulder,
                target,
                upper_len,
                lower_len,
                rest_dir,
                Vec3::Y,
            );
            let endpoint = shoulder + upper * rest_dir * upper_len + lower * rest_dir * lower_len;

            assert!(upper.is_finite() && upper.is_normalized());
            assert!(lower.is_finite() && lower.is_normalized());
            assert!(
                endpoint.distance(expected) < 1.0e-4,
                "endpoint {endpoint:?} should reach projection {expected:?} for {target:?}"
            );
        }
    }
}
