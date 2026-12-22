use glam::Vec3;
use kinesis::{BehaviorPreset, BehaviorState, BoneId, KinesisCharacter, KinesisConfig};
use rapier3d::prelude::*;

struct TestWorld {
    gravity: Vector<Real>,
    integration_parameters: IntegrationParameters,
    physics_pipeline: PhysicsPipeline,
    island_manager: IslandManager,
    broad_phase: DefaultBroadPhase,
    narrow_phase: NarrowPhase,
    bodies: RigidBodySet,
    colliders: ColliderSet,
    impulse_joints: ImpulseJointSet,
    multibody_joints: MultibodyJointSet,
    ccd_solver: CCDSolver,
    query_pipeline: QueryPipeline,
}

impl TestWorld {
    fn new() -> Self {
        let mut bodies = RigidBodySet::new();
        let mut colliders = ColliderSet::new();

        // Large static ground plane at y = 0
        let ground_rb = bodies.insert(
            RigidBodyBuilder::fixed()
                .translation(vector![0.0, -0.5, 0.0])
                .build(),
        );
        colliders.insert_with_parent(
            ColliderBuilder::cuboid(30.0, 0.5, 30.0)
                .friction(1.0)
                .build(),
            ground_rb,
            &mut bodies,
        );

        let mut query_pipeline = QueryPipeline::new();
        query_pipeline.update(&colliders);

        Self {
            gravity: vector![0.0, -9.81, 0.0],
            integration_parameters: IntegrationParameters::default(),
            physics_pipeline: PhysicsPipeline::new(),
            island_manager: IslandManager::new(),
            broad_phase: DefaultBroadPhase::new(),
            narrow_phase: NarrowPhase::new(),
            bodies,
            colliders,
            impulse_joints: ImpulseJointSet::new(),
            multibody_joints: MultibodyJointSet::new(),
            ccd_solver: CCDSolver::new(),
            query_pipeline,
        }
    }

    fn step_character(&mut self, ch: &mut KinesisCharacter, frames: usize) {
        let dt = 1.0 / 60.0;
        self.integration_parameters.dt = dt;
        for _ in 0..frames {
            self.query_pipeline.update(&self.colliders);
            ch.step(
                dt,
                &mut self.bodies,
                &self.colliders,
                &mut self.impulse_joints,
                &self.query_pipeline,
            );
            self.physics_pipeline.step(
                &self.gravity,
                &self.integration_parameters,
                &mut self.island_manager,
                &mut self.broad_phase,
                &mut self.narrow_phase,
                &mut self.bodies,
                &mut self.colliders,
                &mut self.impulse_joints,
                &mut self.multibody_joints,
                &mut self.ccd_solver,
                None,
                &(),
                &(),
            );
        }
    }
}

#[test]
fn invalid_public_inputs_are_ignored_or_sanitized_without_nan_state() {
    let mut world = TestWorld::new();
    let mut config = KinesisConfig::default();
    config.muscle_strength = f32::NAN;
    config.balance_strength = f32::INFINITY;
    config.natural_frequency = f32::MAX;
    config.damping_ratio = f32::NEG_INFINITY;
    config.step_threshold = f32::NAN;
    config.grab_radius = f32::INFINITY;
    config.grab_max_hold_secs = f32::NAN;
    config.get_up_delay = f32::NEG_INFINITY;
    config.drunk_sway_intensity = f32::MAX;

    let mut character = KinesisCharacter::spawn(
        Vec3::new(f32::NAN, 0.0, f32::INFINITY),
        f32::NAN,
        config,
        &mut world.bodies,
        &mut world.colliders,
        &mut world.impulse_joints,
    );
    assert!(character
        .rig
        .bone_transforms(&world.bodies)
        .iter()
        .all(|bone| { bone.position.is_finite() && bone.rotation.is_finite() }));

    character.apply_hit_impulse(
        BoneId::Chest,
        Vec3::splat(f32::INFINITY),
        Vec3::splat(f32::NAN),
        &mut world.bodies,
    );
    character.apply_shove(Vec3::splat(f32::NAN), f32::INFINITY, &mut world.bodies);
    character.trigger_car_hit(Vec3::splat(f32::MAX), f32::MAX, &mut world.bodies);
    character.facing_yaw = f32::NAN;
    character.step(
        f32::NAN,
        &mut world.bodies,
        &world.colliders,
        &mut world.impulse_joints,
        &world.query_pipeline,
    );
    assert!(character.time == 0.0);

    for _ in 0..60 {
        world.step_character(&mut character, 1);
    }
    assert!(character.config.muscle_strength.is_finite());
    assert!(character.config.balance_strength.is_finite());
    assert!(character.config.natural_frequency <= 40.0);
    assert!(character.config.damping_ratio.is_finite());
    assert!(character.config.drunk_sway_intensity <= 3.0);
    assert!(character.facing_yaw.is_finite() && character.time.is_finite());
    assert!(character
        .rig
        .bone_transforms(&world.bodies)
        .iter()
        .all(|bone| { bone.position.is_finite() && bone.rotation.is_finite() }));
}

#[test]
fn stale_rig_handles_and_invalid_timesteps_do_not_panic_or_advance_state() {
    let mut world = TestWorld::new();
    let mut character = KinesisCharacter::spawn(
        Vec3::ZERO,
        0.0,
        KinesisConfig::default(),
        &mut world.bodies,
        &mut world.colliders,
        &mut world.impulse_joints,
    );
    let original_time = character.time;
    for dt in [0.0, -0.01, f32::NAN, f32::INFINITY, 0.2] {
        character.step(
            dt,
            &mut world.bodies,
            &world.colliders,
            &mut world.impulse_joints,
            &world.query_pipeline,
        );
        assert_eq!(character.time, original_time, "dt={dt}");
    }

    let removed = character.rig.body(BoneId::Head);
    world.bodies.remove(
        removed,
        &mut world.island_manager,
        &mut world.colliders,
        &mut world.impulse_joints,
        &mut world.multibody_joints,
        true,
    );
    character.step(
        1.0 / 60.0,
        &mut world.bodies,
        &world.colliders,
        &mut world.impulse_joints,
        &world.query_pipeline,
    );
    assert_eq!(character.state, BehaviorState::Limp);

    // Despawn is safe after the world has already removed one of the rig's bodies.
    character.rig.despawn(
        &mut world.bodies,
        &mut world.island_manager,
        &mut world.colliders,
        &mut world.impulse_joints,
        &mut world.multibody_joints,
    );
}

#[test]
fn finite_but_corrupt_rig_state_is_recovered_without_nan_propagation() {
    let mut world = TestWorld::new();
    let mut character = KinesisCharacter::spawn(
        Vec3::new(2.0, 0.0, -1.0),
        0.4,
        KinesisConfig::default(),
        &mut world.bodies,
        &mut world.colliders,
        &mut world.impulse_joints,
    );
    world.step_character(&mut character, 30);

    world.bodies[character.rig.body(BoneId::Chest)].set_linvel(vector![f32::MAX, 0.0, 0.0], true);
    world.bodies[character.rig.body(BoneId::Head)]
        .set_translation(vector![f32::NAN, 8.0, -1.0], true);
    world
        .bodies
        .propagate_modified_body_positions_to_colliders(&mut world.colliders);

    world.step_character(&mut character, 1);
    assert_eq!(character.state, BehaviorState::BalancedStanding);
    assert!(character
        .rig
        .bone_transforms(&world.bodies)
        .iter()
        .all(|bone| {
            bone.position.is_finite() && bone.rotation.is_finite() && bone.rotation.is_normalized()
        }));
    assert!(character.rig.bodies.iter().all(|handle| {
        let body = &world.bodies[*handle];
        body.linvel().x.is_finite()
            && body.linvel().y.is_finite()
            && body.linvel().z.is_finite()
            && body.angvel().x.is_finite()
            && body.angvel().y.is_finite()
            && body.angvel().z.is_finite()
    }));
}

#[test]
fn explicit_grab_release_clears_published_targets_immediately() {
    let mut world = TestWorld::new();
    let rail = world
        .bodies
        .insert(RigidBodyBuilder::fixed().translation(vector![0.52, 1.55, 0.0]));
    world.colliders.insert_with_parent(
        ColliderBuilder::cuboid(0.08, 0.08, 2.0),
        rail,
        &mut world.bodies,
    );
    let mut character = KinesisCharacter::spawn(
        Vec3::Y * 0.5,
        0.0,
        KinesisConfig::default(),
        &mut world.bodies,
        &mut world.colliders,
        &mut world.impulse_joints,
    );
    for _ in 0..90 {
        world.step_character(&mut character, 1);
        if character.state == BehaviorState::Grabbing {
            break;
        }
    }
    assert_eq!(character.state, BehaviorState::Grabbing);
    assert!(character.debug.grab_targets.iter().any(Option::is_some));

    character.release_grabs(&mut world.impulse_joints);
    assert_eq!(character.debug.grab_targets, [None, None]);
    assert_ne!(character.state, BehaviorState::Grabbing);
    assert_eq!(
        world.impulse_joints.iter().count(),
        character.rig.joints.len()
    );
}

#[test]
fn pd_and_ik_helpers_reject_invalid_values_without_non_finite_results() {
    let mut world = TestWorld::new();
    let character = KinesisCharacter::spawn(
        Vec3::ZERO,
        0.0,
        KinesisConfig::default(),
        &mut world.bodies,
        &mut world.colliders,
        &mut world.impulse_joints,
    );
    let parent = character.rig.body(BoneId::Pelvis);
    let child = character.rig.body(BoneId::Spine);
    let before = *world.bodies[child].angvel();
    kinesis::pd::apply_joint_pd_servo(
        parent,
        child,
        &character.rig.specs[BoneId::Spine as usize],
        glam::Quat::from_xyzw(f32::NAN, 0.0, 0.0, 0.0),
        f32::INFINITY,
        1.0,
        100.0,
        1.0 / 60.0,
        &mut world.bodies,
    );
    assert_eq!(*world.bodies[child].angvel(), before);

    let (upper, lower) = kinesis::pd::solve_two_bone_arm_ik(
        Vec3::ZERO,
        Vec3::splat(f32::MAX),
        0.27,
        0.33,
        Vec3::NEG_X,
        Vec3::Y,
    );
    assert!(upper.is_finite() && upper.is_normalized());
    assert!(lower.is_finite() && lower.is_normalized());
    let (upper, lower) = kinesis::pd::solve_two_bone_arm_ik(
        Vec3::ZERO,
        Vec3::Y,
        f32::NAN,
        0.33,
        Vec3::NEG_X,
        Vec3::Y,
    );
    assert_eq!(upper, glam::Quat::IDENTITY);
    assert_eq!(lower, glam::Quat::IDENTITY);

    let converted = kinesis::rig::glam_to_na_rot(glam::Quat::from_xyzw(0.0, 0.0, 0.0, 0.0));
    let converted = kinesis::rig::na_rot_to_glam(converted);
    assert_eq!(converted, glam::Quat::IDENTITY);
}

#[test]
fn two_bone_ik_stays_finite_and_normalized_over_a_deterministic_target_grid() {
    let lengths = [(0.27, 0.33), (0.4, 0.2), (0.08, 0.08), (2.0, 7.0)];
    for (upper_len, lower_len) in lengths {
        for x in -8..=8 {
            for y in -8..=8 {
                for z in -8..=8 {
                    let target = Vec3::new(x as f32 * 0.17, y as f32 * 0.13, z as f32 * 0.19);
                    let (upper, lower) = kinesis::pd::solve_two_bone_arm_ik(
                        Vec3::new(0.2, -0.1, 0.3),
                        target,
                        upper_len,
                        lower_len,
                        Vec3::NEG_X,
                        Vec3::Y,
                    );
                    assert!(upper.is_finite() && upper.is_normalized());
                    assert!(lower.is_finite() && lower.is_normalized());
                }
            }
        }
    }
}

#[test]
fn test_standing_balance_stability() {
    let mut world = TestWorld::new();
    let mut ch = KinesisCharacter::spawn(
        Vec3::ZERO,
        0.0,
        KinesisConfig::default(),
        &mut world.bodies,
        &mut world.colliders,
        &mut world.impulse_joints,
    );

    world.step_character(&mut ch, 180);

    let pelvis_rb = world.bodies.get(ch.rig.body(BoneId::Pelvis)).unwrap();
    let chest_rb = world.bodies.get(ch.rig.body(BoneId::Chest)).unwrap();
    let head_rb = world.bodies.get(ch.rig.body(BoneId::Head)).unwrap();
    let pelvis_pos = pelvis_rb.position().translation;
    let chest_up = (kinesis::rig::na_rot_to_glam(*chest_rb.rotation()) * Vec3::Y).y;
    let head_up = (kinesis::rig::na_rot_to_glam(*head_rb.rotation()) * Vec3::Y).y;
    let head_pos = head_rb.position().translation;

    let pelvis_y = pelvis_pos.y;
    assert!(
        pelvis_y > 0.72,
        "Character collapsed: pelvis_y = {pelvis_y}"
    );
    assert!(pelvis_y < 1.20, "Character exploded: pelvis_y = {pelvis_y}");
    assert!(chest_up > 0.95, "Chest slumped: chest_up.y = {chest_up}");
    assert!(head_up > 0.93, "Head drooped: head_up.y = {head_up}");
    assert!(
        (head_pos.z - pelvis_pos.z).abs() < 0.08,
        "Spine hunched forward/back: head_z={}, pelvis_z={}",
        head_pos.z,
        pelvis_pos.z
    );
    assert!(
        matches!(
            ch.state,
            BehaviorState::BalancedStanding | BehaviorState::Staggering
        ),
        "Unexpected standing state: {:?}",
        ch.state
    );

    // Also verify crisp posture at high frame rate (140 FPS like GPU editor loop)
    let dt_hi = 1.0 / 140.0;
    world.integration_parameters.dt = dt_hi;
    for _ in 0..280 {
        world.query_pipeline.update(&world.colliders);
        ch.step(
            dt_hi,
            &mut world.bodies,
            &world.colliders,
            &mut world.impulse_joints,
            &world.query_pipeline,
        );
        world.physics_pipeline.step(
            &world.gravity,
            &world.integration_parameters,
            &mut world.island_manager,
            &mut world.broad_phase,
            &mut world.narrow_phase,
            &mut world.bodies,
            &mut world.colliders,
            &mut world.impulse_joints,
            &mut world.multibody_joints,
            &mut world.ccd_solver,
            None,
            &(),
            &(),
        );
    }
    let head_hi_up = (kinesis::rig::na_rot_to_glam(
        *world
            .bodies
            .get(ch.rig.body(BoneId::Head))
            .unwrap()
            .rotation(),
    ) * Vec3::Y)
        .y;
    assert!(
        head_hi_up > 0.93,
        "Head drooped at 140 FPS: head_hi_up = {head_hi_up}"
    );
}

#[test]
fn balance_tracks_a_constant_velocity_support_without_false_recovery_steps() {
    let mut world = TestWorld::new();
    let deck = world
        .bodies
        .insert(RigidBodyBuilder::kinematic_velocity_based().translation(vector![0.0, 0.5, 0.0]));
    world.colliders.insert_with_parent(
        ColliderBuilder::cuboid(5.0, 0.2, 5.0).friction(1.0),
        deck,
        &mut world.bodies,
    );
    let mut character = KinesisCharacter::spawn(
        Vec3::Y * 0.7,
        0.0,
        KinesisConfig::default(),
        &mut world.bodies,
        &mut world.colliders,
        &mut world.impulse_joints,
    );
    world.step_character(&mut character, 180);
    assert!(character.debug.left_grounded && character.debug.right_grounded);
    let settled_state = character.state;
    assert!(matches!(
        settled_state,
        BehaviorState::BalancedStanding | BehaviorState::Staggering
    ));

    // A character already riding a deck should have almost no velocity relative to its support.
    world.bodies[deck].set_linvel(vector![1.5, 0.0, 0.0], true);
    for body in character.rig.bodies {
        world.bodies[body].set_linvel(vector![1.5, 0.0, 0.0], true);
    }
    world.step_character(&mut character, 1);

    assert!(character.debug.left_grounded && character.debug.right_grounded);
    assert!(
        (character.debug.capture_point.x - character.debug.com.x).abs() < 0.10,
        "capture point should use velocity relative to the deck: com={:?}, cp={:?}",
        character.debug.com,
        character.debug.capture_point,
    );
    assert_eq!(
        character.state, settled_state,
        "constant support motion must not change stance state or trigger a recovery step"
    );
}

#[test]
fn test_shove_triggers_stagger_and_recovery() {
    let mut world = TestWorld::new();
    let mut ch = KinesisCharacter::spawn(
        Vec3::ZERO,
        0.0,
        KinesisConfig::default(),
        &mut world.bodies,
        &mut world.colliders,
        &mut world.impulse_joints,
    );

    world.step_character(&mut ch, 30);
    ch.apply_shove(Vec3::new(1.0, 0.0, 0.5), 110.0, &mut world.bodies);
    world.step_character(&mut ch, 8);

    assert_eq!(
        ch.state,
        BehaviorState::Staggering,
        "Shove should trigger Staggering"
    );

    // Step forward to verify character stays finite and recovers or handles fall
    world.step_character(&mut ch, 180);
    let pelvis_pos = world
        .bodies
        .get(ch.rig.body(BoneId::Pelvis))
        .unwrap()
        .position()
        .translation;
    assert!(pelvis_pos.x.is_finite() && pelvis_pos.y.is_finite());
}

#[test]
fn test_airborne_brace_when_falling() {
    let mut world = TestWorld::new();
    let mut ch = KinesisCharacter::spawn(
        Vec3::new(0.0, 6.0, 0.0),
        0.0,
        KinesisConfig::default(),
        &mut world.bodies,
        &mut world.colliders,
        &mut world.impulse_joints,
    );

    world.step_character(&mut ch, 35);
    assert_eq!(ch.state, BehaviorState::AirborneBrace);
    assert!(
        ch.debug.predicted_impact.is_some(),
        "Should predict ground impact point while falling"
    );
}

#[test]
fn grab_follows_moving_rail_and_releases_when_the_collider_is_removed() {
    let mut world = TestWorld::new();
    let rail = world
        .bodies
        .insert(RigidBodyBuilder::kinematic_position_based().translation(vector![0.52, 1.55, 0.0]));
    let collider = world.colliders.insert_with_parent(
        ColliderBuilder::cuboid(0.08, 0.08, 2.0),
        rail,
        &mut world.bodies,
    );
    let mut ch = KinesisCharacter::spawn(
        Vec3::Y * 0.5,
        0.0,
        KinesisConfig::default(),
        &mut world.bodies,
        &mut world.colliders,
        &mut world.impulse_joints,
    );
    for _ in 0..90 {
        world.step_character(&mut ch, 1);
        if ch.state == BehaviorState::Grabbing {
            break;
        }
    }
    assert_eq!(ch.state, BehaviorState::Grabbing);
    let initial = ch.debug.grab_targets[1].expect("right hand on rail");
    for i in 1..=12 {
        world.bodies[rail].set_next_kinematic_translation(vector![0.52, 1.55, i as f32 * 0.01]);
        world.step_character(&mut ch, 1);
    }
    world.step_character(&mut ch, 1);
    let current = ch.debug.grab_targets[1].expect("right hand still on rail");
    assert!((current - initial - Vec3::Z * 0.12).length() < 0.005);
    world
        .colliders
        .remove(collider, &mut world.island_manager, &mut world.bodies, true);
    world.step_character(&mut ch, 2);
    assert_ne!(ch.state, BehaviorState::Grabbing);
    assert_eq!(ch.debug.grab_targets, [None, None]);
}

#[test]
fn single_hand_grip_yields_under_sustained_load() {
    for overloaded in [false, true] {
        let mut world = TestWorld::new();
        let rail = world
            .bodies
            .insert(RigidBodyBuilder::fixed().translation(vector![0.52, 4.55, 0.0]));
        world.colliders.insert_with_parent(
            ColliderBuilder::cuboid(0.08, 0.08, 2.0),
            rail,
            &mut world.bodies,
        );
        let mut ch = KinesisCharacter::spawn(
            Vec3::Y * 3.5,
            0.0,
            KinesisConfig::default(),
            &mut world.bodies,
            &mut world.colliders,
            &mut world.impulse_joints,
        );
        for _ in 0..90 {
            world.step_character(&mut ch, 1);
            if ch.state == BehaviorState::Grabbing {
                break;
            }
        }
        assert_eq!(ch.state, BehaviorState::Grabbing);
        ch.config.muscle_strength = 0.50;
        if overloaded {
            // Pull sideways on the wrist without moving the rail or removing its collider.
            world.bodies[ch.rig.body(BoneId::RightHand)]
                .add_force(vector![0.0, 0.0, ch.rig.total_mass * 9.81 * 2.6], true);
        }
        let start = ch.time;
        while ch.state == BehaviorState::Grabbing && ch.time - start < 0.65 {
            world.step_character(&mut ch, 1);
        }
        assert_eq!(
            ch.state != BehaviorState::Grabbing,
            overloaded,
            "overloaded={overloaded}, held for {} seconds",
            ch.time - start
        );
    }
}

#[test]
fn cannot_grab_a_smooth_wall_by_its_vertical_face() {
    let mut world = TestWorld::new();
    let wall = world
        .bodies
        .insert(RigidBodyBuilder::fixed().translation(vector![0.87, 3.0, 0.0]));
    world.colliders.insert_with_parent(
        ColliderBuilder::cuboid(0.08, 3.0, 2.0),
        wall,
        &mut world.bodies,
    );
    let mut ch = KinesisCharacter::spawn(
        Vec3::Y,
        0.0,
        KinesisConfig::default(),
        &mut world.bodies,
        &mut world.colliders,
        &mut world.impulse_joints,
    );
    for _ in 0..50 {
        world.step_character(&mut ch, 1);
        assert_eq!(ch.debug.grab_targets, [None, None]);
        assert_ne!(ch.state, BehaviorState::Grabbing);
    }
}

#[test]
fn airborne_arms_prepare_for_the_direction_of_travel() {
    let mut wrist_depth = Vec::new();
    for velocity_z in [3.8, -3.8] {
        let mut world = TestWorld::new();
        let mut ch = KinesisCharacter::spawn(
            Vec3::Y * 2.3,
            0.0,
            KinesisConfig::default(),
            &mut world.bodies,
            &mut world.colliders,
            &mut world.impulse_joints,
        );
        for bone in BoneId::ALL {
            world.bodies[ch.rig.body(bone)].set_linvel(vector![0.0, -1.0, velocity_z], true);
        }
        world.step_character(&mut ch, 31);
        let chest = &world.bodies[ch.rig.body(BoneId::Chest)];
        let wrist_z: f32 = [BoneId::LeftHand, BoneId::RightHand]
            .into_iter()
            .map(|hand| {
                let offset = world.bodies[ch.rig.body(hand)].translation() - chest.translation();
                (chest.rotation().inverse() * offset).z
            })
            .sum::<f32>()
            * 0.5;
        assert_eq!(ch.state, BehaviorState::AirborneBrace);
        wrist_depth.push(wrist_z);
    }
    assert!(
        wrist_depth[0] > wrist_depth[1] + 0.08,
        "wrists should reach further forward in a forward fall: {wrist_depth:?}"
    );
}

#[test]
fn lateral_fall_reaches_further_with_the_near_arm() {
    for sign in [-1.0, 1.0] {
        let mut world = TestWorld::new();
        let mut ch = KinesisCharacter::spawn(
            Vec3::Y * 2.3,
            0.0,
            KinesisConfig::default(),
            &mut world.bodies,
            &mut world.colliders,
            &mut world.impulse_joints,
        );
        for bone in BoneId::ALL {
            world.bodies[ch.rig.body(bone)].set_linvel(vector![sign * 3.8, -1.0, 0.0], true);
        }
        world.step_character(&mut ch, 31);
        let (near, far) = if sign > 0.0 {
            (BoneId::RightHand, BoneId::LeftHand)
        } else {
            (BoneId::LeftHand, BoneId::RightHand)
        };
        let chest = &world.bodies[ch.rig.body(BoneId::Chest)];
        let wrist = |bone| {
            chest.rotation().inverse()
                * (world.bodies[ch.rig.body(bone)].translation() - chest.translation())
        };
        assert_eq!(ch.state, BehaviorState::AirborneBrace);
        assert!(
            sign * (wrist(near).x + wrist(far).x) > 0.08,
            "near wrist {:?}, far wrist {:?}",
            wrist(near),
            wrist(far)
        );
    }
}

#[test]
fn test_grab_rail_when_falling_near_bar() {
    let mut world = TestWorld::new();
    // Place a static handrail right next to the character's right hand reach
    let rail_rb = world.bodies.insert(
        RigidBodyBuilder::fixed()
            .translation(vector![0.52, 1.55, 0.0])
            .build(),
    );
    world.colliders.insert_with_parent(
        ColliderBuilder::cuboid(0.08, 0.08, 2.0).build(),
        rail_rb,
        &mut world.bodies,
    );

    let mut ch = KinesisCharacter::spawn(
        Vec3::new(0.0, 0.5, 0.0),
        0.0,
        KinesisConfig::default(),
        &mut world.bodies,
        &mut world.colliders,
        &mut world.impulse_joints,
    );

    let mut saw_grab = false;
    for _ in 0..90 {
        world.step_character(&mut ch, 1);
        if ch.state == BehaviorState::Grabbing {
            saw_grab = true;
            break;
        }
    }
    assert!(
        saw_grab,
        "Character should grab nearby handrail when falling; final state={:?}",
        ch.state
    );

    // Step forward cleanly: grab should time out/release with cooldown, character drops and stands back up
    let mut dropped_and_recovered = false;
    for _ in 0..480 {
        world.step_character(&mut ch, 1);
        let py = world
            .bodies
            .get(ch.rig.body(BoneId::Pelvis))
            .unwrap()
            .position()
            .translation
            .y;
        if matches!(
            ch.state,
            BehaviorState::BalancedStanding | BehaviorState::Staggering
        ) && py > 0.72
        {
            dropped_and_recovered = true;
            break;
        }
    }
    assert!(
        dropped_and_recovered,
        "Character stayed hanging forever instead of dropping and getting up! state={:?}",
        ch.state
    );
}

#[test]
fn test_car_hit_knockdown_and_procedural_getup() {
    let mut world = TestWorld::new();
    let mut ch = KinesisCharacter::spawn(
        Vec3::ZERO,
        0.0,
        KinesisConfig::default(),
        &mut world.bodies,
        &mut world.colliders,
        &mut world.impulse_joints,
    );
    world.step_character(&mut ch, 20);

    // Hit by car
    ch.trigger_car_hit(Vec3::Z, 18.0, &mut world.bodies);

    // Track state progression across airborne / ground writhe / procedural get-up
    let mut saw_airborne_or_writhe = false;
    let mut saw_getup = false;
    for _ in 0..540 {
        world.step_character(&mut ch, 1);
        if matches!(
            ch.state,
            BehaviorState::AirborneBrace | BehaviorState::GroundedWrithe
        ) {
            saw_airborne_or_writhe = true;
        }
        if ch.state == BehaviorState::GettingUp {
            saw_getup = true;
        }
    }
    assert!(
        saw_airborne_or_writhe,
        "Car hit should knock character down; final state={:?}",
        ch.state
    );
    assert!(
        saw_getup,
        "Character should attempt procedural Get-Up after knockdown; state={:?}",
        ch.state
    );
}

#[test]
fn test_bullet_hit_reaction_and_leg_buckle() {
    let mut world = TestWorld::new();
    let mut ch = KinesisCharacter::spawn(
        Vec3::ZERO,
        0.0,
        KinesisConfig::default(),
        &mut world.bodies,
        &mut world.colliders,
        &mut world.impulse_joints,
    );
    world.step_character(&mut ch, 30);

    // Shoot left shin / knee with directional bullet impulse
    let shin_pos = {
        let p = world
            .bodies
            .get(ch.rig.body(BoneId::LeftShin))
            .unwrap()
            .position()
            .translation;
        Vec3::new(p.x, p.y, p.z)
    };
    ch.apply_hit_impulse(
        BoneId::LeftShin,
        Vec3::new(0.0, 0.0, 42.0),
        shin_pos,
        &mut world.bodies,
    );
    world.step_character(&mut ch, 45);

    // Also shoot chest laterally to trigger wound-clutch & spine arch
    let chest_pos = {
        let p = world
            .bodies
            .get(ch.rig.body(BoneId::Chest))
            .unwrap()
            .position()
            .translation;
        Vec3::new(p.x, p.y, p.z)
    };
    ch.apply_hit_impulse(
        BoneId::Chest,
        Vec3::new(35.0, 0.0, 12.0),
        chest_pos + Vec3::new(-0.08, 0.04, 0.05),
        &mut world.bodies,
    );
    world.step_character(&mut ch, 90);

    let pelvis = world
        .bodies
        .get(ch.rig.body(BoneId::Pelvis))
        .unwrap()
        .position()
        .translation;
    assert!(pelvis.x.is_finite() && pelvis.y.is_finite() && pelvis.z.is_finite());
    assert!(
        pelvis.y > 0.05 && pelvis.y < 2.0,
        "Unexpected pelvis height after hit: {}",
        pelvis.y
    );
}

#[test]
fn test_bone_transforms_and_zero_self_explosion() {
    let mut world = TestWorld::new();
    let mut ch = KinesisCharacter::spawn(
        Vec3::new(1.5, 0.0, -2.0),
        0.7,
        KinesisConfig::default(),
        &mut world.bodies,
        &mut world.colliders,
        &mut world.impulse_joints,
    );
    world.step_character(&mut ch, 120);

    let transforms = ch.rig.bone_transforms(&world.bodies);
    assert_eq!(transforms.len(), BoneId::COUNT);

    let pelvis_pos = transforms[BoneId::Pelvis as usize].position;
    for bt in &transforms {
        assert!(
            bt.position.is_finite(),
            "Non-finite position on {:?}",
            bt.bone
        );
        assert!(
            bt.rotation.is_normalized(),
            "Unnormalized rotation on {:?}",
            bt.bone
        );
        assert!(
            bt.position.distance(pelvis_pos) < 1.35,
            "Limb {:?} drifted/exploded away from pelvis: dist={}",
            bt.bone,
            bt.position.distance(pelvis_pos)
        );
    }
}

#[test]
fn test_getup_from_supine_on_back_without_hopping() {
    let mut world = TestWorld::new();
    let mut ch = KinesisCharacter::spawn(
        Vec3::ZERO,
        0.0,
        KinesisConfig::default(),
        &mut world.bodies,
        &mut world.colliders,
        &mut world.impulse_joints,
    );
    world.step_character(&mut ch, 20);

    // Knock flat backward onto his back (supine)
    ch.apply_hit_impulse(
        BoneId::Chest,
        Vec3::new(0.0, 0.0, -95.0),
        Vec3::new(0.0, 1.33, 0.0),
        &mut world.bodies,
    );
    world.step_character(&mut ch, 110);

    // Wait for auto get-up from supine and verify he stands all the way up cleanly at realistic pace
    let mut max_pelvis_y_while_lying = 0.0f32;
    let mut max_yaw_angvel = 0.0f32;
    let mut stood_up = false;
    let mut first_getup_frame: Option<usize> = None;
    let mut stood_frame: Option<usize> = None;
    for f in 0..480 {
        world.step_character(&mut ch, 1);
        let rb = world.bodies.get(ch.rig.body(BoneId::Pelvis)).unwrap();
        let py = rb.position().translation.y;
        let up_dot = (kinesis::rig::na_rot_to_glam(*rb.rotation()) * Vec3::Y).y;
        if up_dot < 0.35 {
            max_pelvis_y_while_lying = max_pelvis_y_while_lying.max(py);
        }
        if ch.state == BehaviorState::GettingUp {
            if first_getup_frame.is_none() {
                first_getup_frame = Some(f);
            }
            max_yaw_angvel = max_yaw_angvel.max(rb.angvel().y.abs());
        }
        if ch.state == BehaviorState::BalancedStanding && py > 0.72 {
            stood_up = true;
            stood_frame = Some(f);
            break;
        }
    }

    let final_py = world
        .bodies
        .get(ch.rig.body(BoneId::Pelvis))
        .unwrap()
        .position()
        .translation
        .y;
    assert!(
        max_pelvis_y_while_lying < 0.55,
        "Character hopped while lying flat on back: max_pelvis_y_while_lying={max_pelvis_y_while_lying}"
    );
    assert!(
        max_yaw_angvel < 4.5,
        "Character spun too fast during get-up: max_yaw_angvel={max_yaw_angvel}"
    );
    if let (Some(start_f), Some(end_f)) = (first_getup_frame, stood_frame) {
        let getup_secs = (end_f - start_f) as f32 / 60.0;
        assert!(
            getup_secs >= 1.2,
            "Get-up happened unrealistically fast ({getup_secs:.2}s)"
        );
    }
    assert!(
        stood_up,
        "Character failed to stand up cleanly from lying on back! final_state={:?}, final_pelvis_y={final_py}",
        ch.state
    );
}

#[test]
fn test_crouched_stooped_actor_straightens_without_jumping() {
    let mut world = TestWorld::new();
    let mut ch = KinesisCharacter::spawn(
        Vec3::ZERO,
        0.0,
        KinesisConfig::default(),
        &mut world.bodies,
        &mut world.colliders,
        &mut world.impulse_joints,
    );
    world.step_character(&mut ch, 15);

    // Push character forward into a deep stooped crouch while feet stay planted
    ch.apply_shove(Vec3::new(0.0, -0.3, 1.0), 80.0, &mut world.bodies);
    world.step_character(&mut ch, 30);

    let mut recovered = false;
    let mut max_py = 0.0f32;
    for _ in 0..420 {
        world.step_character(&mut ch, 1);
        let rb = world.bodies.get(ch.rig.body(BoneId::Pelvis)).unwrap();
        let py = rb.position().translation.y;
        max_py = max_py.max(py);
        let chest_up = (kinesis::rig::na_rot_to_glam(
            *world
                .bodies
                .get(ch.rig.body(BoneId::Chest))
                .unwrap()
                .rotation(),
        ) * Vec3::Y)
            .y;
        if ch.state == BehaviorState::BalancedStanding && py > 0.75 && chest_up > 0.90 {
            recovered = true;
            break;
        }
    }
    assert!(
        max_py < 1.15,
        "Character had to jump to stand up! max_py={max_py}"
    );
    assert!(
        recovered,
        "Character remained stuck stooped! final_state={:?}",
        ch.state
    );
}

#[test]
fn test_getup_from_prone_side_and_car_hit_reaches_standing() {
    for (label, impulse, dt) in [
        ("prone_forward", Vec3::new(0.0, 0.0, 95.0), 1.0 / 60.0),
        ("left_side_fall", Vec3::new(-95.0, 0.0, 15.0), 1.0 / 60.0),
        ("supine_30fps", Vec3::new(0.0, 0.0, -95.0), 1.0 / 30.0),
    ] {
        let mut world = TestWorld::new();
        let mut ch = KinesisCharacter::spawn(
            Vec3::ZERO,
            0.3,
            KinesisConfig::default(),
            &mut world.bodies,
            &mut world.colliders,
            &mut world.impulse_joints,
        );
        let step_n = |w: &mut TestWorld, c: &mut KinesisCharacter, frames: usize| {
            w.integration_parameters.dt = dt;
            for _ in 0..frames {
                w.query_pipeline.update(&w.colliders);
                c.step(
                    dt,
                    &mut w.bodies,
                    &w.colliders,
                    &mut w.impulse_joints,
                    &w.query_pipeline,
                );
                w.physics_pipeline.step(
                    &w.gravity,
                    &w.integration_parameters,
                    &mut w.island_manager,
                    &mut w.broad_phase,
                    &mut w.narrow_phase,
                    &mut w.bodies,
                    &mut w.colliders,
                    &mut w.impulse_joints,
                    &mut w.multibody_joints,
                    &mut w.ccd_solver,
                    None,
                    &(),
                    &(),
                );
            }
        };

        step_n(&mut world, &mut ch, 15);
        ch.apply_hit_impulse(
            BoneId::Chest,
            impulse,
            Vec3::new(0.0, 1.33, 0.0),
            &mut world.bodies,
        );

        let frames_wait = (7.0 / dt) as usize;
        let mut stood = false;
        let settle = (1.8 / dt) as usize;
        for f in 0..frames_wait {
            step_n(&mut world, &mut ch, 1);
            let py = world
                .bodies
                .get(ch.rig.body(BoneId::Pelvis))
                .unwrap()
                .position()
                .translation
                .y;
            if f > settle
                && matches!(
                    ch.state,
                    BehaviorState::BalancedStanding | BehaviorState::Staggering
                )
                && py > 0.72
            {
                stood = true;
                break;
            }
        }
        let final_py = world
            .bodies
            .get(ch.rig.body(BoneId::Pelvis))
            .unwrap()
            .position()
            .translation
            .y;
        assert!(
            stood,
            "Failed to stand cleanly in scenario '{label}': state={:?}, final_pelvis_y={final_py}",
            ch.state
        );
    }
}

#[test]
fn test_drunk_preset_staggers_without_exploding() {
    let mut world = TestWorld::new();
    let mut cfg = KinesisConfig::default();
    cfg.apply_preset(BehaviorPreset::Drunk);
    let mut ch = KinesisCharacter::spawn(
        Vec3::ZERO,
        0.0,
        cfg,
        &mut world.bodies,
        &mut world.colliders,
        &mut world.impulse_joints,
    );

    world.step_character(&mut ch, 180);
    let pelvis_y = world
        .bodies
        .get(ch.rig.body(BoneId::Pelvis))
        .unwrap()
        .position()
        .translation
        .y;
    assert!(pelvis_y.is_finite() && pelvis_y > 0.25 && pelvis_y < 1.5);
}

#[test]
fn side_getup_loads_the_lower_forearm_then_stands() {
    for (left, injured) in [(true, false), (false, false), (true, true)] {
        let mut world = TestWorld::new();
        let mut ch = KinesisCharacter::spawn(
            Vec3::ZERO,
            0.0,
            KinesisConfig::default(),
            &mut world.bodies,
            &mut world.colliders,
            &mut world.impulse_joints,
        );
        let quarter = std::f32::consts::FRAC_PI_2;
        let roll =
            Rotation::from_axis_angle(&Vector::z_axis(), if left { quarter } else { -quarter });
        for bone in BoneId::ALL {
            let rb = &mut world.bodies[ch.rig.body(bone)];
            let mut pose = *rb.position();
            if bone.is_arm() {
                // Lower the outstretched arm alongside the torso before laying it on its side.
                let side = pose.translation.x.signum();
                let shoulder = vector![side * 0.18, 1.40, 0.0];
                let fold = Rotation::from_axis_angle(&Vector::z_axis(), -side * quarter);
                pose.translation.vector = shoulder + fold * (pose.translation.vector - shoulder);
                pose.rotation = fold * pose.rotation;
            }
            pose.translation.vector = roll * pose.translation.vector + vector![0.0, 0.22, 0.0];
            pose.rotation = roll * pose.rotation;
            rb.set_position(pose, true);
        }
        world
            .bodies
            .propagate_modified_body_positions_to_colliders(&mut world.colliders);
        ch.force_get_up();
        let arm = if left {
            BoneId::LeftForearm
        } else {
            BoneId::RightForearm
        };
        if injured {
            let p = world.bodies[ch.rig.body(arm)].translation();
            ch.apply_hit_impulse(
                arm,
                Vec3::Z * 1.0,
                Vec3::new(p.x, p.y, p.z),
                &mut world.bodies,
            );
        }
        let mut supported_frames = 0;
        let mut palm_sum = 0.0;
        let mut forearm_sum = 0.0;
        let mut supported_lift = 0.0_f32;
        let mut rose = false;
        for frame in 0..600 {
            world.step_character(&mut ch, 1);
            let arm_impulse: f32 = world
                .narrow_phase
                .contact_pairs_with(ch.rig.collider(arm))
                .map(ContactPair::total_impulse_magnitude)
                .sum();
            if frame < 48 && arm_impulse * 60.0 > ch.rig.total_mass * 9.81 * 0.12 {
                supported_frames += 1;
                supported_lift = supported_lift
                    .max(world.bodies[ch.rig.body(BoneId::Chest)].translation().y - 0.22);
            }
            if frame < 48 {
                forearm_sum += arm_impulse;
                let upper_hand = if left {
                    BoneId::RightHand
                } else {
                    BoneId::LeftHand
                };
                palm_sum += world
                    .narrow_phase
                    .contact_pairs_with(ch.rig.collider(upper_hand))
                    .map(ContactPair::total_impulse_magnitude)
                    .sum::<f32>();
            }
            if ch.state == BehaviorState::BalancedStanding
                && world.bodies[ch.rig.body(BoneId::Pelvis)].translation().y > 0.75
            {
                rose = true;
                break;
            }
        }
        if injured {
            assert!(
                palm_sum > 3.0 * forearm_sum && palm_sum > 30.0,
                "healthy palm impulse {palm_sum}, injured forearm {forearm_sum}"
            );
        } else {
            assert!(supported_frames >= 6 && supported_lift > 0.035,
                "left {left}: forearm supported {supported_frames} frames, chest gain {supported_lift}");
        }
        assert!(rose, "left {left}: remained {:?}", ch.state);
    }
}

#[test]
fn test_getup_from_rest_on_floor() {
    let quarter_turn = std::f32::consts::FRAC_PI_2;
    for (angle, platform_speed, raised_side) in [
        (quarter_turn, 0.0, false),
        (-quarter_turn, 0.0, false),
        (quarter_turn, 0.35, false),
        (quarter_turn, 0.0, true),
    ] {
        let mut world = TestWorld::new();
        let platform_height = if platform_speed > 0.0 { 0.24 } else { 0.0 };
        if platform_speed > 0.0 {
            let platform = world.bodies.insert(
                RigidBodyBuilder::kinematic_velocity_based()
                    .translation(vector![0.0, platform_height - 0.12, 0.0])
                    .linvel(vector![platform_speed, 0.0, 0.0]),
            );
            world.colliders.insert_with_parent(
                ColliderBuilder::cuboid(4.0, 0.12, 4.0).friction(1.0),
                platform,
                &mut world.bodies,
            );
        }
        let step = raised_side.then(|| {
            // One palm starts on a low step while the pelvis is over the lower floor.
            world.colliders.insert(
                ColliderBuilder::cuboid(0.8, 0.035, 3.0)
                    .translation(vector![1.02, 0.035, 0.0])
                    .friction(1.0),
            )
        });
        let mut ch = KinesisCharacter::spawn(
            Vec3::ZERO,
            0.0,
            KinesisConfig::default(),
            &mut world.bodies,
            &mut world.colliders,
            &mut world.impulse_joints,
        );
        let roll = Rotation::from_axis_angle(&Vector::x_axis(), angle);
        for bone in BoneId::ALL {
            let body = &mut world.bodies[ch.rig.body(bone)];
            let mut pose = *body.position();
            pose.translation.vector =
                roll * pose.translation.vector + vector![0.0, platform_height + 0.16, 0.0];
            pose.rotation = roll * pose.rotation;
            body.set_position(pose, true);
        }
        world.step_character(&mut ch, 20);
        ch.force_get_up();
        let mut loaded_step = false;
        let mut loaded_frames = 0;
        let mut longest_load = 0;
        let mut lowest_supported_chest = f32::MAX;
        let mut supported_rise = 0.0_f32;
        let mut stable_frames = 0;
        let mut transfer_start = None;
        let mut rise_over_front_foot = 0.0_f32;
        for _ in 0..480 {
            world.step_character(&mut ch, 1);
            let pelvis = &world.bodies[ch.rig.body(BoneId::Pelvis)];
            let palm_impulse: f32 = [BoneId::LeftHand, BoneId::RightHand]
                .into_iter()
                .flat_map(|hand| world.narrow_phase.contact_pairs_with(ch.rig.collider(hand)))
                .map(ContactPair::total_impulse_magnitude)
                .sum();
            // During the knee-to-stand drive the hips rise behind the chest, with the
            // front foot carrying weight. A quick nod while still crawling doesn't count.
            let hip_height = pelvis.translation().y - platform_height;
            if ch.state == BehaviorState::GettingUp && (0.4..0.72).contains(&hip_height) {
                let forward = pelvis.rotation() * Vector::z_axis().into_inner();
                let forward = vector![forward.x, 0.0, forward.z]
                    .try_normalize(1e-5)
                    .unwrap_or_default();
                let position = |bone| world.bodies[ch.rig.body(bone)].translation();
                let stagger =
                    (position(BoneId::LeftFoot) - position(BoneId::RightFoot)).dot(&forward);
                let front = if stagger > 0.0 {
                    BoneId::LeftFoot
                } else {
                    BoneId::RightFoot
                };
                let contact_impulse: f32 = world
                    .narrow_phase
                    .contact_pairs_with(ch.rig.collider(front))
                    .map(ContactPair::total_impulse_magnitude)
                    .sum();
                let lean = (position(BoneId::Chest) - pelvis.translation()).dot(&forward);
                if lean > 0.09
                    && stagger.abs() > 0.14
                    && contact_impulse * 60.0 > ch.rig.total_mass * 9.81 * 0.18
                {
                    let start = *transfer_start.get_or_insert(hip_height);
                    rise_over_front_foot = rise_over_front_foot.max(hip_height - start);
                } else {
                    transfer_start = None;
                }
            } else {
                transfer_start = None;
            }
            if let Some(step) = step {
                loaded_step |= ch.state == BehaviorState::GettingUp
                    && [BoneId::LeftHand, BoneId::RightHand]
                        .into_iter()
                        .any(|hand| {
                            world
                                .narrow_phase
                                .contact_pair(ch.rig.collider(hand), step)
                                .is_some_and(|pair| pair.total_impulse_magnitude() > 0.15)
                        });
            }
            if ch.state == BehaviorState::GettingUp
                && palm_impulse * 60.0 > ch.rig.total_mass * 9.81 * 0.12
            {
                loaded_frames += 1;
                longest_load = longest_load.max(loaded_frames);
                let chest_y = world.bodies[ch.rig.body(BoneId::Chest)].translation().y;
                lowest_supported_chest = lowest_supported_chest.min(chest_y);
                supported_rise = supported_rise.max(chest_y - lowest_supported_chest);
            } else {
                loaded_frames = 0;
                lowest_supported_chest = f32::MAX;
            }
            assert!(
                pelvis.translation().y - platform_height < 1.05,
                "pelvis overshot standing height"
            );
            if ch.state == BehaviorState::BalancedStanding
                && pelvis.translation().y - platform_height > 0.75
            {
                stable_frames += 1;
                if stable_frames == 30 {
                    break;
                }
            } else {
                stable_frames = 0;
            }
        }
        if platform_speed == 0.0 && !raised_side {
            assert!(rise_over_front_foot >= 0.08,
                "angle {angle}: hips rose {rise_over_front_foot:.3} m while leaning over the planted front foot");
        }
        assert!(
            !raised_side || loaded_step,
            "expected a loaded palm on the step"
        );
        assert!(longest_load >= 30 && supported_rise > 0.12,
            "angle {angle}, consecutive loaded frames {longest_load}, supported chest rise {supported_rise}");
        assert_eq!(
            stable_frames, 30,
            "angle {angle}, final state {:?}",
            ch.state
        );
    }
}

#[test]
fn catches_the_body_and_replants_after_the_front_foot_slips() {
    let mut world = TestWorld::new();
    let deck = world
        .bodies
        .insert(RigidBodyBuilder::kinematic_velocity_based());
    let surface = world.colliders.insert_with_parent(
        ColliderBuilder::cuboid(5.0, 0.1, 5.0)
            .friction(1.0)
            .friction_combine_rule(CoefficientCombineRule::Min),
        deck,
        &mut world.bodies,
    );
    let mut ch = KinesisCharacter::spawn(
        Vec3::Y * 2.4,
        0.0,
        KinesisConfig::default(),
        &mut world.bodies,
        &mut world.colliders,
        &mut world.impulse_joints,
    );
    let mut slip_tick = None;
    let mut hand_load_ticks = 0;
    let mut stable_ticks = 0;
    let mut reached_floor = false;
    for tick in 0..720 {
        world.step_character(&mut ch, 1);
        let pelvis = &world.bodies[ch.rig.body(BoneId::Pelvis)];
        let hip_height = pelvis.translation().y - 0.1;
        reached_floor |= ch.state == BehaviorState::GettingUp && hip_height < 0.30;
        if slip_tick.is_none()
            && reached_floor
            && ch.state == BehaviorState::GettingUp
            && hip_height > 0.39
            && pelvis.linvel().y > 0.15
        {
            slip_tick = Some(tick);
            world.colliders[surface].set_friction(0.0);
            world.bodies[deck].set_linvel(vector![1.7, 0.0, 0.0], true);
        }
        if let Some(start) = slip_tick {
            if tick == start + 21 {
                world.bodies[deck].set_linvel(Vector::zeros(), true);
                world.colliders[surface].set_friction(1.0);
            }
            if tick > start + 10 && hip_height < 0.42 && ch.state == BehaviorState::GettingUp {
                let palm_impulse: f32 = [BoneId::LeftHand, BoneId::RightHand]
                    .iter()
                    .filter_map(|hand| {
                        world
                            .narrow_phase
                            .contact_pair(ch.rig.collider(*hand), surface)
                    })
                    .map(ContactPair::total_impulse_magnitude)
                    .sum();
                if palm_impulse > 0.12 * ch.rig.total_mass * 9.81 / 60.0 {
                    hand_load_ticks += 1;
                }
            }
            if ch.state == BehaviorState::BalancedStanding && hip_height > 0.75 {
                stable_ticks += 1;
                if stable_ticks >= 30 {
                    break;
                }
            } else {
                stable_ticks = 0;
            }
        }
    }
    assert!(
        slip_tick.is_some(),
        "the platform must move during the rise; state={:?}, hip_y={}, com={:?}, vel={:?}, time={}",
        ch.state,
        world.bodies[ch.rig.body(BoneId::Pelvis)].translation().y,
        ch.debug.com,
        ch.debug.com_vel,
        ch.time,
    );
    assert!(
        hand_load_ticks >= 12,
        "expected the palms to take weight again: {hand_load_ticks}"
    );
    assert_eq!(
        stable_ticks, 30,
        "failed to regain stance after replanting the foot"
    );
}

#[test]
fn moderate_landing_absorbs_weight_then_recovers() {
    let mut world = TestWorld::new();
    let mut ch = KinesisCharacter::spawn(
        Vec3::Y * 0.65,
        0.0,
        KinesisConfig::default(),
        &mut world.bodies,
        &mut world.colliders,
        &mut world.impulse_joints,
    );
    let mut min_pelvis = f32::MAX;
    let mut max_knee = 0.0_f32;
    for _ in 0..180 {
        world.step_character(&mut ch, 1);
        assert!(!matches!(
            ch.state,
            BehaviorState::GroundedWrithe | BehaviorState::GettingUp
        ));
        if ch.debug.left_grounded && ch.debug.right_grounded {
            let thigh = world.bodies[ch.rig.body(BoneId::LeftThigh)].rotation();
            let shin = world.bodies[ch.rig.body(BoneId::LeftShin)].rotation();
            max_knee = max_knee.max(thigh.angle_to(shin));
            min_pelvis = min_pelvis.min(world.bodies[ch.rig.body(BoneId::Pelvis)].translation().y);
        }
    }
    let standing_height = world.bodies[ch.rig.body(BoneId::Pelvis)].translation().y;
    assert!(
        max_knee > 0.65 && standing_height - min_pelvis > 0.07,
        "knee {max_knee}, compressed height {min_pelvis}, final height {standing_height}"
    );
    assert_eq!(ch.state, BehaviorState::BalancedStanding);
}

#[test]
fn impact_severity_controls_whether_the_character_falls() {
    for (height, hit, should_fall) in [
        (0.20, None, false),
        (4.0, None, true),
        (12.0, None, true),
        (0.0, Some((BoneId::Chest, 12.0)), false),
        (0.0, Some((BoneId::Chest, 55.0)), true),
        (0.0, Some((BoneId::LeftShin, 48.0)), true),
    ] {
        let mut world = TestWorld::new();
        let mut ch = KinesisCharacter::spawn(
            Vec3::Y * height,
            0.0,
            KinesisConfig::default(),
            &mut world.bodies,
            &mut world.colliders,
            &mut world.impulse_joints,
        );
        if let Some((bone, strength)) = hit {
            world.step_character(&mut ch, 30);
            let pos = world.bodies[ch.rig.body(bone)].translation();
            ch.apply_hit_impulse(
                bone,
                Vec3::Z * strength,
                Vec3::new(pos.x, pos.y, pos.z),
                &mut world.bodies,
            );
        }
        let mut fallen_frames = 0;
        for _ in 0..240 {
            world.step_character(&mut ch, 1);
            let chest = &world.bodies[ch.rig.body(BoneId::Chest)];
            if ch.state == BehaviorState::GroundedWrithe && chest.translation().y < 0.55 {
                fallen_frames += 1;
            }
        }
        assert_eq!(
            fallen_frames >= 15,
            should_fall,
            "height {height}, hit {hit:?}, floor frames {fallen_frames}"
        );
    }
}

#[test]
fn recovered_character_keeps_a_foot_planted_through_standing() {
    // Reproduce both the flat-floor drop and the raised deck in the slip preview.
    for raised_deck in [false, true] {
        let mut world = TestWorld::new();
        let height = if raised_deck { 0.1 } else { 0.0 };
        if raised_deck {
            let deck = world
                .bodies
                .insert(RigidBodyBuilder::kinematic_velocity_based());
            world.colliders.insert_with_parent(
                ColliderBuilder::cuboid(5.0, height, 5.0)
                    .friction(1.0)
                    .friction_combine_rule(CoefficientCombineRule::Min),
                deck,
                &mut world.bodies,
            );
        }
        let mut ch = KinesisCharacter::spawn(
            Vec3::Y * 2.4,
            0.0,
            KinesisConfig::default(),
            &mut world.bodies,
            &mut world.colliders,
            &mut world.impulse_joints,
        );
        let mut came_from_floor = false;
        let mut standing_tick = None;
        let mut handoff_speed = 0.0;
        let mut peak_clearance = 0.0_f32;
        let mut peak_tick = 0;
        let mut unsupported_ticks = 0;
        let mut longest_flight = 0;
        for tick in 0..900 {
            world.step_character(&mut ch, 1);
            let pelvis = &world.bodies[ch.rig.body(BoneId::Pelvis)];
            let hip_height = pelvis.translation().y - height;
            came_from_floor |= ch.state == BehaviorState::GettingUp && hip_height < 0.40;
            if !came_from_floor {
                continue;
            }

            if standing_tick.is_none()
                && hip_height > 0.75
                && matches!(
                    ch.state,
                    BehaviorState::BalancedStanding | BehaviorState::Staggering
                )
            {
                standing_tick = Some(tick);
                handoff_speed = pelvis.linvel().y;
            }
            if hip_height > 0.72 || standing_tick.is_some() {
                let mut clearance = f32::INFINITY;
                let mut load = 0.0;
                for foot in [BoneId::LeftFoot, BoneId::RightFoot] {
                    let handle = ch.rig.collider(foot);
                    clearance =
                        clearance.min(world.colliders[handle].compute_aabb().mins.y - height);
                    load += world
                        .narrow_phase
                        .contact_pairs_with(handle)
                        .map(ContactPair::total_impulse_magnitude)
                        .sum::<f32>();
                }
                if load < 0.01 {
                    if clearance > peak_clearance {
                        peak_clearance = clearance;
                        peak_tick = tick;
                    }
                    unsupported_ticks += 1;
                    longest_flight = longest_flight.max(unsupported_ticks);
                } else {
                    unsupported_ticks = 0;
                }
            }
            if standing_tick.is_some_and(|start| tick - start >= 120) {
                break;
            }
        }
        assert!(
            standing_tick.is_some(),
            "never recovered to standing; deck={raised_deck}, state={:?}, pelvis={:?}, debug={:?}, time={}",
            ch.state,
            world.bodies[ch.rig.body(BoneId::Pelvis)].translation(),
            ch.debug,
            ch.time,
        );
        assert!(peak_clearance < 0.012 && longest_flight < 4 && handoff_speed < 0.40,
            "deck={raised_deck}: soles cleared the floor by {peak_clearance:.3} m at tick {peak_tick}, unloaded for {longest_flight} ticks, handoff {standing_tick:?} at {handoff_speed:.3} m/s");
    }
}

#[test]
fn waits_below_ceiling_and_stands_when_it_is_removed() {
    let mut world = TestWorld::new();
    let ceiling = world
        .colliders
        .insert(ColliderBuilder::cuboid(2.0, 0.1, 2.0).translation(vector![0.0, 1.4, 0.0]));
    let mut character = KinesisCharacter::spawn(
        Vec3::ZERO,
        0.0,
        KinesisConfig::default(),
        &mut world.bodies,
        &mut world.colliders,
        &mut world.impulse_joints,
    );
    let roll = Rotation::from_axis_angle(&Vector::x_axis(), std::f32::consts::FRAC_PI_2);
    for bone in BoneId::ALL {
        let body = &mut world.bodies[character.rig.body(bone)];
        let mut pose = *body.position();
        pose.translation.vector = roll * pose.translation.vector + vector![0.0, 0.23, 0.0];
        pose.rotation = roll * pose.rotation;
        body.set_position(pose, true);
    }
    world.step_character(&mut character, 24);
    character.force_get_up();
    for frame in 0..540 {
        world.step_character(&mut character, 1);
        assert_ne!(character.state, BehaviorState::BalancedStanding);
        if frame > 160 {
            assert_eq!(
                character.state,
                BehaviorState::GettingUp,
                "restarted below ceiling at frame {frame}"
            );
        }
    }
    world
        .colliders
        .remove(ceiling, &mut world.island_manager, &mut world.bodies, true);
    for _ in 0..180 {
        world.step_character(&mut character, 1);
        if character.state == BehaviorState::BalancedStanding {
            return;
        }
    }
    panic!("failed to stand after ceiling was removed");
}

#[test]
fn clears_the_rail_after_releasing_it() {
    for speed in [0.0, 0.40] {
        let mut world = TestWorld::new();
        let rail = world.bodies.insert(
            RigidBodyBuilder::kinematic_position_based().translation(vector![0.52, 1.55, 0.0]),
        );
        world.colliders.insert_with_parent(
            ColliderBuilder::cuboid(0.08, 0.08, 2.0).friction(1.0),
            rail,
            &mut world.bodies,
        );
        let mut character = KinesisCharacter::spawn(
            Vec3::Y * 0.5,
            0.0,
            KinesisConfig::default(),
            &mut world.bodies,
            &mut world.colliders,
            &mut world.impulse_joints,
        );
        let mut held = false;
        let mut released_at = None;
        let mut standing_frames = 0;
        for tick in 0..360 {
            if held {
                let z = world.bodies[rail].translation().z + speed / 60.0;
                world.bodies[rail].set_next_kinematic_translation(vector![0.52, 1.55, z]);
            }
            world.step_character(&mut character, 1);
            if character.state == BehaviorState::Grabbing {
                held = true;
            } else if held {
                let release_tick = *released_at.get_or_insert(tick);
                let hip = world.bodies[character.rig.body(BoneId::Pelvis)].translation();
                if character.state == BehaviorState::BalancedStanding
                    && hip.y > 0.8
                    && (hip.x - 0.52).abs() > 0.21
                {
                    standing_frames += 1;
                    if standing_frames >= 30 {
                        break;
                    }
                } else {
                    standing_frames = 0;
                }
                if tick - release_tick >= 240 {
                    break;
                }
            }
        }
        let hip = world.bodies[character.rig.body(BoneId::Pelvis)].translation();
        assert!(
            held && released_at.is_some(),
            "rail speed {speed}: missing grab or release"
        );
        assert_eq!(
            standing_frames, 30,
            "rail speed {speed}, pelvis {hip:?}, state {:?}",
            character.state
        );
    }
}
