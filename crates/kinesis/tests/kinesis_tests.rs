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
        let ground_rb = bodies.insert(RigidBodyBuilder::fixed().translation(vector![0.0, -0.5, 0.0]).build());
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

    let pelvis_y = world.bodies.get(ch.rig.body(BoneId::Pelvis)).unwrap().position().translation.y;
    assert!(pelvis_y > 0.72, "Character collapsed: pelvis_y = {pelvis_y}");
    assert!(pelvis_y < 1.20, "Character exploded: pelvis_y = {pelvis_y}");
    assert!(
        matches!(ch.state, BehaviorState::BalancedStanding | BehaviorState::Staggering),
        "Unexpected standing state: {:?}",
        ch.state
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

    assert_eq!(ch.state, BehaviorState::Staggering, "Shove should trigger Staggering");

    // Step forward to verify character stays finite and recovers or handles fall
    world.step_character(&mut ch, 180);
    let pelvis_pos = world.bodies.get(ch.rig.body(BoneId::Pelvis)).unwrap().position().translation;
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
    assert!(ch.debug.predicted_impact.is_some(), "Should predict ground impact point while falling");
}

#[test]
fn test_grab_rail_when_falling_near_bar() {
    let mut world = TestWorld::new();
    // Place a static handrail right next to the character's right hand reach
    let rail_rb = world.bodies.insert(RigidBodyBuilder::fixed().translation(vector![0.52, 1.55, 0.0]).build());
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
    assert!(saw_grab, "Character should grab nearby handrail when falling; final state={:?}", ch.state);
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
    for _ in 0..480 {
        world.step_character(&mut ch, 1);
        if matches!(ch.state, BehaviorState::AirborneBrace | BehaviorState::GroundedWrithe) {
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
        let p = world.bodies.get(ch.rig.body(BoneId::LeftShin)).unwrap().position().translation;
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
        let p = world.bodies.get(ch.rig.body(BoneId::Chest)).unwrap().position().translation;
        Vec3::new(p.x, p.y, p.z)
    };
    ch.apply_hit_impulse(
        BoneId::Chest,
        Vec3::new(35.0, 0.0, 12.0),
        chest_pos + Vec3::new(-0.08, 0.04, 0.05),
        &mut world.bodies,
    );
    world.step_character(&mut ch, 90);

    let pelvis = world.bodies.get(ch.rig.body(BoneId::Pelvis)).unwrap().position().translation;
    assert!(pelvis.x.is_finite() && pelvis.y.is_finite() && pelvis.z.is_finite());
    assert!(pelvis.y > 0.05 && pelvis.y < 2.0, "Unexpected pelvis height after hit: {}", pelvis.y);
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
        assert!(bt.position.is_finite(), "Non-finite position on {:?}", bt.bone);
        assert!(bt.rotation.is_normalized(), "Unnormalized rotation on {:?}", bt.bone);
        assert!(
            bt.position.distance(pelvis_pos) < 1.35,
            "Limb {:?} drifted/exploded away from pelvis: dist={}",
            bt.bone,
            bt.position.distance(pelvis_pos)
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
    let pelvis_y = world.bodies.get(ch.rig.body(BoneId::Pelvis)).unwrap().position().translation.y;
    assert!(pelvis_y.is_finite() && pelvis_y > 0.25 && pelvis_y < 1.5);
}
