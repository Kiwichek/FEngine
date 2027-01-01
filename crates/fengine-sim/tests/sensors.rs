use fengine_math::Vec3;
use fengine_scene::{
    DepthCameraComponent, ImuComponent, Lidar3dComponent, PhysicsBodyType, PhysicsComponent,
    RaycastSensorComponent, SceneWorld, StateExtractorComponent,
};
use fengine_sim::{Scenario, World, FIXED_DT};

fn static_box(scene: &mut SceneWorld, name: &str, pos: Vec3, half_extents: Vec3) {
    let id = scene.spawn_node(name, None);
    scene.nodes[id].transform.translation = pos;
    scene.nodes[id].physics = Some(PhysicsComponent {
        body_type: PhysicsBodyType::Static,
        half_extents,
        restitution: 0.2,
        friction: 0.6,
        initial_velocity: Vec3::ZERO,
    });
}

#[test]
fn observation_combines_state_extractor_and_lidar() {
    let mut scene = SceneWorld::new();

    static_box(
        &mut scene,
        "Wall",
        Vec3::new(0.0, 1.0, -4.0),
        Vec3::new(2.0, 2.0, 0.5),
    );

    let target = scene.spawn_node("Target", None);
    scene.nodes[target].transform.translation = Vec3::new(3.0, 1.0, 4.0);

    let robot = scene.spawn_node("Robot", None);
    scene.nodes[robot].transform.translation = Vec3::new(0.0, 1.0, 0.0);
    scene.nodes[robot].state_extractor = Some(StateExtractorComponent {
        position: true,
        rotation: true,
        linear_velocity: true,
        angular_velocity: true,
        target: Some(target),
    });
    scene.nodes[robot].raycast_sensor = Some(RaycastSensorComponent {
        ray_count: 1,
        fov_degrees: 0.0,
        max_distance: 10.0,
        ..Default::default()
    });
    scene.rebuild_physics();

    let mut world = Scenario::from_scene(&scene).spawn().unwrap();
    let obs = world.observe(robot);
    assert_eq!(obs.len(), 3 + 4 + 3 + 3 + 4 + 1);
    assert_eq!(&obs[0..3], &[0.0, 1.0, 0.0]);
    assert_eq!(&obs[3..7], &[0.0, 0.0, 0.0, 1.0]);
    assert_eq!(&obs[7..13], &[0.0; 6]);
    assert_eq!(&obs[13..16], &[3.0, 0.0, 4.0]);
    assert!((obs[16] - 5.0).abs() < 1e-5);
    // The wall's near face is at z = -3.5 and the robot sits at z = 0.
    assert!((obs[17] - 3.5).abs() < 1e-4, "{obs:?}");

    // `observe_all` is the concatenation over sensor nodes in scene order.
    assert_eq!(world.observe_all(), obs);
}

#[test]
fn state_observation_reports_rapier_velocities_after_stepping() {
    let mut world = World::new().unwrap();
    let node = world.scene.spawn_node("Ball", None);
    world.scene.nodes[node].transform.translation = Vec3::new(0.0, 5.0, 0.0);
    world.scene.add_dynamic_box(node, Vec3::splat(0.5));
    world.scene.nodes[node].state_extractor = Some(StateExtractorComponent {
        position: true,
        rotation: false,
        linear_velocity: true,
        angular_velocity: true,
        target: None,
    });

    for _ in 0..30 {
        world.step(FIXED_DT);
    }

    let obs = world.observe(node);
    assert_eq!(obs.len(), 3 + 3 + 3);
    assert!(obs[1] < 5.0, "box should have fallen: {obs:?}");
    assert!(obs[4] < 0.0, "vy should be negative while falling: {obs:?}");
    assert!(obs[6..9].iter().all(|value| value.is_finite()));
}

#[test]
fn observe_all_skips_nodes_without_sensors_and_disabled_nodes() {
    let mut world = World::new().unwrap();

    let a = world.scene.spawn_node("A", None);
    world.scene.nodes[a].transform.translation = Vec3::new(1.0, 0.0, 0.0);
    world.scene.nodes[a].state_extractor = Some(StateExtractorComponent {
        position: true,
        rotation: false,
        linear_velocity: false,
        angular_velocity: false,
        target: None,
    });

    let b = world.scene.spawn_node("B", None);
    world.scene.nodes[b].state_extractor = Some(StateExtractorComponent::default());
    world.scene.nodes[b].enabled = false;

    let _without_sensors = world.scene.spawn_node("C", None);

    assert_eq!(world.observe_all(), vec![1.0, 0.0, 0.0]);
    assert!(world.observe(b).is_empty());
}

#[test]
fn scenario_resets_an_episode_to_the_initial_observation() {
    let mut scene = SceneWorld::new();
    let node = scene.spawn_node("Robot", None);
    scene.nodes[node].transform.translation = Vec3::new(0.0, 2.0, 0.0);
    scene.nodes[node].physics = Some(PhysicsComponent::default());
    scene.nodes[node].state_extractor = Some(StateExtractorComponent {
        position: true,
        rotation: false,
        linear_velocity: true,
        angular_velocity: false,
        target: None,
    });
    scene.rebuild_physics();

    let scenario = Scenario::from_scene(&scene);

    let mut world = scenario.spawn().unwrap();
    let start = world.observe(node);
    for _ in 0..60 {
        world.step(FIXED_DT);
    }
    let moved = world.observe(node);
    assert_ne!(start, moved);

    // Resetting an RL episode is just spawning a fresh world from the scenario.
    let reset = scenario.spawn().unwrap();
    assert_eq!(reset.observe(node), start);
}

#[test]
fn world_lidar_3d_wrapper_returns_grid_distances() {
    let mut scene = SceneWorld::new();
    static_box(
        &mut scene,
        "Wall",
        Vec3::new(0.0, 0.0, -4.0),
        Vec3::new(2.0, 2.0, 0.5),
    );
    let lidar = scene.spawn_node("Lidar", None);
    scene.nodes[lidar].lidar_3d = Some(Lidar3dComponent {
        horizontal_rays: 4,
        vertical_rings: 2,
        horizontal_fov_degrees: 360.0,
        vertical_fov_degrees: 0.0,
        max_distance: 20.0,
        origin_offset: Vec3::ZERO,
    });
    scene.rebuild_physics();

    let world = World::with_scene(scene).unwrap();
    let ranges = world.lidar_3d_distances(lidar);
    assert_eq!(ranges.len(), 4 * 2);
    assert!(ranges.iter().any(|&d| (d - 3.5).abs() < 1e-3), "{ranges:?}");
}

#[test]
fn world_depth_camera_wrapper_returns_row_major_buffer() {
    let mut scene = SceneWorld::new();
    static_box(
        &mut scene,
        "Wall",
        Vec3::new(0.0, 0.0, -4.0),
        Vec3::new(2.0, 2.0, 0.5),
    );
    let camera = scene.spawn_node("Camera", None);
    scene.nodes[camera].depth_camera = Some(DepthCameraComponent {
        width: 3,
        height: 3,
        fov_degrees: 45.0,
        max_distance: 10.0,
        origin_offset: Vec3::ZERO,
    });
    scene.rebuild_physics();

    let world = World::with_scene(scene).unwrap();
    let depth = world.depth_camera(camera);
    assert_eq!(depth.len(), 9);
    let center = depth[4];
    assert!(center > 3.0 && center < 4.5, "{depth:?}");
    assert_eq!(world.segmentation_camera(camera).len(), 9);
}

#[test]
fn world_imu_wrapper_reads_gravity_after_stepping() {
    let mut scene = SceneWorld::new();
    let node = scene.spawn_node("Imu", None);
    scene.nodes[node].physics = Some(PhysicsComponent::default());
    scene.nodes[node].imu = Some(ImuComponent::default());

    let mut world = World::with_scene(scene).unwrap();
    let reading = world.imu_reading(node).unwrap();
    assert!(
        (reading.accel - Vec3::new(0.0, -9.81, 0.0)).length() < 1e-4,
        "{reading:?}"
    );
    for _ in 0..30 {
        world.step(FIXED_DT);
    }
    let reading = world.imu_reading(node).unwrap();
    assert!(reading.accel.is_finite() && reading.gyro.is_finite());
    assert!(world.joint_state(node).is_none());
}
