use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use fengine_math::{Quat, Vec3};
use fengine_scene::{NodeId, PhysicsBodyType, PhysicsComponent, SceneWorld};
use fengine_sim::{Scenario, World, FIXED_DT};

/// Small deterministic scene: ground + three falling boxes.
fn demo_scene() -> SceneWorld {
    let mut scene = SceneWorld::new();

    let ground = scene.spawn_node("Ground", None);
    scene.nodes[ground].transform.translation = Vec3::new(0.0, -0.5, 0.0);
    scene.nodes[ground].physics = Some(PhysicsComponent {
        body_type: PhysicsBodyType::Static,
        half_extents: Vec3::new(10.0, 0.5, 10.0),
        restitution: 0.2,
        friction: 0.8,
        initial_velocity: Vec3::ZERO,
    });

    for (i, x) in [-2.0f32, 0.0, 2.0].into_iter().enumerate() {
        let node = scene.spawn_node(format!("Box_{i}"), None);
        scene.nodes[node].transform.translation = Vec3::new(x, 3.0 + i as f32, 0.0);
        scene.nodes[node].transform.rotation = Quat::from_rotation_y(i as f32 * 0.5);
        scene.nodes[node].physics = Some(PhysicsComponent {
            body_type: PhysicsBodyType::Dynamic,
            half_extents: Vec3::splat(0.5),
            restitution: 0.3,
            friction: 0.6,
            initial_velocity: Vec3::new(0.5, 0.0, 0.25),
        });
    }

    scene.rebuild_physics();
    scene
}

fn node_by_name(scene: &SceneWorld, name: &str) -> NodeId {
    scene
        .nodes
        .iter()
        .find(|(_, node)| node.name == name)
        .map(|(id, _)| id)
        .unwrap_or_else(|| panic!("scene has no node named {name}"))
}

fn state_digest(world: &World) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    let mut feed = |bytes: &[u8]| {
        for &byte in bytes {
            hash ^= u64::from(byte);
            hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
        }
    };
    for (_, node) in world.scene.nodes.iter() {
        let t = node.transform.translation;
        let r = node.transform.rotation;
        for value in [t.x, t.y, t.z, r.x, r.y, r.z, r.w] {
            feed(&value.to_bits().to_le_bytes());
        }
    }
    feed(&world.tick().to_le_bytes());
    feed(&world.script.tick_count.to_le_bytes());
    hash
}

#[test]
fn step_advances_physics_without_a_window_or_gpu() {
    let mut world = World::new().unwrap();
    let node = world.scene.spawn_node("FallingBox", None);
    world.scene.nodes[node].transform.translation = Vec3::new(0.0, 10.0, 0.0);
    world.scene.add_dynamic_box(node, Vec3::splat(0.5));

    let report = world.step(FIXED_DT);
    assert!(report.physics_ran);
    assert!(report.scripts_ran);
    assert!(report.animations_ran);
    assert!(!report.rejected);
    assert_eq!(report.tick, 1);
    assert_eq!(world.tick(), 1);

    world.advance(2.0, FIXED_DT);
    assert_eq!(world.tick(), 121);

    let y = world.scene.nodes[node].transform.translation.y;
    assert!(y < 9.0, "box should have fallen, y = {y}");
    assert!(y.is_finite());
    assert!((world.elapsed() - 121.0 * f64::from(FIXED_DT)).abs() < 1e-3);
}

#[test]
fn advance_runs_fixed_steps_and_rejects_invalid_arguments() {
    let mut world = World::new().unwrap();

    assert_eq!(world.advance(1.0, FIXED_DT), 60);
    assert_eq!(world.tick(), 60);

    assert_eq!(world.advance(0.0, FIXED_DT), 0);
    assert_eq!(world.advance(-1.0, FIXED_DT), 0);
    assert_eq!(world.advance(f32::NAN, FIXED_DT), 0);
    assert_eq!(world.advance(1.0, 0.0), 0);
    assert_eq!(world.advance(1.0, -FIXED_DT), 0);
    assert_eq!(world.advance(1.0, f32::INFINITY), 0);
    assert_eq!(world.tick(), 60);
}

#[test]
fn rejected_timesteps_change_nothing() {
    let mut world = World::new().unwrap();
    let node = world.scene.spawn_node("Box", None);
    world.scene.nodes[node].transform.translation = Vec3::new(0.0, 4.0, 0.0);
    world.scene.add_dynamic_box(node, Vec3::splat(0.5));

    for bad in [0.0f32, -1.0, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let report = world.step(bad);
        assert!(report.rejected, "dt {bad} should be rejected");
        assert!(!report.physics_ran);
        assert!(!report.scripts_ran);
        assert!(!report.animations_ran);
    }

    assert_eq!(world.tick(), 0);
    assert_eq!(world.elapsed(), 0.0);
    assert_eq!(
        world.scene.nodes[node].transform.translation,
        Vec3::new(0.0, 4.0, 0.0)
    );
}

#[test]
fn paused_subsystems_are_skipped_but_time_advances() {
    let mut world = World::new().unwrap();
    world
        .script
        .load_source(
            "ticks = 0\nfunction on_update(dt) ticks += 1 end",
            "count.luau",
        )
        .unwrap();
    let node = world.scene.spawn_node("Box", None);
    world.scene.nodes[node].transform.translation = Vec3::new(0.0, 4.0, 0.0);
    world.scene.add_dynamic_box(node, Vec3::splat(0.5));

    world.physics_paused = true;
    world.scripts_paused = true;
    let report = world.step(FIXED_DT);
    assert!(!report.physics_ran);
    assert!(!report.scripts_ran);
    assert!(!report.rejected);
    assert_eq!(world.script.tick_count, 0);
    assert_eq!(world.scene.nodes[node].transform.translation.y, 4.0);
    assert_eq!(world.tick(), 1);

    world.physics_paused = false;
    world.scripts_paused = false;
    let report = world.step(FIXED_DT);
    assert!(report.physics_ran);
    assert!(report.scripts_ran);
    assert_eq!(world.script.tick_count, 1);
    assert!(world.scene.nodes[node].transform.translation.y < 4.0);
}

#[test]
fn scenario_spawns_identical_independent_worlds() {
    let mut scenario = Scenario::from_scene(&demo_scene());
    scenario.add_script_source("ticks.luau", "function on_update(dt) end");

    let mut first = scenario.spawn().unwrap();
    let second = scenario.spawn().unwrap();

    for _ in 0..30 {
        first.step(FIXED_DT);
    }

    assert_eq!(first.tick(), 30);
    assert_eq!(second.tick(), 0);
    assert_eq!(first.script.tick_count, 30);
    assert_eq!(second.script.tick_count, 0);
    assert_eq!(first.scene.nodes.len(), second.scene.nodes.len());

    let first_box = node_by_name(&first.scene, "Box_0");
    let second_box = node_by_name(&second.scene, "Box_0");
    assert!(
        first.scene.nodes[first_box].transform.translation.y
            < second.scene.nodes[second_box].transform.translation.y,
        "stepping the first world must not affect the second one"
    );
    assert_eq!(
        second.scene.nodes[second_box].transform.translation,
        Vec3::new(-2.0, 3.0, 0.0)
    );
}

#[test]
fn scenario_loads_scene_and_script_from_files() {
    let unique = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir =
        std::env::temp_dir().join(format!("fengine-sim-test-{}-{unique}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let scene_path = dir.join("scene.fscene.json");
    let script_path = dir.join("main.luau");

    demo_scene().save_json(&scene_path).unwrap();
    std::fs::write(
        &script_path,
        "count = 0\nfunction on_update(dt) count += 1 end\n",
    )
    .unwrap();

    let mut scenario = Scenario::from_scene_file(&scene_path).unwrap();
    scenario.add_script_file(&script_path).unwrap();
    let mut world = scenario.spawn().unwrap();
    world.advance(1.0, FIXED_DT);

    assert_eq!(world.tick(), 60);
    assert_eq!(world.script.tick_count, 60);
    let box_node = node_by_name(&world.scene, "Box_0");
    assert!(world.scene.nodes[box_node].transform.translation.y < 3.0);

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn invalid_script_sources_fail_at_spawn_without_poisoning_the_scenario() {
    let mut scenario = Scenario::from_scene(&demo_scene());
    scenario.add_script_source("broken.luau", "this is not valid luau !!!");
    assert!(scenario.spawn().is_err());

    // The scenario is immutable: fixing the script makes the same recipe usable.
    let mut fixed = Scenario::from_scene(&demo_scene());
    fixed.add_script_source("ok.luau", "function on_update(dt) end");
    assert!(fixed.spawn().is_ok());
}

#[test]
fn world_is_send_and_parallel_instances_are_deterministic() {
    fn assert_send<T: Send>() {}
    fn assert_sync<T: Sync>() {}
    assert_send::<World>();
    assert_send::<Scenario>();
    assert_sync::<Scenario>();

    let mut scenario = Scenario::from_scene(&demo_scene());
    scenario.add_script_source("noop.luau", "function on_update(dt) end");
    let scenario = Arc::new(scenario);

    let digests: Vec<u64> = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..4)
            .map(|_| {
                let scenario = Arc::clone(&scenario);
                scope.spawn(move || {
                    let mut world = scenario.spawn().unwrap();
                    world.advance(2.0, FIXED_DT);
                    state_digest(&world)
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|handle| handle.join().unwrap())
            .collect()
    });

    assert_eq!(digests.len(), 4);
    assert!(
        digests.windows(2).all(|pair| pair[0] == pair[1]),
        "parallel worlds diverged: {digests:?}"
    );

    // A world can also be moved to another thread after being created here.
    let world = scenario.spawn().unwrap();
    let digest = std::thread::spawn(move || {
        let mut world = world;
        world.advance(2.0, FIXED_DT);
        state_digest(&world)
    })
    .join()
    .unwrap();
    assert_eq!(digest, digests[0]);
}
