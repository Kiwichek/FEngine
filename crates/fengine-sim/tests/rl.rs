use fengine_math::Vec3;
use fengine_scene::{PhysicsComponent, SceneWorld};
use fengine_sim::{Scenario, World, FIXED_DT};

#[test]
fn reset_episode_restores_scene_and_applies_on_reset_commands() {
    let mut scene = SceneWorld::new();
    let box_node = scene.spawn_node("Box", None);
    scene.nodes[box_node].transform.translation = Vec3::new(0.0, 5.0, 0.0);
    scene.nodes[box_node].physics = Some(PhysicsComponent::default());
    scene.rebuild_physics();

    let mut scenario = Scenario::from_scene(&scene);
    scenario.add_script_source(
        "randomize.luau",
        r#"
        function on_reset()
            -- domain randomization: scripted start height for the new episode
            engine.set_translation("Box", 0.0, 8.0, 0.0)
        end
        "#,
    );
    let mut world = scenario.spawn().unwrap();

    for _ in 0..60 {
        world.step(FIXED_DT);
    }
    assert!(world.scene.nodes[box_node].transform.translation.y < 5.0);
    assert_eq!(world.tick(), 60);

    world.reset_episode();
    assert_eq!(world.tick(), 0);
    assert_eq!(world.elapsed(), 0.0);
    let y = world.scene.nodes[box_node].transform.translation.y;
    assert!(
        (y - 8.0).abs() < 1e-4,
        "on_reset should move the box: y={y}"
    );

    // The physics body was teleported too: one step later the box falls from 8.
    world.step(FIXED_DT);
    let y = world.scene.nodes[box_node].transform.translation.y;
    assert!(y < 8.0 && y > 7.5, "y after one step = {y}");
}

#[test]
fn apply_action_drives_the_script_and_the_scene() {
    let mut scene = SceneWorld::new();
    let car = scene.spawn_node("Car", None);
    scene.nodes[car].physics = Some(PhysicsComponent::default());
    scene.rebuild_physics();

    let mut scenario = Scenario::from_scene(&scene);
    scenario.add_script_source(
        "drive.luau",
        r#"
        function apply_action(actions)
            local throttle = actions[1] or 0
            engine.set_velocity("Car", throttle, 0.0, 0.0)
            add_reward(throttle * 0.5)
            if throttle > 10 then
                finish_episode(true)
            end
        end
        "#,
    );
    let mut world = scenario.spawn().unwrap();

    world.apply_action(&[4.0]);
    assert!((world.reward() - 2.0).abs() < 1e-5);
    assert!(!world.done());

    world.step(FIXED_DT);
    assert!(world.scene.nodes[car].transform.translation.x > 0.05);

    world.apply_action(&[20.0]);
    assert!(world.done());
    assert!((world.reward() - 12.0).abs() < 1e-4);

    world.reset_episode();
    assert_eq!(world.reward(), 0.0);
    assert!(!world.done());
    assert!(world.scene.nodes[car].transform.translation.x.abs() < 1e-4);
}

#[test]
fn on_update_can_report_reward_and_finish_the_episode() {
    let mut world = World::new().unwrap();
    world
        .script
        .load_source(
            r#"
            steps = 0
            function on_update(dt)
                steps = steps + 1
                add_reward(1.0)
                if steps == 5 then
                    finish_episode(true)
                end
            end
            "#,
            "reward.luau",
        )
        .unwrap();

    for _ in 0..4 {
        world.step(FIXED_DT);
    }
    assert!((world.reward() - 4.0).abs() < 1e-6);
    assert!(!world.done());

    world.step(FIXED_DT);
    assert!((world.reward() - 5.0).abs() < 1e-6);
    assert!(world.done());

    world.reset_episode();
    assert_eq!(world.reward(), 0.0);
    assert!(!world.done());
}

#[test]
fn reset_episode_without_scripts_restores_the_initial_scene() {
    let mut scene = SceneWorld::new();
    let node = scene.spawn_node("Puck", None);
    scene.nodes[node].transform.translation = Vec3::new(1.0, 2.0, 3.0);
    scene.nodes[node].physics = Some(PhysicsComponent::default());
    scene.rebuild_physics();

    let scenario = Scenario::from_scene(&scene);
    let mut world = scenario.spawn().unwrap();
    for _ in 0..30 {
        world.step(FIXED_DT);
    }
    assert!(world.scene.nodes[node].transform.translation.y < 2.0);

    world.reset_episode();
    assert_eq!(
        world.scene.nodes[node].transform.translation,
        Vec3::new(1.0, 2.0, 3.0)
    );
    assert_eq!(world.tick(), 0);
}

#[test]
fn capture_initial_state_defines_the_reset_point() {
    let mut world = World::new().unwrap();
    let node = world.scene.spawn_node("Box", None);
    world.scene.nodes[node].transform.translation = Vec3::new(0.0, 4.0, 0.0);
    world.scene.add_dynamic_box(node, Vec3::splat(0.5));
    world.capture_initial_state();

    world.advance(1.0, FIXED_DT);
    assert!(world.scene.nodes[node].transform.translation.y < 4.0);

    world.reset_episode();
    assert_eq!(
        world.scene.nodes[node].transform.translation,
        Vec3::new(0.0, 4.0, 0.0)
    );
}
