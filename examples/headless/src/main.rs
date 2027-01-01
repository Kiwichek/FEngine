//! Headless FEngine simulation runner.
//!
//! Steps one or more independent copies of the same scene as fast as the CPU
//! allows — no window, no GPU, no audio. Useful for servers, CI machines and
//! AI / reinforcement-learning training loops.
//!
//! ```text
//! cargo run -p fengine-headless --release --offline -- --instances 100 --steps 600
//! cargo run -p fengine-headless --release --offline -- --scene scenes/main.fscene.json --script scripts/main.luau --instances 16
//! ```

use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use fengine_math::{Quat, Vec3};
use fengine_scene::{
    PhysicsBodyType, PhysicsComponent, RaycastSensorComponent, SceneWorld, StateExtractorComponent,
};
use fengine_sim::{Scenario, World};

const DEMO_SCRIPT: &str = include_str!("../scripts/demo.luau");

const USAGE: &str = "\
fengine-headless - FEngine headless simulation runner

USAGE:
    fengine-headless [OPTIONS]

OPTIONS:
    --scene <PATH>       Scene JSON file saved by the Editor
                         (default: built-in demo scene)
    --script <PATH>      Luau entry script (default: built-in demo script;
                         none is loaded when --scene is given without --script)
    --instances <N>      Independent worlds to simulate (default: 1)
    --steps <N>          Simulation steps per world (default: 600)
    --dt <SECONDS>       Fixed timestep in seconds (default: 0.016666668)
    --threads <N>        Worker threads (default: logical CPU count)
    -h, --help           Show this help
";

struct Options {
    scene: Option<PathBuf>,
    script: Option<PathBuf>,
    instances: usize,
    steps: u64,
    dt: f32,
    threads: usize,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            scene: None,
            script: None,
            instances: 1,
            steps: 600,
            dt: 1.0 / 60.0,
            threads: std::thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(1),
        }
    }
}

/// `Ok(None)` means `--help` was requested.
fn parse_options() -> Result<Option<Options>, String> {
    let mut options = Options::default();
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "-h" | "--help" => return Ok(None),
            "--scene" => {
                options.scene = Some(PathBuf::from(take_value(&mut args, "--scene")?));
            }
            "--script" => {
                options.script = Some(PathBuf::from(take_value(&mut args, "--script")?));
            }
            "--instances" => {
                let raw = take_value(&mut args, "--instances")?;
                options.instances = raw
                    .parse()
                    .map_err(|_| format!("invalid --instances value: {raw}"))?;
                if options.instances == 0 {
                    return Err("--instances must be at least 1".into());
                }
            }
            "--steps" => {
                let raw = take_value(&mut args, "--steps")?;
                options.steps = raw
                    .parse()
                    .map_err(|_| format!("invalid --steps value: {raw}"))?;
                if options.steps == 0 {
                    return Err("--steps must be at least 1".into());
                }
            }
            "--dt" => {
                let raw = take_value(&mut args, "--dt")?;
                let dt: f32 = raw
                    .parse()
                    .map_err(|_| format!("invalid --dt value: {raw}"))?;
                if !dt.is_finite() || dt <= 0.0 {
                    return Err("--dt must be a finite positive number".into());
                }
                options.dt = dt;
            }
            "--threads" => {
                let raw = take_value(&mut args, "--threads")?;
                options.threads = raw
                    .parse()
                    .map_err(|_| format!("invalid --threads value: {raw}"))?;
                if options.threads == 0 {
                    return Err("--threads must be at least 1".into());
                }
            }
            other => return Err(format!("unknown argument: {other}")),
        }
    }
    Ok(Some(options))
}

fn take_value(args: &mut impl Iterator<Item = String>, flag: &str) -> Result<String, String> {
    args.next()
        .ok_or_else(|| format!("missing value for {flag}"))
}

/// Built-in demo scene: a static ground plane and eight falling boxes.
fn demo_scene() -> SceneWorld {
    let mut scene = SceneWorld::new();

    let ground = scene.spawn_node("Ground", None);
    scene.nodes[ground].transform.translation = Vec3::new(0.0, -0.5, 0.0);
    scene.nodes[ground].physics = Some(PhysicsComponent {
        body_type: PhysicsBodyType::Static,
        half_extents: Vec3::new(12.0, 0.5, 12.0),
        restitution: 0.2,
        friction: 0.8,
        initial_velocity: Vec3::ZERO,
    });

    for i in 0..8 {
        let node = scene.spawn_node(format!("Box_{i}"), None);
        let angle = i as f32 * 0.45;
        scene.nodes[node].transform.translation =
            Vec3::new(-5.0 + i as f32 * 1.4, 2.0 + i as f32 * 0.35, 0.0);
        scene.nodes[node].transform.rotation = Quat::from_rotation_y(angle);
        scene.nodes[node].physics = Some(PhysicsComponent {
            body_type: PhysicsBodyType::Dynamic,
            half_extents: Vec3::splat(0.5),
            restitution: 0.3,
            friction: 0.6,
            initial_velocity: Vec3::new(angle.sin() * 0.5, 0.0, angle.cos() * 0.5),
        });
        if i == 0 {
            // The first box carries a small lidar + state extractor, so the
            // demo also produces a neural-network-ready observation vector.
            scene.nodes[node].raycast_sensor = Some(RaycastSensorComponent {
                ray_count: 5,
                fov_degrees: 120.0,
                max_distance: 20.0,
                // Look towards the other boxes (local forward is -Z).
                yaw_degrees: -90.0,
                ..Default::default()
            });
            scene.nodes[node].state_extractor = Some(StateExtractorComponent::default());
        }
    }

    scene.rebuild_physics();
    scene
}

fn build_scenario(options: &Options) -> Result<Scenario, String> {
    match (&options.scene, &options.script) {
        (Some(scene_path), script_path) => {
            let mut scenario = Scenario::from_scene_file(scene_path).map_err(|e| e.to_string())?;
            if let Some(script_path) = script_path {
                scenario
                    .add_script_file(script_path)
                    .map_err(|e| e.to_string())?;
            }
            Ok(scenario)
        }
        (None, Some(script_path)) => {
            let mut scenario = Scenario::from_scene(&demo_scene());
            scenario
                .add_script_file(script_path)
                .map_err(|e| e.to_string())?;
            Ok(scenario)
        }
        (None, None) => {
            Ok(Scenario::from_scene(&demo_scene()).with_script_source("demo.luau", DEMO_SCRIPT))
        }
    }
}

struct InstanceResult {
    index: usize,
    digest: u64,
    nodes: usize,
    script_ticks: u64,
    first_transforms: Vec<(String, [f32; 3])>,
    first_observation: Vec<f32>,
}

fn run_instance(
    scenario: &Scenario,
    index: usize,
    steps: u64,
    dt: f32,
) -> Result<InstanceResult, String> {
    let mut world = scenario.spawn().map_err(|e| e.to_string())?;
    for _ in 0..steps {
        world.step(dt);
    }

    let (first_transforms, first_observation) = if index == 0 {
        let transforms = world
            .scene
            .nodes
            .iter()
            .filter(|(id, _)| *id != world.scene.root)
            .take(4)
            .map(|(_, node)| {
                let t = node.transform.translation;
                (node.name.clone(), [t.x, t.y, t.z])
            })
            .collect();
        (transforms, world.observe_all())
    } else {
        (Vec::new(), Vec::new())
    };

    Ok(InstanceResult {
        index,
        digest: state_digest(&world),
        nodes: world.scene.nodes.len(),
        script_ticks: world.script.tick_count,
        first_transforms,
        first_observation,
    })
}

fn fnv1a(mut hash: u64, bytes: &[u8]) -> u64 {
    for &byte in bytes {
        hash ^= u64::from(byte);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash
}

/// Stable fingerprint of the whole simulation state, used to verify that every
/// instance ended in the same place (i.e. the simulation is deterministic).
fn state_digest(world: &World) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325;
    for (_, node) in world.scene.nodes.iter() {
        hash = fnv1a(hash, node.name.as_bytes());
        let t = node.transform.translation;
        let r = node.transform.rotation;
        for value in [t.x, t.y, t.z, r.x, r.y, r.z, r.w] {
            hash = fnv1a(hash, &value.to_bits().to_le_bytes());
        }
    }
    hash = fnv1a(hash, &world.tick().to_le_bytes());
    fnv1a(hash, &world.script.tick_count.to_le_bytes())
}

fn main() -> ExitCode {
    let options = match parse_options() {
        Ok(Some(options)) => options,
        Ok(None) => {
            print!("{USAGE}");
            return ExitCode::SUCCESS;
        }
        Err(err) => {
            eprintln!("error: {err}\n\n{USAGE}");
            return ExitCode::from(2);
        }
    };

    // Script logs go through `log::info!`; keep the default quiet and let
    // `RUST_LOG=info` opt in (useful to see a heartbeat from every world).
    env_logger::Builder::from_env(env_logger::Env::default().default_filter_or("warn")).init();

    match run(options) {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("error: {err}");
            ExitCode::FAILURE
        }
    }
}

fn run(options: Options) -> Result<(), String> {
    let scenario = Arc::new(build_scenario(&options)?);
    let node_count = scenario.scene_snapshot().nodes.len();
    let sim_seconds = options.steps as f64 * f64::from(options.dt);
    let threads = options.threads.min(options.instances);

    println!("FEngine headless simulation (fengine-sim)");
    println!(
        "  scene      : {} ({} nodes)",
        options
            .scene
            .as_ref()
            .map(|path| path.display().to_string())
            .unwrap_or_else(|| "built-in demo".to_string()),
        node_count
    );
    println!("  instances  : {}", options.instances);
    println!("  threads    : {threads}");
    println!(
        "  steps      : {} per instance @ dt={:.6}s ({:.2}s sim time each)",
        options.steps, options.dt, sim_seconds
    );

    let next_instance = AtomicUsize::new(0);
    let results: Mutex<Vec<InstanceResult>> = Mutex::new(Vec::new());
    let started = Instant::now();

    std::thread::scope(|scope| {
        for _ in 0..threads {
            let scenario = Arc::clone(&scenario);
            let next_instance = &next_instance;
            let results = &results;
            scope.spawn(move || loop {
                let index = next_instance.fetch_add(1, Ordering::Relaxed);
                if index >= options.instances {
                    break;
                }
                match run_instance(&scenario, index, options.steps, options.dt) {
                    Ok(result) => results.lock().expect("results lock").push(result),
                    Err(err) => eprintln!("instance {index} failed: {err}"),
                }
            });
        }
    });

    let wall_secs = started.elapsed().as_secs_f64().max(1e-9);
    let mut results = results.into_inner().expect("results lock");
    results.sort_by_key(|result| result.index);

    let completed = results.len();
    let total_steps = completed as u64 * options.steps;
    let total_sim_seconds = completed as f64 * sim_seconds;
    let steps_per_second = total_steps as f64 / wall_secs;
    let aggregate_realtime = total_sim_seconds / wall_secs;
    let per_instance_realtime = sim_seconds / wall_secs;
    let deterministic = results
        .windows(2)
        .all(|pair| pair[0].digest == pair[1].digest);

    println!();
    println!(
        "done: {completed}/{} instances, {total_steps} steps, {total_sim_seconds:.2} simulated seconds in {:.3}s wall",
        options.instances, wall_secs
    );
    println!(
        "  aggregate throughput : {steps_per_second:.0} steps/s = {aggregate_realtime:.1}x realtime"
    );
    println!(
        "  per-instance         : {per_instance_realtime:.2}x realtime on {threads} thread(s)"
    );
    if completed > 1 {
        if deterministic {
            println!(
                "  determinism          : OK — all {completed} instances ended with digest {:#018x}",
                results[0].digest
            );
        } else {
            println!("  determinism          : MISMATCH — instances diverged");
        }
    }

    if let Some(first) = results.iter().find(|result| result.index == 0) {
        println!();
        println!(
            "instance 0: {} nodes, tick {}, script ticks {}",
            first.nodes, options.steps, first.script_ticks
        );
        println!(
            "final transforms (first {} non-root nodes):",
            first.first_transforms.len()
        );
        for (name, [x, y, z]) in &first.first_transforms {
            println!("  {name:<12} ({x:7.2}, {y:7.2}, {z:7.2})");
        }
        if !first.first_observation.is_empty() {
            let values = first
                .first_observation
                .iter()
                .map(|value| format!("{value:.3}"))
                .collect::<Vec<_>>()
                .join(", ");
            println!(
                "observation ({} values): [{values}]",
                first.first_observation.len()
            );
        }
    }

    if completed != options.instances {
        return Err(format!(
            "{} instance(s) failed to run",
            options.instances - completed
        ));
    }
    Ok(())
}
