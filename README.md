# FEngine

**English** | [Русский](README.ru.md)

A Rust 3D engine built for **robotics simulation and AI / ML training**: headless,
deterministic, vectorised environments with physics, sensors, observations, rewards
and a Python `VecEnv` bridge.

FEngine started life as a mobile & desktop game engine with a scene editor, a
player and export tooling. Those pieces are still here and still maintained, but the
project is **shifting its primary focus from game development to robotics and AI/ML
training** — reinforcement learning (RL), large-scale simulation, robot sensors and
headless vectorised environments that run on every CPU core with no window and no GPU.

> Status: `0.1.0-alpha.2`. APIs are stabilising but may change between alpha releases.

---

## Table of contents

- [Why FEngine for robotics / RL](#why-fengine-for-robotics--rl)
- [Quickstart](#quickstart)
- [Crates — architecture at a glance](#crates--architecture-at-a-glance)
- [The simulation core: `fengine-sim`](#the-simulation-core-fengine-sim)
- [Sensors and observations](#sensors-and-observations)
- [Robotics sensors and sim-to-real](#robotics-sensors-and-sim-to-real)
- [Minimal URDF importer](#minimal-urdf-importer)
- [Reinforcement-learning episodes in Luau](#reinforcement-learning-episodes-in-luau)
- [Python vectorised environments: `fengine-py`](#python-vectorised-environments-fengine-py)
- [ML / RL ecosystem and reproducibility](#ml--rl-ecosystem-and-reproducibility)
- [Headless runner: `fengine-headless`](#headless-runner-fengine-headless)
- [Scripting (Luau)](#scripting-luau)
- [Rendering: `fengine-rhi` (Vulkan / Metal)](#rendering-fengine-rhi-vulkan--metal)
- [Physics (Rapier3D)](#physics-rapier3d)
- [Joints, forces and contact sensing](#joints-forces-and-contact-sensing)
- [Animation (ozz) and morph targets](#animation-ozz-and-morph-targets)
- [Editor](#editor)
- [Player and export](#player-and-export)
- [Virtual file system and hot reload](#virtual-file-system-and-hot-reload)
- [Audio and UI](#audio-and-ui)
- [Examples](#examples)
- [Documentation](#documentation)
- [Toolchain and offline builds](#toolchain-and-offline-builds)
- [License](#license)

---

## Why FEngine for robotics / RL

- **Headless by construction.** The whole world tick — Luau scripts, animation
  sampling, Rapier3D physics and transform sync — lives in `fengine-sim`, which does
  **not** depend on `winit`, `ash`/Vulkan, Metal, `egui` or audio. Training workers
  never pull in a window system or a GPU driver.
- **One simulation, two front ends.** The windowed runtime (`fengine-core`) drives the
  very same `World::step(dt)`, so what you see in the editor or the player is what
  your policy trains on.
- **Trivially parallel, deterministic.** `Scenario` loads and validates a scene plus
  its scripts once and spawns any number of independent `World`s. `World` is `Send`,
  `Scenario` is `Send + Sync`, and no global state is shared between instances.
- **Robot-style observation space.** Built-in `RaycastSensorComponent` (lidar fan over
  Rapier3D) and `StateExtractorComponent` (pose, velocities, target vector) pack into
  a flat `Vec<f32>` / numpy `float32` array.
- **Standard RL loop primitives.** `reset_episode()` / `on_reset()`,
  `apply_action(actions)`, `add_reward(value)`, `finish_episode(done)` — plus
  automatic resets and reward deltas in the Python bridge.
- **Domain randomization is just script.** Luau can move nodes (`engine.set_translation`)
  and set velocities (`engine.set_velocity`) on every episode reset, which is exactly
  what `DR` needs.
- **Fast on small scenes.** No scene-graph overhead outside the simulation, fixed
  `FIXED_DT = 1/60 s` stepping, and the same `World::advance()` helper used in tests
  and in the Python bridge.

## Quickstart

```powershell
# 1) Optional: portable toolchain into .toolchain/ (Rust + Android SDK/NDK + JDK + Gradle + MinGW)
powershell -ExecutionPolicy Bypass -File .\tools\setup_toolchain.ps1
. .\tools\env.ps1

# 2) Run the Editor
cargo run -p fengine-editor --offline

# 3) Run the windowed sandbox (physics + Luau + egui telemetry)
cargo run -p sandbox --offline

# 4) Simulate 100 independent worlds, 600 steps each, headless, on all CPU cores
cargo run -p fengine-headless --release --offline -- --instances 100 --steps 600

# 5) Run a saved scene + script headless
cargo run -p fengine-headless --release --offline -- `
  --scene scenes\main.fscene.json --script scripts\main.luau `
  --instances 100 --steps 1000 --threads 8

# 6) Build the Python extension (VecEnv)
cd crates\fengine-py
maturin build --release --out dist
pip install --force-reinstall dist\fengine-*.whl
```

From the repository root, a quick Python smoke test:

```python
import fengine  # the compiled module name

env = fengine.VecEnv("examples/rl-project/project.fproj", num_envs=64)
obs = env.reset()                                  # float32 (64, obs_dim)
obs, rewards, dones = env.step(actions)            # actions: float32 (64, action_dim)
```

See [docs/QUICKSTART.md](docs/QUICKSTART.md) for the full editor walkthrough, and
[docs/OZZ_ANIMATION.md](docs/OZZ_ANIMATION.md) for the animation pipeline.

---

## Crates — architecture at a glance

The workspace (root `Cargo.toml`) contains **12 crates** plus the example binaries.
All third-party dependencies are vendored offline in `libs/` and resolved through
`.cargo/config.toml` (a `vendored-sources` directory replacement).

| Crate | Layer | What it does |
| --- | --- | --- |
| `fengine-math` | core | `glam` re-exports, `Transform` (translation/rotation/scale), Euler helpers, serde support. |
| `fengine-vfs` | core | Virtual file system (`vfs`), project manifest `.fproj` (`FEngineProject`), asset browser helpers, `HotReloadWatcher` (notify), mmap-based reads. |
| `fengine-script` | core | Luau runtime via `mlua` (`luau` + `serde` + `send`), `ScriptEngine`, sandbox limits, `engine.*` API, script command queue. |
| `fengine-scene` | core | `SceneWorld` (slotmap node graph), components (mesh, light, physics, joints, sensors, skeleton), `.fscene.json` load/save, glTF import, minimal URDF importer, mesh generation, ozz animation player, glTF→ozz baker, GPU skinning palette builder. |
| `fengine-sim` | **sim core** | Headless `World` + `Scenario`: scripts → animations → physics → transform sync. No window, no GPU, no audio. |
| `fengine-rhi` | render | Render hardware interface: Vulkan backend (`ash` + `ash-window`) on Windows/Android/Linux, Metal backend (`objc2-metal`) on macOS/iOS, WGSL→SPIR-V/MSL translation via `naga`, scene pass (PBR-ish shading, skinning, morph targets), egui pass. |
| `fengine-ui` | render | `UiSystem` wrapping `egui::Context` + `egui-winit`, produces tessellated primitives/texture deltas for the RHI. |
| `fengine-audio` | runtime | `AudioEngine` over `kira`, with a silent fallback when no audio device exists. |
| `fengine-core` | runtime | Windowing/event loop (`winit`), `EngineContext`, `GameCallbacks`, engine logger, frame loop driving a `fengine_sim::World`. |
| `fengine-editor` | tool | The scene editor: docking UI, viewport, inspector, asset browser, command stack (undo/redo), message log, node graph, audio context, export dialogs. |
| `fengine-player` | tool | Exported game runtime: loads a project folder (`.fproj` + scene + script + assets), runs the same simulation, renders via RHI. Ships as a library with `cdylib`/`staticlib`/`rlib` targets (used by Windows exports and mobile). |
| `fengine-py` | **AI/ML bridge** | PyO3 + rust-numpy extension module (`import fengine`) exposing a parallel `VecEnv` built on `fengine-sim` + rayon. |

Examples in the workspace: `examples/sandbox` (`sandbox` binary), `examples/headless`
(`fengine-headless` binary). `examples/rl-project` is a project folder (`.fproj`,
scene, Luau script) used by the Python bridge demo.

Dependency direction (no cycles):

```
fengine-math ─┬─> fengine-scene ─┬─> fengine-sim ─┬─> fengine-py
              │                  │               │
              │                  ├─> fengine-rhi │
              │                  ├─> fengine-script
              └─> fengine-vfs    ├─> fengine-audio
                                  ├─> fengine-ui
                                  └─> fengine-core ─┬─> fengine-editor
                                                     └─> fengine-player
```

Key rule enforced by the crate split: `fengine-sim` must stay free of windowing,
GPU APIs, UI and audio dependencies, because anything added there also lands in
every headless training worker.

---

## The simulation core: `fengine-sim`

```rust
use fengine_sim::{Scenario, World, FIXED_DT};

let mut scenario = Scenario::from_scene_file("scenes/main.fscene.json")?;
scenario.add_script_file("scripts/main.luau")?;

let mut world = scenario.spawn()?; // fresh, independent copy
world.step(FIXED_DT);              // scripts -> animations -> physics
world.advance(1.0, FIXED_DT);      // 60 fixed steps
```

- `World::step(dt)` runs: Luau (`on_update`) → script commands applied → animation
  sampling → Rapier3D physics step → transform sync. `dt` must be finite and `> 0`,
  otherwise the step is rejected (`StepReport::rejected`).
- `World::advance(seconds, dt)` repeats fixed steps and returns the step count.
- `World::step_n(dt, steps)` is action repeat / frame skip: it steps `steps` times,
  stops early on a rejected step, and returns the final `StepReport`.
- `World::seed()` / `World::set_seed(seed)` hold the per-world seed used by the
  Python bridge for reproducible env seeding.
- `World` exposes `scene`, `script`, `physics_paused` and `scripts_paused` — the same
  state the editor and the player drive through `EngineContext`.
- `World::tick()` / `World::elapsed()` are rewound by `reset_episode()`.
- `FIXED_DT` is `1.0 / 60.0`; the editor, the player and the headless runner all use
  the same step function.

## Sensors and observations

Two sensor components can be attached to any scene node. Both are created and edited
in the Editor inspector (`+ Add Component`), serialized in the scene JSON, and read by
`fengine-sim`:

- **`RaycastSensorComponent`** — a horizontal fan of Rapier3D rays (2D lidar). Fields:
  `ray_count` (1..=256, default 9), `fov_degrees` (0..=360, default 120),
  `max_distance` (default 10), `yaw_degrees`, `pitch_degrees`, `origin_offset`.
  Local forward is `-Z`; the node's own rigid body is excluded from the query, so a
  robot can keep lidar and chassis on one node. Misses report `max_distance`.
  The editor viewport draws every ray and its hit point live, and the inspector
  shows a numeric preview.
- **`StateExtractorComponent`** — packs world position (3), world rotation quaternion
  (4), world linear velocity (3), world angular velocity (3) and, optionally, the
  relative vector + distance to a target node (4) into a flat `Vec<f32>`.
  Each block is toggleable (`position`, `rotation`, `linear_velocity`,
  `angular_velocity`, `target`).

Read observations after a `step`:

```rust
let obs: Vec<f32> = world.observe(robot_node); // state extractor values + lidar distances
let all: Vec<f32> = world.observe_all();       // every enabled node with sensors, in scene order
```

Per-node layout: `[state extractor values..., raycast distances...]` (see
`fengine_scene::StateExtractorComponent` for the exact state order). A disabled node
produces no observation; a missing target contributes four zeros so the vector size
stays stable across episodes.

Sensor validation is explicit: `fengine_scene::validate_raycast_sensor` rejects
out-of-range settings, and `SceneWorld::raycast_sensor` returns
`Vec<RaycastSensorRay>` (origin, direction, distance, hit) for visualisation.

## Robotics sensors and sim-to-real

`fengine-scene` also ships headless robotics sensors (components serialized in the
scene JSON, read through `fengine-sim`):

- **`Lidar3dComponent`** — spinning 3D lidar ray grid (`horizontal_rays`,
  `vertical_rings`, `horizontal_fov_degrees`, `vertical_fov_degrees`,
  `max_distance`, `origin_offset`). `world.lidar_3d_distances(node)` returns
  ring-major distances (`max_distance` on miss); `validate_lidar_3d` enforces the
  ray limits (max 1 048 576 rays, 4 096 horizontal rays, 512 rings).
- **`DepthCameraComponent`** — headless depth / segmentation camera (`width`,
  `height`, `fov_degrees`, `max_distance`, `origin_offset`; defaults 64×48, 90°).
  `world.depth_camera(node)` returns a row-major `Vec<f32>` depth buffer and
  `world.segmentation_camera(node)` a row-major `Vec<u32>` of ids (`0` on miss,
  node index + 1 on hit). `validate_depth_camera` caps dimensions at 1024.
- **`ImuComponent` / `ImuReading`** — accelerometer and gyroscope in the node's
  local frame (`include_gravity`, default `true`);
  `world.imu_reading(node) -> Option<ImuReading>` with `accel: Vec3` and
  `gyro: Vec3`.
- **`joint_state(node)`** — `(position_or_angle, velocity)` for a node carrying a
  revolute or prismatic joint (`None` otherwise).
- **`SensorNoiseConfig` / `SensorNoiseModel`** — deterministic sim-to-real
  corruption with `gaussian_std`, `bias_drift_rate`, `dropout_prob` and
  `latency_steps`. `SensorNoiseModel::new(config, seed).apply(&raw, dt)` applies
  Gaussian noise, random-walk bias drift, dropout (sample zeroed) and a latency
  ring buffer (zero-filled until `latency_steps` have elapsed). Uses SplitMix64 +
  Box–Muller, so results are reproducible for a given seed.

## Minimal URDF importer

`fengine_scene::load_urdf_str(xml) -> Result<SceneWorld, SceneError>`
(`crates/fengine-scene/src/urdf.rs`) converts a minimal URDF document into a
physics-ready `SceneWorld`:

- `<link>` becomes a node with a cube mesh and a physics body; root links are
  `Static`, child links `Dynamic`. Collision shapes `<box size>`,
  `<sphere radius>` and `<cylinder radius/length>` map to collider half-extents
  (default `0.05` when no known collision shape is present).
- `<joint>` supports `fixed`, `revolute` / `continuous` and `prismatic` with
  `<axis xyz>`, `<origin xyz/rpy>` and `lower` / `upper` limits (`Spherical` is
  available on `JointKind` but not parsed from URDF).
- Link poses are solved along the kinematic tree; `SceneError::Urdf` is returned
  for a missing `<robot>`, no links, duplicate links, unknown link references,
  self-joints, zero axes, inverted limits, unsupported joint types, or a
  disconnected / cyclic joint graph.
- The returned world calls `rebuild_physics()`, so joints are live Rapier3D
  impulse joints immediately.

## Reinforcement-learning episodes in Luau

Luau scripts drive the training loop through the usual RL concepts:

| Lua | Meaning |
| --- | --- |
| `on_reset()` | Called by `World::reset_episode()` after the scene was restored to its initial snapshot — reset script state and/or randomize obstacles. |
| `apply_action(actions)` | Called by `World::apply_action(&[f32])` with a 1-based array of numbers (gas, steering, jump, ...). |
| `add_reward(value)` | Accumulates reward for the current episode (`engine.add_reward` is the same function). |
| `finish_episode(done)` | Marks the episode as finished (`done` defaults to `true`; also `engine.finish_episode`). |
| `engine.set_translation(name, x, y, z)` | Teleports the first node with that name (its rigid body too; dynamic velocities are zeroed). |
| `engine.set_velocity(name, vx, vy, vz)` | Sets the linear velocity of a dynamic rigid body (throttle / steering). |
| `engine.apply_force(name, fx, fy, fz)` | Applies a persistent force to a dynamic body (cleared after the physics step). |
| `engine.apply_torque(name, tx, ty, tz)` | Applies a persistent torque to a dynamic body. |
| `engine.apply_impulse(name, ix, iy, iz)` | Applies an instantaneous impulse to a dynamic body. |
| `engine.set_joint_motor(name, target_pos, target_vel, stiffness, damping, max_force)` | Updates the PD motor of the joint on a node (`stiffness`, `damping`, `max_force` must be non-negative). |
| `engine.log(message)` | Writes to the script log buffer (bounded, truncated per line). |
| `engine.version` | Engine version string. |

```lua
-- scripts/drive.luau
local steps_in_episode = 0

function on_reset()
    steps_in_episode = 0
    -- domain randomization: move the obstacle to a random lane
    engine.set_translation("Obstacle", math.random(-4, 4), 0.5, -8)
end

function apply_action(actions)
    -- actions = { throttle, steering, jump } from the neural network
    engine.set_velocity("Car", actions[1] * 10.0, 0.0, actions[2] * 10.0)
end

function on_update(dt)
    steps_in_episode += 1
    add_reward(0.01) -- survival reward
    if steps_in_episode >= 600 then
        finish_episode(true)
    end
end
```

```rust
let mut world = scenario.spawn()?;
loop {
    world.reset_episode();                          // scene snapshot + on_reset()
    while !world.done() {
        let action = policy(world.observe(robot));  // e.g. [throttle, steering, jump]
        world.apply_action(&action);                // -> apply_action(actions)
        world.step(FIXED_DT);
    }
    let episode_reward = world.reward();
}
```

`World::reset_episode()` restores the scene snapshot captured when the world was
created (or by `World::capture_initial_state()`), rewinds `tick()` / `elapsed()`,
clears reward and `done`, then runs `on_reset()`. Script commands issued from Lua are
applied immediately by `apply_action` / `reset_episode` and at the end of the script
phase of every `step`.

## Python vectorised environments: `fengine-py`

`fengine-py` is a PyO3 + rust-numpy extension module (built with
[maturin](https://www.maturin.rs/)) that turns a project into a vectorised RL
environment. The compiled module name is `fengine`.

```powershell
cd crates\fengine-py
maturin build --release --out dist
pip install --force-reinstall dist\fengine-*.whl
# or, inside a virtualenv: maturin develop --release
```

```python
import fengine
import numpy as np

env = fengine.VecEnv("examples/rl-project/project.fproj", num_envs=64,
                     frame_skip=1, max_episode_steps=None, seed=None)
obs = env.reset()                              # float32 (num_envs, obs_dim)
obs, rewards, dones = env.step(actions)        # actions: float32 (num_envs, action_dim)
obs, rewards, terminated, truncated = env.step_gym(actions)  # Gymnasium-style
```

- The `.fproj` manifest is read once; its scene and entry script are validated and
  turned into a `Scenario`, then `num_envs` independent worlds are spawned.
- Constructor: `VecEnv(project_path, num_envs=1, dt=1/60, frame_skip=1,
  max_episode_steps=None, seed=None)`. `frame_skip` is how many fixed `dt` steps each
  `step()` performs; `max_episode_steps` truncates episodes; `seed` seeds env `i` with
  `seed.wrapping_add(i)`.
- `reset(seed=None)` returns float32 `(num_envs, obs_dim)` observations and re-seeds
  each env when `seed` is given.
- `step(actions, frame_skip=None)` releases the GIL and steps the pool in parallel with
  rayon. Each row goes to Luau `apply_action(actions)`, then the world is stepped
  `frame_skip` times via `World::step_n`. `rewards` is the reward collected during this
  step (`add_reward` delta); `dones = terminated | truncated`. Finished worlds are reset
  automatically (`reset_episode()` → `on_reset()`); their returned observation is the
  first observation of the new episode.
- `step_gym(actions, frame_skip=None)` returns the Gymnasium tuple
  `(obs, rewards, terminated, truncated)`.
- Results come back as owned numpy arrays (`float32` / `bool`); the observation buffer
  is reshaped, not copied again.
- Also available: `env.reset()`, `env.observe()`, `env.num_envs`, `env.obs_dim`,
  `env.action_dim`, `env.dt`, `env.frame_skip`, `env.max_episode_steps`.
- Direct control methods bypass Luau and act on one env (`env_idx`) synchronously,
  returning `bool` (see [ML / RL ecosystem and reproducibility](#ml--rl-ecosystem-and-reproducibility)).
- A scene producing 0 observations raises `ValueError` — add
  `RaycastSensorComponent` and/or `StateExtractorComponent` to the observed nodes.
- Demo: `examples/rl-project` (car + obstacle + lidar/state extractor + RL script) and
  `crates/fengine-py/examples/random_rollout.py`.
- Build requirements: Python 3.9+ with development libraries, Rust toolchain,
  `maturin` (`pip install maturin`). The extra crates (pyo3, numpy, rayon and their
  dependencies) are vendored in `libs/` like the rest of the workspace.

## ML / RL ecosystem and reproducibility

- **`fengine-sim::World`:** `seed()` / `set_seed(seed)`, `step_n(dt, steps)` (action
  repeat), `set_node_physics_params_by_name(name, friction, restitution)`,
  `apply_force_by_name`, `apply_torque_by_name`, `apply_impulse_by_name`,
  `set_joint_motor_by_name`, plus sensor readers (`observe`, `lidar_3d_distances`,
  `depth_camera`, `segmentation_camera`, `imu_reading`, `joint_state`, `contacts`,
  `is_in_contact`).
- **Python `VecEnv`:** `frame_skip`, `max_episode_steps`, `seed` constructor arguments;
  per-reset seeding via `reset(seed=...)`; per-call override via
  `step(actions, frame_skip=...)`; Gymnasium-style `step_gym(...)`.
- **Direct Python control (bypassing Luau)**, one env at a time via `env_idx`:
  `set_node_translation(env_idx, name, x, y, z)`,
  `set_node_velocity(env_idx, name, vx, vy, vz)`,
  `apply_force(env_idx, name, fx, fy, fz)`,
  `apply_impulse(env_idx, name, ix, iy, iz)`,
  `set_node_physics_params(env_idx, name, friction=None, restitution=None)`.
  All return a `bool` indicating whether the node/body was found and the values were
  valid; out-of-range `env_idx` raises `ValueError`.

## Headless runner: `fengine-headless`

`examples/headless` is a Rust binary for batch simulation and CI:

```text
cargo run -p fengine-headless --release --offline -- --instances 100 --steps 600
cargo run -p fengine-headless --release --offline -- --scene scenes\main.fscene.json --script scripts\main.luau

OPTIONS:
    --scene <PATH>       Scene JSON file saved by the Editor (default: built-in demo scene)
    --script <PATH>      Luau entry script (default: built-in demo script)
    --instances <N>      Independent worlds to simulate (default: 1)
    --steps <N>          Simulation steps per world (default: 600)
    --dt <SECONDS>       Fixed timestep in seconds (default: 0.016666668)
    --threads <N>        Worker threads (default: logical CPU count)
    -h, --help           Show this help
```

The runner prints wall time, throughput, the realtime factor, and verifies that all
instances end with the same state digest (determinism check).

---

## Scripting (Luau)

- Runtime: `mlua` with Luau (`luau`, `serialize`, `send` features). Sandbox limits:
  max 1 MiB script source, 64 MiB memory cap, interrupt-count watchdog, bounded log
  lines.
- Lifecycle hooks: `on_init()`, `on_update(dt)`, plus RL hooks `on_reset()` and
  `apply_action(actions)`.
- Engine API: `engine.log`, `engine.version`, `engine.add_reward`,
  `engine.finish_episode`, `engine.set_translation`, `engine.set_velocity`,
  `engine.apply_force`, `engine.apply_torque`, `engine.apply_impulse`,
  `engine.set_joint_motor`. All vector/motor arguments are range-checked and
  invalid calls are silently ignored.
- Scene mutation is deferred: the script queues `ScriptCommand`s that the simulation
  applies in one batch (no re-entrancy into `SceneWorld` from Lua).
- Script files are `*.luau` (`.lua` also accepted by the asset browser).

## Rendering: `fengine-rhi` (Vulkan / Metal)

- **Backends:** Vulkan via `ash` + `ash-window` on Windows / Android / Linux;
  Metal via `objc2-metal` on macOS / iOS. Shaders are authored in WGSL and translated
  by `naga` (WGSL in, SPIR-V out for Vulkan, MSL out for Metal).
- **Scene pass:** a single-mesh pipeline with a per-frame uniform buffer (directional
  light direction/colour, point light position/range/colour, ambient),
  point/directional shading with a simple tonemap, a per-frame skin palette buffer
  and a morph weight buffer, plus a per-mesh morph delta buffer.
- **GPU vertex skinning:** up to `MAX_SCENE_SKIN_INFLUENCES = 16` joint influences per
  vertex (all four glTF `JOINTS_n`/`WEIGHTS_n` sets). `SceneVertex` carries 12
  attributes. Palettes are computed as
  `mesh_from_skeleton * ozz_model_matrix[joint] * inverse_bind_matrix`, capped at
  `MAX_SCENE_SKIN_MATRICES = 16 384` matrices per frame.
- **Morph targets:** any number of glTF morph targets; per-frame weights capped at
  `MAX_SCENE_MORPH_WEIGHTS = 8 192` floats. The vertex shader sums
  `weight_i * delta_i` before skinning. Morph weights can also be edited via
  `MeshRendererComponent::morph_weights`.
- **UI pass:** egui primitives, textures and vertex/index buffers uploaded and drawn
  by the same RHI; the 3D viewport is exposed as a texture (`VIEWPORT_TEXTURE_ID`) so
  the editor can dock it inside the UI.
- **Debug lines:** `DebugLineList` in the scene frame draw data (used for skeletons and
  the lidar ray visualisation).
- Draw-data ranges are validated before command recording (`validate_draw_data`), so a
  bad scene cannot cause out-of-bounds GPU reads.

## Physics (Rapier3D)

- `PhysicsComponent` on a node — `body_type` (`Dynamic` / `Static` / `Kinematic`),
  `half_extents` (box collider), `restitution`, `friction`, `initial_velocity`.
- `SceneWorld::step_physics(dt)` advances the Rapier3D pipeline, syncs transforms back
  into node transforms, and refreshes queries (used by the raycast sensor).
- Helpers: `SceneWorld::add_dynamic_box`, `set_node_linear_velocity_by_name`,
  `set_node_translation_by_name`, `rigid_body_set` access for diagnostics.
- Developer profiles compile `rapier3d` / `parry3d` / `nalgebra` with `opt-level = 3`
  even in `dev`, so headless runs stay usable without `--release`.
- Physics is decoupled from scripts via `physics_paused` / `scripts_paused`; animations
  keep running even while physics or scripts are paused.

## Joints, forces and contact sensing

- **`JointComponent`** sits on the child node and links it to `parent`: `kind`
  (`JointKind::Revolute { axis }`, `Prismatic { axis }`, `Spherical`, `Fixed`),
  `local_anchor_parent`, `local_anchor_child`, optional `limits: Option<[f32; 2]>` and
  `motor: Option<JointMotor>`. `validate_joint` bounds anchors (±1e6), targets (±1e4)
  and gains (`0..=1e6`).
- **`JointMotor`** — PD motor parameters: `target_pos`, `target_vel`, `stiffness`,
  `damping`, `max_force` (force-based motor model).
- **Rapier3D integration:** `SceneWorld::rebuild_physics` creates one Rapier generic
  joint per `JointComponent` in `SceneWorld::impulse_joint_set`
  (`rapier3d::prelude::ImpulseJointSet`) and stores the handle on the node. The joint
  set is stepped and synced with the rigid bodies on every physics step.
- `set_joint_motor_by_name(name, target_pos, target_vel, stiffness, damping, max_force)`
  updates the live joint motor (revolute → `AngX`, prismatic → `LinX`) and the
  component; returns `false` for fixed joints, missing nodes or invalid values.
- **Forces, torques and impulses:** `SceneWorld::{apply_node_force_by_name,
  apply_node_torque_by_name, apply_node_impulse_by_name}` (persistent force/torque and
  instantaneous impulse, applied at the centre of mass) and the wrappers
  `World::{apply_force_by_name, apply_torque_by_name, apply_impulse_by_name}`. These are
  the Rust equivalents of `engine.apply_force` / `engine.apply_torque` /
  `engine.apply_impulse` and `engine.set_joint_motor`.
- **Contact sensing:** `ContactInfo { other: Option<NodeId>, normal: Vec3,
  total_impulse: f32 }`; `contacts(node_id)` returns the active contacts of the node's
  rigid body and `is_in_contact(node_id)` is a convenience boolean. Both exist on
  `SceneWorld` and `World`.
- `set_node_physics_params_by_name(name, friction, restitution)` updates both the
  collider and the `PhysicsComponent` (values `0..=1`); available on `SceneWorld` and
  `World`.

## Animation (ozz) and morph targets

- Runtime: `ozz-animation-rs` 0.11.0 (`SamplingJob` + `LocalToModelJob`), vendored in
  `libs/`. Because the crate uses `std::simd`, the workspace pins
  `nightly-2025-10-14` in `rust-toolchain.toml`.
- `SkeletonComponent` stores external `.ozz` references:
  `skeleton_path`, `animation_path`, `playback_speed`, `looping`, `playing`,
  `start_time`, and an optional `morph_animation_path` (`.morph.json` sidecar clip).
- `SceneWorld::load_skeletons` creates one `OzzAnimationPlayer` per component;
  `SceneWorld::update_animations` samples clips, computes model-space joint matrices
  and applies sampled morph weights to matching `MeshRendererComponent` nodes by name.
- `SceneWorld::skin_palette(node_id, skin)` finds the nearest skeleton ancestor and
  builds the per-frame palette; missing joints fall back to identity.
- **Baking without external tools:** `fengine_scene::ozz_bake::bake_gltf_to_ozz(gltf,
  out_dir)` converts a glTF file into `.ozz` skeleton/animation archives plus
  `.morph.json` clips (LINEAR/STEP union sampling, CUBICSPLINE on a dense 60 Hz grid,
  non-joint animated nodes promoted to extra joints, hierarchy preserved). The asset
  browser exposes it as `Bake to .ozz`.
- Resource safety: `.ozz` files are checked as regular files and limited to 64 MiB
  before the archive reader opens them. Scene snapshots store paths and playback
  settings; runtime objects are rebuilt after restore.
- Full details, limits and the shader layout: [docs/OZZ_ANIMATION.md](docs/OZZ_ANIMATION.md).

## Editor

`fengine-editor` is the authoring front end and the fastest way to build a scene that
`fengine-sim` / `fengine-py` can then train on.

- **Project hub:** create a project (name + parent folder) or open an existing
  `.fproj`; a starter scene (ground, hero cube, sphere, sunlight) is created for new
  projects.
- **Docked panels:** World Viewer, Scene Preview (viewport), Inspector, Asset Browser,
  Command Stack, Message Log, Audio Context, Node Graph (`egui_dock` +
  `egui-snarl`).
- **Viewport:** gizmo transforms via `transform-gizmo-egui` (Move `W`, Rotate `E`,
  Scale `R`), live lidar ray visualisation, skeleton debug lines, click-to-select.
- **Inspector:** add / edit / remove `Mesh Renderer`, `Light`, `Physics`,
  `Raycast Sensor`, `State Extractor` and `Skeleton (ozz)` components, with a live
  observation preview for sensors, all with undo/redo through the command stack.
- **Asset Browser:** texture/model/script/audio assets, `Bake to .ozz` for models,
  project-scoped path resolution with symlink/escape checks.
- **Hot reload:** watches the open project; Luau scripts reload automatically. A
  `Hot Reload: On` / `Retry` button in the top bar toggles the watcher and shows the
  last error on hover.
- **Export dialog:** File → Export Game → Windows / Android / iOS.

## Player and export

- `fengine-player` is the exported-game runtime: it loads a project folder
  (`project.fproj` + `default_scene` + `entry_script` + `assets_dir`), runs the same
  `fengine_sim::World` as the editor, and renders through `fengine-rhi`.
- Exported layout: `<output>/windows|android|ios/<ProjectName>`.
- **Windows (`.exe`):** builds the player with cargo and places `<ProjectName>.exe`
  next to `project.fproj`, `scenes/`, `assets/`, `scripts/`. Keep the folder together.
  A host C compiler is needed for the Luau engine; portable MinGW is provisioned
  automatically when no `CC`/`CXX` is available.
- **Android (`.apk`):** generates a Gradle project and an installable APK (arm64 +
  x86_64, debug-signed). Toolchain auto-detection covers `ANDROID_HOME`,
  `ANDROID_NDK_HOME`, `JAVA_HOME`, Android Studio paths and portable `.toolchain`
  folders; missing NDK/SDK/Gradle pieces are fetched automatically.
- **iOS:** generates an XcodeGen project (`project.yml`, `Info.plist`, `main.m`,
  `Resources/`, `build_ios.sh`) — must be built on macOS with Xcode.
- `.toolchain/` (Rust + Android SDK/NDK + JDK + Gradle + MinGW, ~5.5 GB) is not
  committed; recreate it with `tools/setup_toolchain.ps1` and `tools/env.ps1`.

## Virtual file system and hot reload

`fengine-vfs` wraps `vfs` with a project-root sandbox:

- `FEngineProject` — `.fproj` JSON manifest: `name`, `engine_version`,
  `default_scene`, `entry_script`, `assets_dir`. `FEngineProject::create_in_dir`
  scaffolds `scenes/`, `scripts/`, `assets/{models,textures,audio}`.
- `VfsManager` — `AssetKind` classification (Scene / Model / Script / Audio / Image /
  Other), bounded reads (512 MiB per asset, 4 096 directory entries), mmap-backed
  reads via `memmap2`.
- `HotReloadWatcher` — `notify`-based recursive watcher with an enable/disable flag
  and last-error reporting for the editor's top-bar button.
- Path safety: project-controlled paths are canonicalized and must stay inside the
  project root (symlinks cannot escape); `.fproj` must be a regular, non-symlink file.

## Audio and UI

- `fengine-audio` — `AudioEngine` over `kira` (`AudioManager`, `Decibels`, `Tween`);
  master volume with NaN-safe clamping. If no audio device exists, the engine degrades
  to a silent stub instead of failing startup.
- `fengine-ui` — `UiSystem` owns `egui::Context` + `egui-winit::State`, forwards window
  events, and produces `ClippedPrimitive`s + `TexturesDelta` for the RHI.

## Examples

| Path | What it shows |
| --- | --- |
| `examples/sandbox` | Windowed (`fengine-core`) sandbox: physics boxes, Luau heartbeat script, egui telemetry window (FPS, node count, rigid bodies, script errors). |
| `examples/headless` | `fengine-headless` batch runner: N independent worlds, throughput + determinism report. |
| `examples/rl-project` | A real RL project folder: `project.fproj`, `scenes/race.fscene.json` (car + obstacle + sensors), `scripts/drive.luau` (reset randomization, `apply_action`, rewards). Loaded by the Python bridge. |
| `crates/fengine-py/examples/random_rollout.py` | Random-policy rollout against `VecEnv` from Python. |

## Documentation

- [docs/QUICKSTART.md](docs/QUICKSTART.md) — download to exported game, with
  troubleshooting.
- [docs/OZZ_ANIMATION.md](docs/OZZ_ANIMATION.md) — ozz skeleton/animation pipeline,
  GPU skinning, morph targets, glTF→ozz baking, limits.
- [CHANGELOG.md](CHANGELOG.md) — release notes (`0.1.0-alpha.2` added the headless
  sim core, sensors/observations, RL Luau API, Python bridge and full GPU skinning).
- [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md) — licenses of everything vendored
  in `libs/`.

## Toolchain and offline builds

- Rust channel: `nightly-2025-10-14` (pinned in `rust-toolchain.toml`), edition 2021.
- Offline: `.cargo/config.toml` redirects `crates-io` to the vendored `libs/`
  directory, so `cargo ... --offline` works with no network.
- Portable toolchain: `tools/setup_toolchain.ps1` + `tools/env.ps1` install Rust,
  JDK 17, Android SDK/NDK, Gradle and MinGW into `.toolchain/`.
- Platforms: Windows 10/11 x64 (Vulkan), Android (Vulkan), macOS / iOS (Metal). Linux
  is supported by the Vulkan path in `fengine-rhi`.

## License

FEngine is licensed under the **Apache License, Version 2.0**.

```
Copyright 2026 FEngine Team

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
```

The full license text is in [LICENSE](LICENSE). Third-party dependencies vendored in
`libs/` remain under their own licenses (MIT, Apache-2.0, BSD, ISC, Unicode, ...) —
see [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md) and each crate's license files.
