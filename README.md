# FEngine
Mobile & Desktop 3D Game Engine in Rust with a built-in Scene Editor.

## Stack
- **Windowing / Input:** `winit`
- **Graphics (RHI):** `ash` (Vulkan for Windows/Android), `objc2-metal` (Metal for iOS/macOS), `naga` (WGSL -> SPIR-V / MSL)
- **Math:** `glam`
- **Physics:** `rapier3d`
- **Simulation core:** `fengine-sim` (headless, no window/GPU dependencies)
- **Audio:** `kira`
- **Scripting:** Luau (`mlua`)
- **3D Assets:** `gltf`
- **Editor UI:** `egui`, `egui_dock`, `transform-gizmo-egui`, `egui-snarl`, `rfd`
- **VFS & Hot-Reload:** `vfs`, `walkdir`, `notify`, `directories`, `memmap2`, `ndk`

All crates are vendored offline in `libs/`.

## Run
```powershell
cargo run -p fengine-editor --offline
```

## Headless simulation (AI / RL training)

The world tick — Luau `on_update(dt)`, animation sampling, Rapier3D physics
and transform sync — lives in `fengine-sim`, which does not depend on
`winit`, `ash`/Vulkan, Metal, `egui` or audio. The windowed runtime
(`fengine-core`) calls the same `World::step(dt)` every frame, so windowed
and headless runs share one simulation implementation.

Run the built-in demo (ground + falling boxes + a Luau heartbeat) with 100
independent worlds spread over the CPU cores:

```powershell
cargo run -p fengine-headless --release --offline -- --instances 100 --steps 600
```

Run a scene saved by the Editor together with its script:

```powershell
cargo run -p fengine-headless --release --offline -- `
  --scene scenes\main.fscene.json --script scripts\main.luau `
  --instances 100 --steps 1000 --threads 8
```

`--help` lists every option (`--instances`, `--steps`, `--dt`, `--threads`,
`--scene`, `--script`). The runner prints wall time, throughput, the realtime
factor and checks that all instances end with the same state digest.

From Rust code:

```rust
use fengine_sim::{Scenario, World, FIXED_DT};

let mut scenario = Scenario::from_scene_file("scenes/main.fscene.json")?;
scenario.add_script_file("scripts/main.luau")?;

let mut world = scenario.spawn()?; // fresh, independent copy
world.step(FIXED_DT);              // scripts -> animations -> physics
world.advance(1.0, FIXED_DT);      // 60 fixed steps
```

`Scenario` reads and validates the scene and scripts once and can spawn any
number of identical `World`s. Both types are `Send` (`Scenario` is also
`Sync`), so worlds can be moved to and stepped on separate threads. `World`
exposes `scene`, `script`, `physics_paused` and `scripts_paused` — the same
state the editor and player see through `EngineContext`.

## Sensors and observations (AI inputs)

Nodes can carry two sensor components. Both are edited in the Editor inspector
(`+ Add Component`) and saved with the scene JSON:

- **Raycast Sensor (Lidar)** — a horizontal fan of Rapier3D rays
  (`ray_count`, `fov_degrees`, `max_distance`, `yaw_degrees`,
  `pitch_degrees`, `origin_offset`). Local forward is `-Z`; the node's own
  rigid body is ignored, so a car can keep its lidar on the same node as its
  chassis. Misses report `max_distance`. The Editor viewport draws every ray
  and its hit point live, and the inspector shows a numeric preview.
- **State Extractor (Observation)** — packs world position (3), world rotation
  quaternion (4), world linear velocity (3), world angular velocity (3) and,
  optionally, the vector and distance to a target node (4) into a flat
  `Vec<f32>`.

Read observations from the simulation (after `World::step`):

```rust
let obs: Vec<f32> = world.observe(robot_node); // state extractor + lidar distances
let all: Vec<f32> = world.observe_all();       // every enabled node with sensors, in scene order
```

Per-node layout: `[state extractor values..., raycast distances...]` (see
`fengine_scene::StateExtractorComponent` for the exact state order). A
disabled node produces no observation; a missing target contributes four
zeros so the vector size stays stable.

## Reinforcement-learning episodes (Luau API)

Luau scripts can drive the training loop through the usual RL concepts:

| Luau | Meaning |
| --- | --- |
| `on_reset()` | Called by `World::reset_episode()` after the scene was restored to its initial snapshot — reset script state and/or randomize obstacles. |
| `apply_action(actions)` | Called by `World::apply_action(&[f32])` with a 1-based array of numbers (gas, steering, jump, ...). |
| `add_reward(value)` | Accumulates reward for the current episode (also `engine.add_reward`). |
| `finish_episode(done)` | Marks the episode as finished (`done` defaults to `true`; also `engine.finish_episode`). |
| `engine.set_translation(name, x, y, z)` | Teleports the first node with that name (its rigid body too; dynamic velocities are zeroed). |
| `engine.set_velocity(name, vx, vy, vz)` | Sets the linear velocity of a dynamic rigid body (e.g. throttle / steering). |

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
    world.reset_episode();              // scene snapshot + on_reset()
    while !world.done() {
        let action = policy(world.observe(robot)); // e.g. [throttle, steering, jump]
        world.apply_action(&action);               // -> apply_action(actions)
        world.step(FIXED_DT);
    }
    let episode_reward = world.reward();
}
```

`World::reset_episode()` restores the scene snapshot captured when the world
was created (or by `World::capture_initial_state()`), rewinds `tick()` /
`elapsed()`, clears reward and `done`, then runs `on_reset()`. Scene commands
issued from Lua are applied immediately by `apply_action` / `reset_episode`
and at the end of the script phase of every `step`.

## Python bridge (`crates/fengine-py`)

`fengine-py` is a PyO3 + rust-numpy extension module (built with
[maturin](https://www.maturin.rs/)) that turns a project into a vectorised RL
environment:

```powershell
cd crates\fengine-py
maturin build --release --out dist
pip install --force-reinstall dist\fengine-*.whl
# or, inside a virtualenv:  maturin develop --release
```

```python
import fengine
import numpy as np

env = fengine.VecEnv("examples/rl-project/project.fproj", num_envs=64)
obs = env.reset()                                        # float32 (64, obs_dim)
obs, rewards, dones = env.step(actions)                  # actions: float32 (64, action_dim)
```

- The `.fproj` manifest is read once; its scene and entry script are validated
  and turned into a `Scenario`, then `num_envs` independent worlds are spawned.
- `step(actions)` releases the GIL and steps the pool in parallel with rayon.
  Each row goes to Luau `apply_action(actions)`; `rewards` is the reward
  collected during this step (`add_reward` delta); `dones` comes from
  `finish_episode(...)`. Finished worlds are reset automatically
  (`reset_episode()` → `on_reset()`); their returned observation is the first
  observation of the new episode.
- Results come back as owned numpy arrays (`float32` / `bool`) — the
  observation buffer is reshaped, not copied again.
- Also available: `env.reset()`, `env.observe()`, `env.num_envs`,
  `env.obs_dim`, `env.action_dim`, `env.dt`. A scene without sensors raises
  `ValueError`.
- Demo: `examples/rl-project` (car + obstacle + lidar/state extractor + RL
  script) and `crates/fengine-py/examples/random_rollout.py`.
- Build requirements: Python 3.9+ with development libraries, Rust toolchain,
  `maturin` (`pip install maturin`). The new crates (pyo3, numpy, rayon and
  their dependencies) are vendored in `libs/` like the rest of the workspace.

## Hot reload

The Editor watches the open project for file changes by default. Luau scripts
are reloaded automatically when they change. Use the `Hot Reload: On` button in
the top menu bar to disable or re-enable the watcher; if the watcher cannot be
started, the button changes to `Hot Reload: Retry` and shows the error on hover.

## Windows Editor release

Authorized users can download the Windows x64 Editor pre-release from
[GitHub Releases](https://github.com/Kiwichek/FEngine/releases). Extract the ZIP
and run `FEngineEditor.exe`; the package contains the README, license texts and
build metadata. The release is unsigned, so Windows SmartScreen may show a warning.
The Editor requires a Vulkan-capable graphics driver. FEngine source and binaries
are proprietary; redistribution requires prior written permission (see `LICENSE`).

The `.toolchain/` folder (Rust + Android SDK/NDK + JDK + Gradle +
MinGW, ~5.5 GB) is intentionally not committed to git. Recreate it
with one command, then load it into your shell:

```powershell
powershell -ExecutionPolicy Bypass -File .\tools\setup_toolchain.ps1
. .\tools\env.ps1
```

Export auto-detects `.toolchain/` in the workspace, so after running
the setup script both Windows and Android exports work with no
machine-wide installs.

## Exporting a game (editor menu: File > Export Game)

The scene currently open in the editor is always exported as-is,
including unsaved changes — no need to save first (saving is still
recommended). Output goes to `<output>/windows|android|ios/<ProjectName>`.

### Windows (.exe)
Builds `fengine-player` with cargo (`--release` when the checkbox is set)
and places `<ProjectName>.exe` next to `project.fproj`, `scenes/`,
`assets/` and `scripts/`. Keep the whole folder together and run the
.exe from inside it — copying the .exe alone leaves the game without
its data. `cargo` is located via `$CARGO`, `$CARGO_HOME`, `~/.cargo/bin`,
a portable `.toolchain` folder, or PATH, so launching the editor by
double-click works too. Building the player also needs a host C/C++
compiler for the Luau script engine: `$CC/$CXX`, `gcc`/`clang` on PATH
and portable MinGW are used when present; otherwise portable
MinGW-w64 (~112 MB) is downloaded once into
`%LOCALAPPDATA%\FEngine\mingw` and used instead of a Visual
Studio / MinGW install.

### Android (.apk)
Generates a complete Gradle project and builds an installable
`<ProjectName>.apk` in the project folder (arm64 for phones + x86_64
for emulators, debug-signed so it installs without extra setup;
release builds use the debug signing config — swap in your own keystore
for store releases).

Toolchain auto-detection, in order: env vars (`ANDROID_HOME`,
`ANDROID_NDK_HOME`, `JAVA_HOME`, `CARGO`), standard install locations
(Android Studio SDK/JBR, `%LOCALAPPDATA%\Android\Sdk`), and portable
`.toolchain` folders (in the workspace or in sibling Desktop projects —
the `setup_env.ps1` layout with Rust, SDK, JDK and Gradle side by side).
Missing pieces are fetched automatically where possible: the NDK
(`ndk;26.3.11579264`) and SDK platform packages via `sdkmanager`, Rust
Android targets via `rustup`, and Gradle 8.7 (downloaded once into
`%LOCALAPPDATA%\FEngine\gradle-8.7`). No `cargo-ndk` needed — the
native library is built directly with the NDK clang.

To rebuild by hand later, double-click `build_apk.bat` in the generated
folder. Install with `adb install -r <ProjectName>.apk` (or copy the
APK to the phone and open it).

### iOS / iPhone
Generates an XcodeGen project (`project.yml`, `Info.plist`,
`ExportOptions.plist`, `main.m`, `Resources/`) plus `build_ios.sh`.
iOS cannot be built on Windows: copy the folder to a Mac with Xcode,
run `brew install xcodegen` and `rustup target add aarch64-apple-ios`,
then `./build_ios.sh` (optionally with `DEVELOPMENT_TEAM=XXXXXXXXXX`).

## License

FEngine is proprietary software, copyright (c) 2026 FEngine Team.
All rights reserved. Use, modification and redistribution require prior
written permission — see `LICENSE`.

Third-party dependencies in `libs/` remain under their own licenses
(see `THIRD_PARTY_LICENSES.md`).
