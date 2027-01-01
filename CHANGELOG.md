# Changelog

All notable changes to FEngine are documented here.
Format based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

## [0.1.0-alpha.2] - 2027-01-01

Headless simulation core, AI sensors/observations, RL Luau API, Python bridge
and full GPU skinning for ozz animation.

### Added
- GPU skinning now supports all four glTF joint sets (`JOINTS_0..3` /
  `WEIGHTS_0..3`, 16 influences per vertex) with 12 vertex attributes.
- Unbounded glTF morph targets are supported: deltas live in a per-mesh
  storage buffer, per-frame weights in a frame storage buffer, and the vertex
  shader loops over the mesh's morph target count.
- Morph target weight animation: the glTF→ozz baker writes `.morph.json`
  sidecar clips (shown as `BakedOzzAssets::morph_paths`), referenced by the new
  `SkeletonComponent::morph_animation_path` (inspector `Morph Clip` field);
  `SceneWorld::update_animations` samples them in sync with the ozz clip and
  writes weights into matching `MeshRendererComponent` nodes.
- glTF→.ozz baking now exports animation channels targeting non-joint nodes by
  including those nodes (and their ancestors) as extra skeleton joints, keeps
  the node hierarchy, and samples `CUBICSPLINE` channels on a dense 60 Hz grid
  for accurate playback.
- Added `fengine_scene::ozz_bake::bake_gltf_to_ozz` to convert glTF skins and
  node animations into `.ozz` skeleton/animation archives without external ozz
  tools (LINEAR/STEP/CUBICSPLINE channels, rest-pose fallback for unanimated
  properties, bind-pose mismatch warning). The Asset Browser offers a
  `Bake to .ozz` context action for model files.
- Extended GPU skinning to eight influences (`JOINTS_0`/`JOINTS_1` +
  `WEIGHTS_0`/`WEIGHTS_1`), added up to four glTF morph targets
  (`POSITION`/`NORMAL` deltas with default weights and
  `MeshRendererComponent::morph_weights`), and resolved the skeleton node by
  walking up from the mesh node so meshes can be children of the skeleton with
  arbitrary local transforms.
- `SceneWorld::import_gltf_hierarchy` now preserves the glTF parent/child
  hierarchy instead of flattening all nodes under the root, and seeds
  `MeshRendererComponent::morph_weights` from glTF mesh defaults.
- Added GPU vertex skinning to the Vulkan scene pass. glTF meshes now load
  `JOINTS_0`/`WEIGHTS_0` and skin metadata (`skin.joints` names and
  `inverseBindMatrices`); the editor and player build a per-frame skin palette
  from `SceneWorld::skin_palette()` (`ozz model matrix * inverseBind`) and the
  WGSL vertex shader deforms skinned positions and normals. Static meshes
  render unchanged.
- Editor: the inspector can add, edit and remove a `Skeleton (ozz)` component
  (`skeleton_path`, optional `animation_path`, playback speed, looping,
  playing and start time) with undo/redo; adding or editing the component
  reloads scene skeleton runtimes.
- Added a visible `Hot Reload` control to the Editor top bar. It can enable or
  disable automatic project watching, retry watcher initialization, and display
  the last initialization error.
- Added `fengine-sim`, a render-free simulation crate (`World::step(dt)` runs
  Luau scripts, animation sampling, Rapier3D physics and transform sync). It
  has no dependency on `winit`, Vulkan/Metal, `egui` or audio, and the windowed
  `fengine-core` now drives the same `World`, so windowed and headless runs
  share one simulation implementation.
- Added `Scenario` to `fengine-sim`: loads/validates a scene and its Luau
  scripts once and spawns any number of identical, independent `World`s.
  `World` is `Send`, `Scenario` is `Send + Sync`, enabling parallel CPU
  simulation for AI / reinforcement-learning training loops.
- Added the `fengine-headless` example runner (built-in demo or `--scene` /
  `--script`, `--instances`, `--steps`, `--dt`, `--threads`) with a throughput
  and determinism report.
- Made the ozz animation player use `Arc`/`RwLock` instead of `Rc`/`RefCell`
  so loaded scenes (and therefore `World`) can be sent to worker threads.
- Added AI sensor components to scene nodes (serialized in scene JSON):
  `RaycastSensorComponent` (a fan of Rapier3D rays / 2D lidar with
  `ray_count`, `fov_degrees`, `max_distance`, yaw/pitch and origin offset;
  own rigid body excluded, misses report `max_distance`) and
  `StateExtractorComponent` (world position, rotation quaternion, linear and
  angular velocity, relative vector + distance to an optional target node).
- Added observation APIs: `SceneWorld::raycast_sensor`,
  `SceneWorld::state_observation`, `SceneWorld::observation` and
  `World::observe` / `World::observe_all` (flat `Vec<f32>` per node / for the
  whole scene) in `fengine-sim`.
- Editor: the inspector can add, edit and remove both sensor components, shows
  a live observation preview, and the viewport draws lidar rays with hit
  markers. Undo/redo is supported; scene loading validates sensor parameters.
- Headless demo scene now includes a lidar + state extractor and prints the
  resulting observation vector.
- Added a reinforcement-learning Luau API: `on_reset()` and
  `apply_action(actions_table)` callbacks, plus `add_reward(value)` and
  `finish_episode(done)` (also on the `engine` table) backed by
  `ScriptEngine::reward()` / `ScriptEngine::done()`.
- Added script scene commands `engine.set_translation(name, x, y, z)` and
  `engine.set_velocity(name, vx, vy, vz)` (`ScriptCommand` queue, bounds-checked)
  so Luau can reset, randomize and drive physics bodies.
- Added the RL episode interface on `fengine_sim::World`: `reset_episode()`
  (restore initial scene snapshot, rewind counters, call `on_reset()`),
  `apply_action(&[f32])`, `reward()`, `done()`, and `capture_initial_state()`.
- Added `SceneWorld::find_node_by_name`, `set_node_translation_by_name`,
  `set_node_linear_velocity_by_name` and `refresh_queries()`.
- Added `crates/fengine-py`: a PyO3 + rust-numpy Python extension (built with
  maturin, `pyproject.toml`) exposing `fengine.VecEnv(project_path, num_envs,
  dt)`. It loads a `.fproj` (scene + entry script → `Scenario`), spawns a pool
  of independent worlds, and `step(actions)` steps the pool in parallel with
  rayon while the GIL is released, returning numpy `(observations, rewards,
  dones)` arrays (`float32`/`bool`). Finished worlds auto-reset via
  `reset_episode()`. Also provides `reset()`, `observe()` and the `num_envs` /
  `obs_dim` / `action_dim` / `dt` properties.
- Added the `examples/rl-project` demo project (car + obstacle + lidar + state
  extractor + RL Luau script) and `crates/fengine-py/examples/random_rollout.py`.
- Vendored the new dependencies (pyo3, numpy/rust-numpy, rayon, ndarray,
  target-lexicon and friends) into `libs/`.

## [0.1.0-alpha.1] - 2026-12-22

Windows x64 alpha release of the FEngine Editor.

### Added
  added bounded arm IK targets and recovery from corrupt runtime body state.
- Hardened project asset, scene, glTF/GLB, Luau, audio, Vulkan and VFS input handling,
  including a Windows empty-memory-map fix.
- Added regression tests for malformed assets, unsafe paths, scripting budgets,
- Added a reproducible Windows x64 Editor release package workflow.

### Fixed
- Preserved vendored dependency checksum integrity across Windows Git checkouts.

### Changed
- Switched to a proprietary license (`LICENSE`, FEngine Team); removed
  all sale and transfer-of-rights materials.

### Release notes
- This is a private, unsigned Windows x64 pre-release. Extract the ZIP and run
  `FEngineEditor.exe`; the package includes the README and applicable license texts.
- Android and iOS binaries are not included. Android targets are type-checked in CI;
  iOS builds still require macOS and Xcode and are not verified end-to-end.
- The source and binary are proprietary and are for authorized repository users;
  redistribution requires written permission.

## [0.1.0-alpha] - 2026-12-13

First public early-access release preparation.

### Fixed — export was rewritten end-to-end
- **Android:** added the missing `android_main` entry point and the
  required winit `android-native-activity` feature (exported APKs crashed
  on launch); the player now extracts bundled APK assets to the app's
  private storage on startup; APK asset reads fixed (streaming assets).
  The editor now generates a complete Gradle project and builds a real,
  signed, installable `.apk` (arm64 + x86_64) via `build_apk.ps1`, which
  auto-detects or installs the SDK/NDK/JDK/Gradle/Rust targets.
- **Windows:** robust cargo discovery (PATH, `CARGO_HOME`, portable
  `.toolchain`); the scene currently open in the editor (including
  unsaved changes) is always exported; output folder is cleaned and the
  result verified (scene + exe must exist); a host C compiler is
  provisioned automatically (portable MinGW) when the machine has none;
  workaround for GNU ld failing to link the player cdylib; MinGW runtime
  DLLs are copied next to the exe.
- **Core:** Android event loop now receives the `AndroidApp` from
  `android_main`; window/RHI are dropped on suspend so Android/iOS
  resume recreates the surface instead of showing a dead black screen.
- **iOS generation:** complete `Info.plist` (version keys), static
  library copy step in `build_ios.sh`, `LIBRARY_SEARCH_PATHS`, LF line
  endings in generated shell scripts.
- Vendored crates: repaired `.cargo-checksum.json` drift (760 files)
  that broke `--offline` builds.

### Added
- `tools/setup_toolchain.ps1` — one-command portable toolchain
  recreation (Rust, JDK 17, Android SDK/NDK, Gradle, MinGW) into
  `.toolchain/`; `tools/env.ps1` loads it into a shell session.
- `THIRD_PARTY_LICENSES.md` — license list for all 515 vendored crates.
- `docs/QUICKSTART.md`.
- CI workflow (Windows test build; Android target checks).

### Known limitations
- iOS builds require macOS + Xcode and are not yet verified end-to-end.
- Android on-device runtime testing is ongoing (APK build is verified).
- Windows builds are unsigned (no code-signing certificate), so
  SmartScreen may warn on first launch.
- Version 0.1.0: APIs and project formats may change before 1.0.
