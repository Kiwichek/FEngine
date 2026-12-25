# ozz skeletal animation

FEngine uses the published `ozz-animation-rs` `0.11.0` runtime crate. The
crate is vendored under `libs/` with its required runtime dependencies, so the
workspace can continue to build from the local source registry configured in
`.cargo/config.toml`.

## Scene component

`fengine_scene::SkeletonComponent` stores external `.ozz` resource references:

```json
{
  "skeleton_path": "assets/character/skeleton.ozz",
  "animation_path": "assets/character/idle.ozz",
  "playback_speed": 1.0,
  "looping": true,
  "playing": true,
  "start_time": 0.0
}
```

`SceneWorld::load_skeletons` creates an `OzzAnimationPlayer` for each component.
`SceneWorld::update_animations` samples clips and computes model-space joint
matrices using ozz's `SamplingJob` and `LocalToModelJob`. The current editor
also exposes the hierarchy as parent-child debug lines through the existing
`SceneFrameDrawData::debug_lines` path.

The resource paths are checked as regular files and limited to 64 MiB before
the ozz archive reader opens them. Scene snapshots store paths and playback
settings; runtime objects and poses are rebuilt after restore.

## Toolchain and asset limits

`ozz-animation-rs 0.11.0` uses `std::simd`, which remains nightly-only for the
toolchains used by this workspace. `rust-toolchain.toml` pins
`nightly-2025-10-14`, and `tools/setup_toolchain.ps1` installs that toolchain.
The upstream crate provides runtime loading and sampling only. FEngine does not
convert glTF skin/joint data into `.ozz` resources; assets still need to be
exported with the official ozz offline tools. The forward Vulkan pass currently
does not upload a joint palette or perform GPU vertex skinning, so the
integration supplies the complete runtime pose and debug visualization while
rendered skinned meshes remain a follow-up RHI feature.
