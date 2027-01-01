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
matrices using ozz's `SamplingJob` and `LocalToModelJob`. An optional
`morph_animation_path` points to a baked `.morph.json` clip whose weights are
sampled in sync and applied to matching `MeshRendererComponent` nodes. The
editor also exposes the hierarchy as parent-child debug lines through the
existing `SceneFrameDrawData::debug_lines` path and lets you add, edit and
remove the `Skeleton (ozz)` component in the inspector.

The resource paths are checked as regular files and limited to 64 MiB before
the ozz archive reader opens them. Scene snapshots store paths and playback
settings; runtime objects and poses are rebuilt after restore.

## GPU vertex skinning

Skinned glTF meshes are deformed in the Vulkan scene pass:

- **Mesh data.** `load_gltf_meshes` reads `JOINTS_0..JOINTS_3` and
  `WEIGHTS_0..WEIGHTS_3` (up to sixteen influences per vertex on `MeshVertex`),
  finds the skin used by the node referencing the mesh, and stores the skin
  joint node names plus `inverseBindMatrices` in `MeshData::skin`. Weights are
  clamped to be non-negative, normalized across all sixteen lanes and indices
  outside the skin joint list are rejected. glTF itself allows one skin per
  mesh node, so one skin per mesh is the format limit rather than an engine
  restriction.
- **Morph targets.** Any number of glTF morph targets is loaded. Their
  `POSITION`/`NORMAL` deltas are stored vertex-major on
  `MeshData::morph_deltas` with `morph_target_count` and glTF `mesh.weights`
  defaults. At upload time the deltas go into a per-mesh storage buffer (one
  `SceneMorphDelta` per vertex and target), and per-frame weights go into a
  separate storage buffer (`SceneFrameDrawData::morph_weights`,
  `SceneDrawItem::morph_offset`/`morph_count`). The vertex shader loops over
  the mesh's targets and adds `sum(weight_i * delta_i)` before skinning.
  Morph weights are animated through the optional `.morph.json` clip (see
  below) and can also be edited in the inspector via
  `MeshRendererComponent::morph_weights`.
- **Joint mapping.** `SceneWorld::skin_palette(node_id, skin)` finds the
  nearest node at or above `node_id` with a `SkeletonComponent`
  (`SceneWorld::find_skeleton_ancestor`), matches each glTF skin joint name
  against the ozz skeleton's joint names (`OzzAnimationPlayer::joints`), and
  produces
  `palette[i] = mesh_from_skeleton * ozz_model_matrix[joint] * inverse_bind_matrix[i]`
  in glTF skin-joint order. `mesh_from_skeleton` (`inverse(mesh_world) *
  skeleton_world`) lets a mesh node be a child of the skeleton node with any
  local transform: the shader applies the mesh node's model matrix afterwards,
  so vertices end up in the correct world position. Joints not present in the
  ozz skeleton fall back to identity.
- **Frame palette.** The editor and player append each skinned draw item's
  palette to `SceneFrameDrawData::skin_palettes` and set
  `SceneDrawItem::skin_offset`/`skin_count`. Items without a skeleton pose or
  skin use `skin_count = 0` and render as static meshes.
- **Shader.** `SceneVertex` carries `joints: [u16; 16]` and `weights: [f32; 16]`
  and uses 12 vertex attributes (position, normal, uv, color + four joint/weight
  sets). The Vulkan mesh pipeline binds a per-frame palette storage buffer, a
  per-frame morph weight storage buffer (`@group(0) @binding(2)`) and a
  per-mesh morph delta storage buffer (`@group(2) @binding(0)`). The WGSL vertex
  shader applies morph deltas, blends the sixteen skin matrices
  (`sum(w_i * palette[j_i])`) for position and normal, then applies the node's
  model matrix. The palette buffer is capped at 16 384 matrices and morph
  weights at 8 192 floats per frame; draw-data ranges are validated before
  recording.

### Limitations

- glTF has no more than four `JOINTS_n`/`WEIGHTS_n` sets, which are all
  supported. Meshes with more than one skin are not a glTF construct; the
  loader associates each mesh with the first skin found on a referencing node.
- Morph target count is unbounded by the format, but per-mesh deltas are capped
  by `MAX_MORPH_DELTAS_PER_MESH` (4M entries) and per-frame morph weights by
  `MAX_SCENE_MORPH_WEIGHTS`.
- Morph weight animation is carried in a `.morph.json` sidecar rather than
  inside the ozz clip (ozz animations have no morph tracks). If a
  `SkeletonComponent` references such a sidecar, `SceneWorld::update_animations`
  samples it in sync with the ozz clip and writes the sampled weights into
  matching scene nodes with `MeshRendererComponent` by node name.
- `SceneWorld::import_gltf_hierarchy` preserves the glTF parent/child node
  hierarchy, node transforms and default morph weights. The animated pose
  itself still comes from the ozz clip; glTF joint node transforms act as the
  rest pose and are not updated by animation.

## Baking glTF to `.ozz`

`fengine_scene::ozz_bake::bake_gltf_to_ozz(gltf_path, out_dir)` converts a
glTF file into `.ozz` archives without external tools:

```rust
let baked = fengine_scene::ozz_bake::bake_gltf_to_ozz("character.gltf", "assets/character")?;
// baked.skeleton_path
// baked.animation_paths
// baked.morph_paths (parallel Option<PathBuf> .morph.json sidecars)
```

- **Skeleton:** uses the first glTF skin but also includes every node targeted
  by a translation/rotation/scale channel (non-joint props, parents, etc.) and
  all their ancestors, so non-joint animations and the node hierarchy work
  through `OzzAnimationPlayer`. Joints are emitted in parent-before-child order
  with stable names (unnamed nodes become `joint_<node index>`) and node rest
  transforms as local-space ozz rest poses. A warning is logged when the
  skin's `inverseBindMatrices` do not match the node rest pose.
- **Animations:** every glTF animation becomes one clip. `LINEAR` and `STEP`
  channels are sampled on the union of their key times; if any channel is
  `CUBICSPLINE`, the clip is sampled on a dense 60 Hz uniform grid (capped at
  4096 timepoints) so the Hermite curve is preserved accurately after loading.
  Unanimated properties keep the joint rest values.
- **Morph weights:** glTF `weights` channels are baked into a `.morph.json`
  sidecar clip per animation, sampled on the same 60 Hz grid. Assign it to
  `SkeletonComponent::morph_animation_path` (editor: `Morph Clip` field) to
  animate `MeshRendererComponent::morph_weights` on scene nodes whose names
  match the glTF target node names.
- **Format:** the writer emits the ozz archive layout read by
  `ozz-animation-rs` (`Skeleton::from_path` / `Animation::from_path`) with
  half-float translation/scale keys and quantized quaternion keys; morph clips
  are JSON.
- **Editor:** right-click a model in the Asset Browser and choose
  `Bake to .ozz` to write `<model>_skeleton.ozz`, `<model>_<animation>.ozz` and
  `<model>_<animation>.morph.json` next to the glTF file.

Remaining limitations: a glTF file's animations are baked against the first
skin; non-joint animated nodes are exported as extra skeleton joints; cubic
splines are resampled at 60 Hz (up to 4096 timepoints) rather than stored as
native ozz cubic keys.

## Toolchain and asset limits

`ozz-animation-rs 0.11.0` uses `std::simd`, which remains nightly-only for the
toolchains used by this workspace. `rust-toolchain.toml` pins
`nightly-2025-10-14`, and `tools/setup_toolchain.ps1` installs that toolchain.
The upstream crate provides runtime loading and sampling only.
