//! Integration tests for the ozz skeletal animation runtime.
//!
//! The helpers below write minimal valid `.ozz` archives. They follow the
//! format read by `ozz-animation-rs` (`Archive` endian tag, null-terminated
//! tags, little-endian fields) so the tests run against the real runtime
//! without depending on external assets or the official ozz exporters.

use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use fengine_math::Vec3;
use fengine_scene::mesh::{
    load_gltf_meshes_with_root, morph_vertex, skin_vertex_position, MeshData, MeshSkin,
};
use fengine_scene::{OzzAnimationPlayer, SceneWorld, SkeletonComponent};

struct ArchiveWriter {
    bytes: Vec<u8>,
}

impl ArchiveWriter {
    fn new() -> Self {
        // Little-endian archive marker (`Endian::from_tag` treats nonzero as little).
        Self { bytes: vec![1] }
    }

    fn u8(&mut self, value: u8) {
        self.bytes.push(value);
    }

    fn u16(&mut self, value: u16) {
        self.bytes.extend_from_slice(&value.to_le_bytes());
    }

    fn i16(&mut self, value: i16) {
        self.bytes.extend_from_slice(&value.to_le_bytes());
    }

    fn u32(&mut self, value: u32) {
        self.bytes.extend_from_slice(&value.to_le_bytes());
    }

    fn f32(&mut self, value: f32) {
        self.bytes.extend_from_slice(&value.to_le_bytes());
    }

    fn tag(&mut self, tag: &str) {
        self.bytes.extend_from_slice(tag.as_bytes());
        self.bytes.push(0);
    }

    fn save(&self, path: &Path) {
        std::fs::write(path, &self.bytes).unwrap();
    }
}

fn f16(value: f32) -> u16 {
    let n = value.to_bits();
    if (n & 0x7FFF_FFFF) == 0 {
        return (n >> 16) as u16;
    }
    let sign = (n >> 16) & 0x8000;
    let expo = (((n & 0x7f80_0000) - 0x3800_0000) >> 13) & 0x7c00;
    let base = (n >> 13) & 0x03ff;
    (sign | expo | base) as u16
}

fn temp_dir(name: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!(
        "fengine_ozz_test_{name}_{}_{nanos}",
        std::process::id()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// Writes a two-joint skeleton (`root` -> `child`) whose rest pose has the
/// child one unit above the root.
fn write_skeleton(path: &Path) {
    let mut w = ArchiveWriter::new();
    w.tag("ozz-skeleton");
    w.u32(2); // version
    w.u32(2); // joints

    // `from_archive` skips this character count and then reads null-terminated
    // joint names.
    w.u32(0);
    w.tag("root");
    w.tag("child");

    w.i16(-1);
    w.i16(0);

    // One SoaTransform holds four joints. Fields are SoA: translation x/y/z,
    // rotation x/y/z/w and scale x/y/z, each with four lanes (40 f32 total).
    let mut rest = Vec::with_capacity(40);
    // Translation: joint 0 at origin, joint 1 at (0, 1, 0).
    rest.extend_from_slice(&[0.0, 0.0, 0.0, 0.0]); // x
    rest.extend_from_slice(&[0.0, 1.0, 0.0, 0.0]); // y
    rest.extend_from_slice(&[0.0, 0.0, 0.0, 0.0]); // z
    rest.extend_from_slice(&[0.0; 12]); // rotation xyz
    rest.extend_from_slice(&[1.0; 4]); // rotation w
    rest.extend_from_slice(&[1.0; 12]); // scale xyz
    assert_eq!(rest.len(), 40);
    for value in rest {
        w.f32(value);
    }
    w.save(path);
}

/// Writes a two-track, four-timepoint animation (duration 46 s) whose first
/// track moves the root from (1, 2, 4) to (2, 4, 8) over the first second.
/// The keyframe layout mirrors the sampling unit test in the vendored crate.
fn write_animation(path: &Path) {
    let rotation = [65531u16, 65533, 32766];
    let identity_scale = [f16(1.0), f16(1.0), f16(1.0)];

    let timepoints = [0.0f32, 0.5 / 46.0, 0.8 / 46.0, 1.0];
    let t_ratios = [0u8, 0, 0, 0, 1, 3, 3, 3, 2, 3];
    let t_previouses = [0u16, 0, 0, 0, 4, 4, 4, 4, 4, 1];
    let translations: [[u16; 3]; 10] = [
        [f16(1.0), f16(2.0), f16(4.0)],
        [0, 0, 0],
        [0, 0, 0],
        [0, 0, 0],
        [f16(1.0), f16(2.0), f16(4.0)],
        [0, 0, 0],
        [0, 0, 0],
        [0, 0, 0],
        [f16(2.0), f16(4.0), f16(8.0)],
        [f16(2.0), f16(4.0), f16(8.0)],
    ];
    let const_ratios = [0u8, 0, 0, 0, 3, 3, 3, 3];
    let const_previouses = [0u16, 0, 0, 0, 4, 4, 4, 4];

    let mut w = ArchiveWriter::new();
    w.tag("ozz-animation");
    w.u32(7); // version
    w.f32(46.0); // duration
    w.u32(2); // tracks
    w.u32(0); // name length
    w.u32(timepoints.len() as u32);
    w.u32(translations.len() as u32);
    w.u32(8); // rotation keys
    w.u32(8); // scale keys
    w.u32(0); // t iframe entries
    w.u32(0); // t iframe descriptors
    w.u32(0); // r iframe entries
    w.u32(0); // r iframe descriptors
    w.u32(0); // s iframe entries
    w.u32(0); // s iframe descriptors

    for time in timepoints {
        w.f32(time);
    }
    // Ratios are stored as bytes while there are at most 255 timepoints.
    for ratio in t_ratios {
        w.u8(ratio);
    }
    for previous in t_previouses {
        w.u16(previous);
    }
    w.f32(0.0); // t iframe interval
    for key in translations {
        for component in key {
            w.u16(component);
        }
    }

    for ratio in const_ratios {
        w.u8(ratio);
    }
    for previous in const_previouses {
        w.u16(previous);
    }
    w.f32(0.0); // r iframe interval
    for _ in 0..8 {
        for component in rotation {
            w.u16(component);
        }
    }

    for ratio in const_ratios {
        w.u8(ratio);
    }
    for previous in const_previouses {
        w.u16(previous);
    }
    w.f32(0.0); // s iframe interval
    for _ in 0..8 {
        for component in identity_scale {
            w.u16(component);
        }
    }

    w.save(path);
}

fn push_f32_bytes(bytes: &mut Vec<u8>, values: &[f32]) {
    for value in values {
        bytes.extend_from_slice(&value.to_le_bytes());
    }
}

fn push_u16_bytes(bytes: &mut Vec<u8>, values: &[u16]) {
    for value in values {
        bytes.extend_from_slice(&value.to_le_bytes());
    }
}

fn push_u32_bytes(bytes: &mut Vec<u8>, values: &[u32]) {
    for value in values {
        bytes.extend_from_slice(&value.to_le_bytes());
    }
}

/// Writes a single-triangle skinned glTF whose skin references joints `root`
/// and `child`. `child` has an inverse bind matrix translating it down by one
/// unit, matching the rest pose of `write_skeleton`. Vertex 2 uses both joint
/// sets (four influences) and the mesh has one position/normal morph target
/// with default weight 0.5.
fn write_skinned_gltf(dir: &Path) -> PathBuf {
    let mut bin = Vec::with_capacity(536);
    // Positions (3 x vec3).
    push_f32_bytes(&mut bin, &[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0]);
    // JOINTS_0 (3 x vec4 u16).
    push_u16_bytes(&mut bin, &[0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0]);
    // WEIGHTS_0 (3 x vec4 f32).
    push_f32_bytes(
        &mut bin,
        &[1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.2, 0.2, 0.0, 0.0],
    );
    // Indices (3 x u32).
    push_u32_bytes(&mut bin, &[0, 1, 2]);
    // Inverse bind matrices (column-major): root identity, child translate(0,-1,0).
    push_f32_bytes(
        &mut bin,
        &[
            1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
        ],
    );
    push_f32_bytes(
        &mut bin,
        &[
            1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, -1.0, 0.0, 1.0,
        ],
    );
    // JOINTS_1 (3 x vec4 u16).
    push_u16_bytes(&mut bin, &[0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0]);
    // WEIGHTS_1 (3 x vec4 f32).
    push_f32_bytes(
        &mut bin,
        &[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.2, 0.0, 0.0, 0.0],
    );
    // Morph target POSITION deltas (3 x vec3).
    push_f32_bytes(&mut bin, &[0.0, 2.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0]);
    // Morph target NORMAL deltas (3 x vec3).
    push_f32_bytes(&mut bin, &[0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]);
    // JOINTS_2 (3 x vec4 u16).
    push_u16_bytes(&mut bin, &[0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0]);
    // WEIGHTS_2 (3 x vec4 f32).
    push_f32_bytes(
        &mut bin,
        &[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.2, 0.0, 0.0, 0.0],
    );
    // JOINTS_3 (3 x vec4 u16).
    push_u16_bytes(&mut bin, &[0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
    // WEIGHTS_3 (3 x vec4 f32).
    push_f32_bytes(
        &mut bin,
        &[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.2, 0.0, 0.0, 0.0],
    );
    assert_eq!(bin.len(), 536);
    std::fs::write(dir.join("skin.bin"), &bin).unwrap();

    let json = r#"{
  "asset": { "version": "2.0" },
  "buffers": [{ "uri": "skin.bin", "byteLength": 536 }],
  "bufferViews": [
    { "buffer": 0, "byteOffset": 0, "byteLength": 36, "target": 34962 },
    { "buffer": 0, "byteOffset": 36, "byteLength": 24, "target": 34962 },
    { "buffer": 0, "byteOffset": 60, "byteLength": 48, "target": 34962 },
    { "buffer": 0, "byteOffset": 108, "byteLength": 12, "target": 34963 },
    { "buffer": 0, "byteOffset": 120, "byteLength": 128 },
    { "buffer": 0, "byteOffset": 248, "byteLength": 24, "target": 34962 },
    { "buffer": 0, "byteOffset": 272, "byteLength": 48, "target": 34962 },
    { "buffer": 0, "byteOffset": 320, "byteLength": 36, "target": 34962 },
    { "buffer": 0, "byteOffset": 356, "byteLength": 36, "target": 34962 },
    { "buffer": 0, "byteOffset": 392, "byteLength": 24, "target": 34962 },
    { "buffer": 0, "byteOffset": 416, "byteLength": 48, "target": 34962 },
    { "buffer": 0, "byteOffset": 464, "byteLength": 24, "target": 34962 },
    { "buffer": 0, "byteOffset": 488, "byteLength": 48, "target": 34962 }
  ],
  "accessors": [
    { "bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3", "min": [0.0, 0.0, 0.0], "max": [1.0, 1.0, 0.0] },
    { "bufferView": 1, "componentType": 5123, "count": 3, "type": "VEC4" },
    { "bufferView": 2, "componentType": 5126, "count": 3, "type": "VEC4" },
    { "bufferView": 3, "componentType": 5125, "count": 3, "type": "SCALAR" },
    { "bufferView": 4, "componentType": 5126, "count": 2, "type": "MAT4" },
    { "bufferView": 5, "componentType": 5123, "count": 3, "type": "VEC4" },
    { "bufferView": 6, "componentType": 5126, "count": 3, "type": "VEC4" },
    { "bufferView": 7, "componentType": 5126, "count": 3, "type": "VEC3" },
    { "bufferView": 8, "componentType": 5126, "count": 3, "type": "VEC3" },
    { "bufferView": 9, "componentType": 5123, "count": 3, "type": "VEC4" },
    { "bufferView": 10, "componentType": 5126, "count": 3, "type": "VEC4" },
    { "bufferView": 11, "componentType": 5123, "count": 3, "type": "VEC4" },
    { "bufferView": 12, "componentType": 5126, "count": 3, "type": "VEC4" }
  ],
  "meshes": [{
    "weights": [0.5],
    "primitives": [{
      "attributes": {
        "POSITION": 0,
        "JOINTS_0": 1,
        "WEIGHTS_0": 2,
        "JOINTS_1": 5,
        "WEIGHTS_1": 6,
        "JOINTS_2": 9,
        "WEIGHTS_2": 10,
        "JOINTS_3": 11,
        "WEIGHTS_3": 12
      },
      "indices": 3,
      "targets": [{
        "POSITION": 7,
        "NORMAL": 8
      }]
    }]
  }],
  "nodes": [
    { "name": "root", "children": [1] },
    { "name": "child", "translation": [0.0, 1.0, 0.0] },
    { "name": "MeshNode", "mesh": 0, "skin": 0 }
  ],
  "skins": [{ "joints": [0, 1], "inverseBindMatrices": 4 }],
  "scenes": [{ "nodes": [0, 2] }],
  "scene": 0
}"#;
    let path = dir.join("skin.gltf");
    std::fs::write(&path, json).unwrap();
    path
}
fn assert_vec3(actual: Vec3, expected: Vec3) {
    assert!(
        (actual - expected).length() < 1e-2,
        "expected {expected:?}, got {actual:?}"
    );
}

fn spawn_animated_node(
    world: &mut SceneWorld,
    skeleton: &Path,
    animation: &Path,
) -> fengine_scene::NodeId {
    let id = world.spawn_node("Character", None);
    world.nodes[id].skeleton = Some(SkeletonComponent {
        skeleton_path: skeleton.to_string_lossy().to_string(),
        animation_path: Some(animation.to_string_lossy().to_string()),
        ..Default::default()
    });
    id
}

#[test]
fn samples_animation_and_respects_loop_bounds() {
    let dir = temp_dir("sample");
    let skeleton = dir.join("skeleton.ozz");
    let animation = dir.join("walk.ozz");
    write_skeleton(&skeleton);
    write_animation(&animation);

    let mut world = SceneWorld::new();
    let id = spawn_animated_node(&mut world, &skeleton, &animation);
    world.load_skeletons();

    let pose = world
        .skeleton_pose(id)
        .expect("skeleton runtime was not built");
    assert_eq!(pose.len(), 2);
    // At start_time 0 the root is at (1, 2, 4); the clip animates the child
    // track to the origin, so it inherits the root position.
    assert_vec3(
        pose[0].transform_point3(Vec3::ZERO),
        Vec3::new(1.0, 2.0, 4.0),
    );
    assert_vec3(
        pose[1].transform_point3(Vec3::ZERO),
        Vec3::new(1.0, 2.0, 4.0),
    );

    let lines = world.skeleton_debug_lines(id);
    assert_eq!(lines.len(), 1);
    assert_vec3(Vec3::from_array(lines[0].0), Vec3::new(1.0, 2.0, 4.0));
    assert_vec3(Vec3::from_array(lines[0].1), Vec3::new(1.0, 2.0, 4.0));

    // 0.65 s is halfway between the keys at 0.5 s and 0.8 s.
    world.update_animations(0.65);
    let pose = world.skeleton_pose(id).unwrap();
    assert_vec3(
        pose[0].transform_point3(Vec3::ZERO),
        Vec3::new(1.5, 3.0, 6.0),
    );

    world.update_animations(0.15);
    let pose = world.skeleton_pose(id).unwrap();
    assert_vec3(
        pose[0].transform_point3(Vec3::ZERO),
        Vec3::new(2.0, 4.0, 8.0),
    );

    // Past the end (0.8 s + 45.2 s = 46 s) the loop wraps back to the first key.
    world.update_animations(45.2);
    let pose = world.skeleton_pose(id).unwrap();
    assert_vec3(
        pose[0].transform_point3(Vec3::ZERO),
        Vec3::new(1.0, 2.0, 4.0),
    );

    // Without looping the clip clamps at its final key.
    world.nodes[id].skeleton.as_mut().unwrap().looping = false;
    world.nodes[id].skeleton.as_mut().unwrap().start_time = 0.0;
    world.load_skeletons();
    world.update_animations(100.0);
    let pose = world.skeleton_pose(id).unwrap();
    assert_vec3(
        pose[0].transform_point3(Vec3::ZERO),
        Vec3::new(2.0, 4.0, 8.0),
    );

    std::fs::remove_dir_all(dir).ok();
}

#[test]
fn skeleton_without_animation_uses_rest_pose() {
    let dir = temp_dir("rest");
    let skeleton = dir.join("skeleton.ozz");
    write_skeleton(&skeleton);

    let mut world = SceneWorld::new();
    let id = world.spawn_node("Character", None);
    world.nodes[id].skeleton = Some(SkeletonComponent {
        skeleton_path: skeleton.to_string_lossy().to_string(),
        ..Default::default()
    });
    world.load_skeletons();

    let pose = world.skeleton_pose(id).expect("rest pose was not built");
    assert_vec3(
        pose[0].transform_point3(Vec3::ZERO),
        Vec3::new(0.0, 0.0, 0.0),
    );
    assert_vec3(
        pose[1].transform_point3(Vec3::ZERO),
        Vec3::new(0.0, 1.0, 0.0),
    );

    let lines = world.skeleton_debug_lines(id);
    assert_eq!(lines.len(), 1);
    assert_vec3(Vec3::from_array(lines[0].0), Vec3::new(0.0, 1.0, 0.0));
    assert_vec3(Vec3::from_array(lines[0].1), Vec3::new(0.0, 0.0, 0.0));

    // Updating without a clip must not move the rest pose.
    world.update_animations(1.0);
    let pose = world.skeleton_pose(id).unwrap();
    assert_vec3(
        pose[1].transform_point3(Vec3::ZERO),
        Vec3::new(0.0, 1.0, 0.0),
    );

    std::fs::remove_dir_all(dir).ok();
}

#[test]
fn restore_rebuilds_skeleton_runtime() {
    let dir = temp_dir("restore");
    let skeleton = dir.join("skeleton.ozz");
    let animation = dir.join("walk.ozz");
    write_skeleton(&skeleton);
    write_animation(&animation);

    let mut source = SceneWorld::new();
    spawn_animated_node(&mut source, &skeleton, &animation);
    let snapshot = source.snapshot();

    let mut restored = SceneWorld::new();
    restored.try_restore(snapshot).unwrap();
    let restored_id = restored
        .nodes
        .iter()
        .find(|(_, node)| node.skeleton.is_some())
        .map(|(id, _)| id)
        .expect("restored node is missing");
    assert!(restored.skeleton_pose(restored_id).is_some());

    restored.update_animations(0.65);
    let pose = restored.skeleton_pose(restored_id).unwrap();
    assert_vec3(
        pose[0].transform_point3(Vec3::ZERO),
        Vec3::new(1.5, 3.0, 6.0),
    );

    std::fs::remove_dir_all(dir).ok();
}

#[test]
fn gltf_skin_attributes_map_onto_ozz_joints() {
    let dir = temp_dir("gltf_skin");
    let skeleton = dir.join("skeleton.ozz");
    let animation = dir.join("walk.ozz");
    write_skeleton(&skeleton);
    write_animation(&animation);
    let gltf_path = write_skinned_gltf(&dir);

    let meshes = load_gltf_meshes_with_root(&gltf_path, &dir).unwrap();
    assert_eq!(meshes.len(), 1);
    let mesh: &MeshData = &meshes[0];
    let skin: &MeshSkin = mesh.skin.as_ref().expect("gltf skin was not parsed");
    assert_eq!(
        skin.joint_names,
        vec!["root".to_string(), "child".to_string()]
    );
    assert_eq!(skin.inverse_bind_matrices.len(), 2);
    assert_eq!(mesh.vertices.len(), 3);
    assert_eq!(mesh.default_morph_weights, vec![0.5]);
    assert_eq!(mesh.morph_target_count, 1);
    assert_eq!(
        mesh.vertices[0].joints,
        [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
    );
    assert_eq!(
        mesh.vertices[0].weights,
        [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    );
    assert_eq!(
        mesh.vertices[1].joints,
        [1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
    );
    assert_eq!(
        mesh.vertices[1].weights,
        [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    );
    assert_eq!(
        mesh.vertices[2].joints,
        [0, 1, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0]
    );
    assert_eq!(
        mesh.vertices[2].weights,
        [0.2, 0.2, 0.0, 0.0, 0.2, 0.0, 0.0, 0.0, 0.2, 0.0, 0.0, 0.0, 0.2, 0.0, 0.0, 0.0]
    );
    assert_eq!(mesh.morph_deltas[0].position, [0.0, 2.0, 0.0]);
    assert_eq!(mesh.morph_deltas[0].normal, [0.0, 0.0, 1.0]);
    let morphed = morph_vertex(
        Vec3::from_array(mesh.vertices[0].pos),
        Vec3::from_array(mesh.vertices[0].normal),
        &mesh.morph_deltas,
        mesh.morph_target_count,
        0,
        &mesh.default_morph_weights,
    );
    assert_vec3(morphed.0, Vec3::new(0.0, 1.0, 0.0));
    assert_vec3(morphed.1, Vec3::new(0.0, 1.0, 0.5));

    let mut world = SceneWorld::new();
    let id = world.spawn_node("Character", None);
    world.nodes[id].skeleton = Some(SkeletonComponent {
        skeleton_path: skeleton.to_string_lossy().to_string(),
        ..Default::default()
    });
    world.load_skeletons();

    // Rest pose: child model is translate(0,1,0), and its inverse bind matrix
    // cancels that offset, so both palette entries are identity.
    let palette = world
        .skin_palette(id, skin)
        .expect("skin palette was not built");
    assert_eq!(palette.len(), 2);
    let root_palette_pos = palette[0].transform_point3(Vec3::ZERO);
    let child_palette_pos = palette[1].transform_point3(Vec3::ZERO);
    assert_vec3(root_palette_pos, Vec3::ZERO);
    assert_vec3(child_palette_pos, Vec3::ZERO);

    let v0 = mesh.vertices[0];
    let v1 = mesh.vertices[1];
    let v2 = mesh.vertices[2];
    let p0 = skin_vertex_position(Vec3::from_array(v0.pos), v0.joints, v0.weights, &palette);
    let p1 = skin_vertex_position(Vec3::from_array(v1.pos), v1.joints, v1.weights, &palette);
    let p2 = skin_vertex_position(Vec3::from_array(v2.pos), v2.joints, v2.weights, &palette);
    assert_vec3(p0, Vec3::new(0.0, 0.0, 0.0));
    assert_vec3(p1, Vec3::new(1.0, 0.0, 0.0));
    assert_vec3(p2, Vec3::new(0.0, 1.0, 0.0));

    // Animate: at t=0 the root sits at (1,2,4) and the child inherits it, so
    // the child palette includes the inverse bind offset.
    world.nodes[id].skeleton.as_mut().unwrap().animation_path =
        Some(animation.to_string_lossy().to_string());
    world.load_skeletons();
    let palette = world
        .skin_palette(id, skin)
        .expect("animated skin palette was not built");
    let p1 = skin_vertex_position(Vec3::from_array(v1.pos), v1.joints, v1.weights, &palette);
    assert_vec3(p1, Vec3::new(2.0, 1.0, 4.0));
    let p2 = skin_vertex_position(Vec3::from_array(v2.pos), v2.joints, v2.weights, &palette);
    assert_vec3(p2, Vec3::new(1.0, 2.4, 4.0));

    // The vertex follows the sampled pose over time.
    world.update_animations(0.65);
    let palette = world
        .skin_palette(id, skin)
        .expect("animated skin palette was not built");
    let p1 = skin_vertex_position(Vec3::from_array(v1.pos), v1.joints, v1.weights, &palette);
    assert_vec3(p1, Vec3::new(2.5, 2.0, 6.0));

    // Joints missing from the ozz skeleton fall back to identity.
    let mut missing = skin.clone();
    missing.joint_names[0] = "not_a_joint".to_string();
    let palette = world.skin_palette(id, &missing).unwrap();
    assert_vec3(palette[0].transform_point3(Vec3::ZERO), Vec3::ZERO);
    assert_eq!(palette[0].to_cols_array_2d()[0][0], 1.0);

    std::fs::remove_dir_all(dir).ok();
}

#[test]
fn invalid_resources_are_rejected() {
    let dir = temp_dir("invalid");
    let garbage = dir.join("garbage.ozz");
    std::fs::write(&garbage, b"not an ozz archive").unwrap();
    let skeleton = dir.join("skeleton.ozz");
    write_skeleton(&skeleton);

    // Empty path is rejected before touching the filesystem.
    let empty = SkeletonComponent::default();
    assert!(OzzAnimationPlayer::load(&empty).is_err());

    // Missing skeleton file.
    let missing = SkeletonComponent {
        skeleton_path: dir.join("missing.ozz").to_string_lossy().to_string(),
        ..Default::default()
    };
    assert!(OzzAnimationPlayer::load(&missing).is_err());

    // Corrupt skeleton archive.
    let corrupt = SkeletonComponent {
        skeleton_path: garbage.to_string_lossy().to_string(),
        ..Default::default()
    };
    assert!(OzzAnimationPlayer::load(&corrupt).is_err());

    // Valid skeleton with a corrupt animation archive.
    let bad_animation = SkeletonComponent {
        skeleton_path: skeleton.to_string_lossy().to_string(),
        animation_path: Some(garbage.to_string_lossy().to_string()),
        ..Default::default()
    };
    assert!(OzzAnimationPlayer::load(&bad_animation).is_err());

    // A world with a broken component keeps no runtime player.
    let mut world = SceneWorld::new();
    let id = spawn_animated_node(&mut world, &garbage, &garbage);
    world.load_skeletons();
    assert!(world.skeleton_pose(id).is_none());

    // Snapshots with an empty skeleton path are rejected.
    let mut invalid_world = SceneWorld::new();
    let bad_id = invalid_world.spawn_node("Bad", None);
    invalid_world.nodes[bad_id].skeleton = Some(SkeletonComponent::default());
    assert!(invalid_world.try_restore(invalid_world.snapshot()).is_err());

    std::fs::remove_dir_all(dir).ok();
}

fn write_animated_gltf(dir: &Path) -> PathBuf {
    let mut bin = Vec::with_capacity(420);
    push_f32_bytes(&mut bin, &[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0]);
    push_u16_bytes(&mut bin, &[0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0]);
    push_f32_bytes(
        &mut bin,
        &[1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.5, 0.5, 0.0, 0.0],
    );
    push_u32_bytes(&mut bin, &[0, 1, 2]);
    push_f32_bytes(
        &mut bin,
        &[
            1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
        ],
    );
    push_f32_bytes(
        &mut bin,
        &[
            1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, -1.0, 0.0, 1.0,
        ],
    );
    // Translation channel on root: times [0, 0.5, 1.0], values (0,0,0) -> (2,0,0) -> (0,0,0).
    push_f32_bytes(&mut bin, &[0.0, 0.5, 1.0]);
    push_f32_bytes(&mut bin, &[0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 0.0, 0.0]);
    // Rotation channel on child: 0 -> 90 degrees around Z.
    push_f32_bytes(&mut bin, &[0.0, 1.0]);
    push_f32_bytes(
        &mut bin,
        &[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.70710677, 0.70710677],
    );
    // Morph target POSITION deltas for MeshNode.
    push_f32_bytes(&mut bin, &[0.0, 2.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0]);
    // Morph weights channel: times [0, 1], values [0, 1].
    push_f32_bytes(&mut bin, &[0.0, 1.0]);
    push_f32_bytes(&mut bin, &[0.0, 1.0]);
    // Non-joint Prop translation channel: times [0, 1], values (0,0,0) -> (0,0,4).
    push_f32_bytes(&mut bin, &[0.0, 1.0]);
    push_f32_bytes(&mut bin, &[0.0, 0.0, 0.0, 0.0, 0.0, 4.0]);
    assert_eq!(bin.len(), 420);
    std::fs::write(dir.join("animated.bin"), &bin).unwrap();

    let json = r#"{
  "asset": { "version": "2.0" },
  "buffers": [{ "uri": "animated.bin", "byteLength": 420 }],
  "bufferViews": [
    { "buffer": 0, "byteOffset": 0, "byteLength": 36, "target": 34962 },
    { "buffer": 0, "byteOffset": 36, "byteLength": 24, "target": 34962 },
    { "buffer": 0, "byteOffset": 60, "byteLength": 48, "target": 34962 },
    { "buffer": 0, "byteOffset": 108, "byteLength": 12, "target": 34963 },
    { "buffer": 0, "byteOffset": 120, "byteLength": 128 },
    { "buffer": 0, "byteOffset": 248, "byteLength": 12 },
    { "buffer": 0, "byteOffset": 260, "byteLength": 36 },
    { "buffer": 0, "byteOffset": 296, "byteLength": 8 },
    { "buffer": 0, "byteOffset": 304, "byteLength": 32 },
    { "buffer": 0, "byteOffset": 336, "byteLength": 36, "target": 34962 },
    { "buffer": 0, "byteOffset": 372, "byteLength": 8 },
    { "buffer": 0, "byteOffset": 380, "byteLength": 8 },
    { "buffer": 0, "byteOffset": 388, "byteLength": 8 },
    { "buffer": 0, "byteOffset": 396, "byteLength": 24 }
  ],
  "accessors": [
    { "bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3", "min": [0.0, 0.0, 0.0], "max": [1.0, 1.0, 0.0] },
    { "bufferView": 1, "componentType": 5123, "count": 3, "type": "VEC4" },
    { "bufferView": 2, "componentType": 5126, "count": 3, "type": "VEC4" },
    { "bufferView": 3, "componentType": 5125, "count": 3, "type": "SCALAR" },
    { "bufferView": 4, "componentType": 5126, "count": 2, "type": "MAT4" },
    { "bufferView": 5, "componentType": 5126, "count": 3, "type": "SCALAR" },
    { "bufferView": 6, "componentType": 5126, "count": 3, "type": "VEC3" },
    { "bufferView": 7, "componentType": 5126, "count": 2, "type": "SCALAR" },
    { "bufferView": 8, "componentType": 5126, "count": 2, "type": "VEC4" },
    { "bufferView": 9, "componentType": 5126, "count": 3, "type": "VEC3" },
    { "bufferView": 10, "componentType": 5126, "count": 2, "type": "SCALAR" },
    { "bufferView": 11, "componentType": 5126, "count": 2, "type": "SCALAR" },
    { "bufferView": 12, "componentType": 5126, "count": 2, "type": "SCALAR" },
    { "bufferView": 13, "componentType": 5126, "count": 2, "type": "VEC3" }
  ],
  "meshes": [{
    "weights": [0.0],
    "primitives": [{
      "attributes": { "POSITION": 0, "JOINTS_0": 1, "WEIGHTS_0": 2 },
      "indices": 3,
      "targets": [{ "POSITION": 9 }]
    }]
  }],
  "nodes": [
    { "name": "root", "children": [1, 3] },
    { "name": "child", "translation": [0.0, 1.0, 0.0] },
    { "name": "MeshNode", "mesh": 0, "skin": 0 },
    { "name": "Prop" }
  ],
  "skins": [{ "joints": [0, 1], "inverseBindMatrices": 4 }],
  "animations": [{
    "name": "move",
    "samplers": [
      { "input": 5, "output": 6, "interpolation": "LINEAR" },
      { "input": 7, "output": 8, "interpolation": "LINEAR" },
      { "input": 10, "output": 11, "interpolation": "LINEAR" },
      { "input": 12, "output": 13, "interpolation": "LINEAR" }
    ],
    "channels": [
      { "sampler": 0, "target": { "node": 0, "path": "translation" } },
      { "sampler": 1, "target": { "node": 1, "path": "rotation" } },
      { "sampler": 2, "target": { "node": 2, "path": "weights" } },
      { "sampler": 3, "target": { "node": 3, "path": "translation" } }
    ]
  }],
  "scenes": [{ "nodes": [0, 2] }],
  "scene": 0
}"#;
    let path = dir.join("animated.gltf");
    std::fs::write(&path, json).unwrap();
    path
}
#[test]
fn mesh_under_skeleton_node_skins_in_world_space() {
    let dir = temp_dir("ancestor");
    let skeleton = dir.join("skeleton.ozz");
    write_skeleton(&skeleton);
    let gltf_path = write_skinned_gltf(&dir);
    let meshes = load_gltf_meshes_with_root(&gltf_path, &dir).unwrap();
    let skin = meshes[0].skin.as_ref().unwrap();

    let mut world = SceneWorld::new();
    let skeleton_node = world.spawn_node("Rig", None);
    world.nodes[skeleton_node].transform.translation = Vec3::new(1.0, 0.0, -2.0);
    world.nodes[skeleton_node].skeleton = Some(SkeletonComponent {
        skeleton_path: skeleton.to_string_lossy().to_string(),
        ..Default::default()
    });
    let mesh_node = world.spawn_node("Body", Some(skeleton_node));
    world.nodes[mesh_node].transform.translation = Vec3::new(3.0, 2.0, 0.5);
    world.nodes[mesh_node].transform.rotation = fengine_math::Quat::from_rotation_y(0.7);
    world.load_skeletons();

    assert_eq!(world.find_skeleton_ancestor(mesh_node), Some(skeleton_node));
    assert_eq!(
        world.find_skeleton_ancestor(skeleton_node),
        Some(skeleton_node)
    );

    let mesh_palette = world
        .skin_palette(mesh_node, skin)
        .expect("child mesh palette was not built");
    let skeleton_palette = world
        .skin_palette(skeleton_node, skin)
        .expect("skeleton palette was not built");
    let mesh_world = world.world_matrix(mesh_node);
    let skeleton_world = world.world_matrix(skeleton_node);
    for i in 0..skin.joint_names.len() {
        for point in [
            Vec3::ZERO,
            Vec3::new(0.3, 0.7, -0.2),
            Vec3::new(-1.0, 2.0, 0.5),
        ] {
            let via_mesh = mesh_world.transform_point3(mesh_palette[i].transform_point3(point));
            let via_skeleton =
                skeleton_world.transform_point3(skeleton_palette[i].transform_point3(point));
            assert_vec3(via_mesh, via_skeleton);
        }
    }

    std::fs::remove_dir_all(dir).ok();
}

#[test]
fn import_gltf_hierarchy_preserves_links_and_morph_weights() {
    let dir = temp_dir("import");
    let gltf_path = write_skinned_gltf(&dir);
    let mut world = SceneWorld::new();
    let spawned = world.import_gltf_hierarchy(&gltf_path).unwrap();
    assert_eq!(spawned.len(), 3);
    let root_id = world.find_node_by_name("root").unwrap();
    let child_id = world.find_node_by_name("child").unwrap();
    let mesh_id = world.find_node_by_name("MeshNode").unwrap();
    assert_eq!(world.nodes[child_id].parent, Some(root_id));
    assert_eq!(world.nodes[root_id].parent, Some(world.root));
    assert_eq!(world.nodes[mesh_id].parent, Some(world.root));
    let mesh_renderer = world.nodes[mesh_id].mesh_renderer.as_ref().unwrap();
    assert_eq!(mesh_renderer.morph_weights, vec![0.5]);
    std::fs::remove_dir_all(dir).ok();
}

#[test]
fn bake_gltf_to_ozz_produces_sampled_animation_and_morph_weights() {
    let dir = temp_dir("bake");
    let gltf_path = write_animated_gltf(&dir);
    let out_dir = dir.join("ozz");
    let baked = fengine_scene::ozz_bake::bake_gltf_to_ozz(&gltf_path, &out_dir).unwrap();
    assert!(baked.skeleton_path.is_file());
    assert_eq!(baked.animation_paths.len(), 1);
    assert!(baked.animation_paths[0].is_file());
    assert_eq!(baked.morph_paths.len(), 1);
    let morph_path = baked.morph_paths[0]
        .as_ref()
        .expect("morph clip sidecar was not written");
    assert!(morph_path.is_file());

    let mut world = SceneWorld::new();
    let id = world.spawn_node("Character", None);
    world.nodes[id].skeleton = Some(SkeletonComponent {
        skeleton_path: baked.skeleton_path.to_string_lossy().to_string(),
        animation_path: Some(baked.animation_paths[0].to_string_lossy().to_string()),
        morph_animation_path: Some(morph_path.to_string_lossy().to_string()),
        looping: false,
        ..Default::default()
    });
    let mesh_node = world.spawn_node("MeshNode", Some(id));
    world.nodes[mesh_node].mesh_renderer = Some(fengine_scene::MeshRendererComponent {
        mesh: fengine_scene::MeshKind::Cube,
        material: fengine_scene::MaterialData::default(),
        morph_weights: vec![0.0],
    });
    world.load_skeletons();

    let player = world
        .animation_runtimes
        .get(&id)
        .expect("baked skeleton failed to load");
    let names: Vec<&str> = player.joints().iter().map(|j| j.name.as_str()).collect();
    assert_eq!(names, vec!["root", "child", "Prop"]);

    // Rest pose from the node transforms: child one unit above root.
    let pose = world.skeleton_pose(id).unwrap();
    assert_vec3(
        pose[0].transform_point3(Vec3::ZERO),
        Vec3::new(0.0, 0.0, 0.0),
    );
    assert_vec3(
        pose[1].transform_point3(Vec3::ZERO),
        Vec3::new(0.0, 1.0, 0.0),
    );

    // Linear root translation at t=0.25 -> x=1; non-joint Prop moves to z=1;
    // morph weights interpolate from 0 to 1.
    world.update_animations(0.25);
    let pose = world.skeleton_pose(id).unwrap();
    assert_vec3(
        pose[0].transform_point3(Vec3::ZERO),
        Vec3::new(1.0, 0.0, 0.0),
    );
    assert_vec3(
        pose[1].transform_point3(Vec3::ZERO),
        Vec3::new(1.0, 1.0, 0.0),
    );
    assert_vec3(
        pose[2].transform_point3(Vec3::ZERO),
        Vec3::new(1.0, 0.0, 1.0),
    );
    let weights = &world.nodes[mesh_node]
        .mesh_renderer
        .as_ref()
        .unwrap()
        .morph_weights;
    assert_eq!(weights.len(), 1);
    assert!((weights[0] - 0.25).abs() < 1e-4, "weights={weights:?}");

    // At t=1.0 the root is back at the origin, the child rotated 90 deg around
    // Z, Prop reached z=4 and the morph weight is 1.
    world.update_animations(0.75);
    let pose = world.skeleton_pose(id).unwrap();
    assert_vec3(
        pose[0].transform_point3(Vec3::ZERO),
        Vec3::new(0.0, 0.0, 0.0),
    );
    let rotated_x = pose[1].transform_vector3(Vec3::X);
    assert_vec3(rotated_x, Vec3::new(0.0, 1.0, 0.0));
    assert_vec3(
        pose[2].transform_point3(Vec3::ZERO),
        Vec3::new(0.0, 0.0, 4.0),
    );
    let weights = &world.nodes[mesh_node]
        .mesh_renderer
        .as_ref()
        .unwrap()
        .morph_weights;
    assert!((weights[0] - 1.0).abs() < 1e-4, "weights={weights:?}");

    std::fs::remove_dir_all(dir).ok();
}

fn write_multi_morph_gltf(dir: &Path) -> PathBuf {
    let mut bin = Vec::with_capacity(216);
    push_f32_bytes(&mut bin, &[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0]);
    for target in 1..=5 {
        push_f32_bytes(
            &mut bin,
            &[target as f32, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        );
    }
    assert_eq!(bin.len(), 216);
    std::fs::write(dir.join("morph.bin"), &bin).unwrap();
    let json = r#"{
  "asset": { "version": "2.0" },
  "buffers": [{ "uri": "morph.bin", "byteLength": 216 }],
  "bufferViews": [
    { "buffer": 0, "byteOffset": 0, "byteLength": 36, "target": 34962 },
    { "buffer": 0, "byteOffset": 36, "byteLength": 36, "target": 34962 },
    { "buffer": 0, "byteOffset": 72, "byteLength": 36, "target": 34962 },
    { "buffer": 0, "byteOffset": 108, "byteLength": 36, "target": 34962 },
    { "buffer": 0, "byteOffset": 144, "byteLength": 36, "target": 34962 },
    { "buffer": 0, "byteOffset": 180, "byteLength": 36, "target": 34962 }
  ],
  "accessors": [
    { "bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3", "min": [0.0, 0.0, 0.0], "max": [1.0, 1.0, 0.0] },
    { "bufferView": 1, "componentType": 5126, "count": 3, "type": "VEC3" },
    { "bufferView": 2, "componentType": 5126, "count": 3, "type": "VEC3" },
    { "bufferView": 3, "componentType": 5126, "count": 3, "type": "VEC3" },
    { "bufferView": 4, "componentType": 5126, "count": 3, "type": "VEC3" },
    { "bufferView": 5, "componentType": 5126, "count": 3, "type": "VEC3" }
  ],
  "meshes": [{
    "weights": [0.1, 0.2, 0.3, 0.4, 0.5],
    "primitives": [{
      "attributes": { "POSITION": 0 },
      "targets": [
        { "POSITION": 1 },
        { "POSITION": 2 },
        { "POSITION": 3 },
        { "POSITION": 4 },
        { "POSITION": 5 }
      ]
    }]
  }],
  "nodes": [{ "name": "MorphMesh", "mesh": 0 }],
  "scenes": [{ "nodes": [0] }],
  "scene": 0
}"#;
    let path = dir.join("morph.gltf");
    std::fs::write(&path, json).unwrap();
    path
}

#[test]
fn gltf_loads_more_than_four_morph_targets() {
    let dir = temp_dir("multi_morph");
    let gltf_path = write_multi_morph_gltf(&dir);
    let meshes = load_gltf_meshes_with_root(&gltf_path, &dir).unwrap();
    assert_eq!(meshes.len(), 1);
    let mesh = &meshes[0];
    assert_eq!(mesh.morph_target_count, 5);
    assert_eq!(mesh.default_morph_weights, vec![0.1, 0.2, 0.3, 0.4, 0.5]);
    assert_eq!(mesh.morph_deltas.len(), 3 * 5);
    assert_eq!(mesh.morph_deltas[0].position, [1.0, 0.0, 0.0]);
    assert_eq!(mesh.morph_deltas[4].position, [5.0, 0.0, 0.0]);
    let (position, normal) = morph_vertex(
        Vec3::ZERO,
        Vec3::Y,
        &mesh.morph_deltas,
        mesh.morph_target_count,
        0,
        &mesh.default_morph_weights,
    );
    assert_vec3(position, Vec3::new(5.5, 0.0, 0.0));
    assert_vec3(normal, Vec3::Y);
    std::fs::remove_dir_all(dir).ok();
}

fn write_cubic_gltf(dir: &Path) -> PathBuf {
    let mut bin = Vec::with_capacity(328);
    push_f32_bytes(&mut bin, &[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0]);
    push_u16_bytes(&mut bin, &[0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0]);
    push_f32_bytes(
        &mut bin,
        &[1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.5, 0.5, 0.0, 0.0],
    );
    push_u32_bytes(&mut bin, &[0, 1, 2]);
    push_f32_bytes(
        &mut bin,
        &[
            1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
        ],
    );
    push_f32_bytes(
        &mut bin,
        &[
            1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, -1.0, 0.0, 1.0,
        ],
    );
    // Cubic spline times [0, 1].
    push_f32_bytes(&mut bin, &[0.0, 1.0]);
    // Key 0: in-tangent (0,0,0), value (0,0,0), out-tangent (4,0,0).
    push_f32_bytes(&mut bin, &[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 4.0, 0.0, 0.0]);
    // Key 1: in-tangent (0,0,0), value (0,0,0), out-tangent (0,0,0).
    push_f32_bytes(&mut bin, &[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]);
    assert_eq!(bin.len(), 328);
    std::fs::write(dir.join("cubic.bin"), &bin).unwrap();
    let json = r#"{
  "asset": { "version": "2.0" },
  "buffers": [{ "uri": "cubic.bin", "byteLength": 328 }],
  "bufferViews": [
    { "buffer": 0, "byteOffset": 0, "byteLength": 36, "target": 34962 },
    { "buffer": 0, "byteOffset": 36, "byteLength": 24, "target": 34962 },
    { "buffer": 0, "byteOffset": 60, "byteLength": 48, "target": 34962 },
    { "buffer": 0, "byteOffset": 108, "byteLength": 12, "target": 34963 },
    { "buffer": 0, "byteOffset": 120, "byteLength": 128 },
    { "buffer": 0, "byteOffset": 248, "byteLength": 8 },
    { "buffer": 0, "byteOffset": 256, "byteLength": 72 }
  ],
  "accessors": [
    { "bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3", "min": [0.0, 0.0, 0.0], "max": [1.0, 1.0, 0.0] },
    { "bufferView": 1, "componentType": 5123, "count": 3, "type": "VEC4" },
    { "bufferView": 2, "componentType": 5126, "count": 3, "type": "VEC4" },
    { "bufferView": 3, "componentType": 5125, "count": 3, "type": "SCALAR" },
    { "bufferView": 4, "componentType": 5126, "count": 2, "type": "MAT4" },
    { "bufferView": 5, "componentType": 5126, "count": 2, "type": "SCALAR" },
    { "bufferView": 6, "componentType": 5126, "count": 6, "type": "VEC3" }
  ],
  "meshes": [{
    "primitives": [{
      "attributes": { "POSITION": 0, "JOINTS_0": 1, "WEIGHTS_0": 2 },
      "indices": 3
    }]
  }],
  "nodes": [
    { "name": "root", "children": [1] },
    { "name": "child", "translation": [0.0, 1.0, 0.0] },
    { "name": "MeshNode", "mesh": 0, "skin": 0 }
  ],
  "skins": [{ "joints": [0, 1], "inverseBindMatrices": 4 }],
  "animations": [{
    "name": "cubic",
    "samplers": [
      { "input": 5, "output": 6, "interpolation": "CUBICSPLINE" }
    ],
    "channels": [
      { "sampler": 0, "target": { "node": 0, "path": "translation" } }
    ]
  }],
  "scenes": [{ "nodes": [0, 2] }],
  "scene": 0
}"#;
    let path = dir.join("cubic.gltf");
    std::fs::write(&path, json).unwrap();
    path
}

#[test]
fn bake_cubic_spline_is_sampled_accurately() {
    let dir = temp_dir("bake_cubic");
    let gltf_path = write_cubic_gltf(&dir);
    let out_dir = dir.join("ozz");
    let baked = fengine_scene::ozz_bake::bake_gltf_to_ozz(&gltf_path, &out_dir).unwrap();
    assert_eq!(baked.animation_paths.len(), 1);

    let mut world = SceneWorld::new();
    let id = world.spawn_node("Character", None);
    world.nodes[id].skeleton = Some(SkeletonComponent {
        skeleton_path: baked.skeleton_path.to_string_lossy().to_string(),
        animation_path: Some(baked.animation_paths[0].to_string_lossy().to_string()),
        looping: false,
        ..Default::default()
    });
    world.load_skeletons();
    world.update_animations(0.5);
    let pose = world.skeleton_pose(id).unwrap();
    let x = pose[0].transform_point3(Vec3::ZERO).x;
    // Hermite expectation at t=0.5: h10(0.5) * 4 = 0.5.
    assert!((x - 0.5).abs() < 0.02, "expected cubic x=0.5, got {x}");

    std::fs::remove_dir_all(dir).ok();
}
