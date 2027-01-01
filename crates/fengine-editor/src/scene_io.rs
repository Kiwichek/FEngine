use std::collections::HashSet;
use std::io::{Read, Write};
use std::path::Path;

use fengine_scene::skeleton::SkeletonComponent;
use fengine_scene::{LightKind, MeshKind};
use fengine_scene::{SceneSnapshot, SceneWorld};

const MAX_SCENE_FILE_BYTES: u64 = 64 * 1024 * 1024;
const MAX_SCENE_NODES: usize = 100_000;

pub fn parse_scene_json(json: &str) -> Result<SceneSnapshot, String> {
    let snapshot: SceneSnapshot = serde_json::from_str(json).map_err(|error| error.to_string())?;
    validate_snapshot(&snapshot)?;
    Ok(snapshot)
}

pub fn load_scene(path: &Path) -> Result<SceneSnapshot, String> {
    let metadata = std::fs::symlink_metadata(path)
        .map_err(|error| format!("inspect {}: {error}", path.display()))?;
    if !metadata.is_file() || metadata.file_type().is_symlink() {
        return Err(format!("{} is not a regular scene file", path.display()));
    }
    if metadata.len() > MAX_SCENE_FILE_BYTES {
        return Err(format!(
            "scene {} exceeds the {} MiB size limit",
            path.display(),
            MAX_SCENE_FILE_BYTES / (1024 * 1024)
        ));
    }
    let mut options = std::fs::OpenOptions::new();
    options.read(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.custom_flags(libc::O_NOFOLLOW);
    }
    #[cfg(windows)]
    {
        use std::os::windows::fs::OpenOptionsExt;
        const FILE_FLAG_OPEN_REPARSE_POINT: u32 = 0x0020_0000;
        options.custom_flags(FILE_FLAG_OPEN_REPARSE_POINT);
    }
    let mut file = options
        .open(path)
        .map_err(|error| format!("read {}: {error}", path.display()))?;
    let opened_metadata = file
        .metadata()
        .map_err(|error| format!("inspect {}: {error}", path.display()))?;
    if !opened_metadata.is_file() || opened_metadata.file_type().is_symlink() {
        return Err(format!(
            "{} was replaced with a symlink or non-regular file",
            path.display()
        ));
    }
    if opened_metadata.len() > MAX_SCENE_FILE_BYTES {
        return Err(format!(
            "scene {} exceeds the {} MiB size limit",
            path.display(),
            MAX_SCENE_FILE_BYTES / (1024 * 1024)
        ));
    }
    let mut json = String::with_capacity(opened_metadata.len() as usize);
    file.take(MAX_SCENE_FILE_BYTES + 1)
        .read_to_string(&mut json)
        .map_err(|error| format!("read {}: {error}", path.display()))?;
    if json.len() as u64 > MAX_SCENE_FILE_BYTES {
        return Err(format!(
            "scene {} exceeds the {} MiB size limit",
            path.display(),
            MAX_SCENE_FILE_BYTES / (1024 * 1024)
        ));
    }
    parse_scene_json(&json).map_err(|error| format!("parse {}: {error}", path.display()))
}

pub fn save_scene(world: &SceneWorld, path: &Path) -> Result<(), String> {
    let json = serialize_scene(world)?;
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)
            .map_err(|error| format!("create {}: {error}", parent.display()))?;
    }
    let mut options = std::fs::OpenOptions::new();
    options.write(true).create(true).truncate(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.custom_flags(libc::O_NOFOLLOW);
    }
    #[cfg(windows)]
    {
        use std::os::windows::fs::OpenOptionsExt;
        const FILE_FLAG_OPEN_REPARSE_POINT: u32 = 0x0020_0000;
        options.custom_flags(FILE_FLAG_OPEN_REPARSE_POINT);
    }
    let mut file = options
        .open(path)
        .map_err(|error| format!("write {}: {error}", path.display()))?;
    let metadata = file
        .metadata()
        .map_err(|error| format!("inspect {}: {error}", path.display()))?;
    if !metadata.is_file() || metadata.file_type().is_symlink() {
        return Err(format!(
            "{} is not a regular, non-symlink scene file",
            path.display()
        ));
    }
    file.write_all(json.as_bytes())
        .map_err(|error| format!("write {}: {error}", path.display()))
}

pub fn serialize_scene(world: &SceneWorld) -> Result<String, String> {
    let snapshot = world.snapshot();
    validate_snapshot(&snapshot)?;
    serde_json::to_string_pretty(&snapshot).map_err(|error| error.to_string())
}

fn validate_snapshot(snapshot: &SceneSnapshot) -> Result<(), String> {
    if snapshot.nodes.len() > MAX_SCENE_NODES {
        return Err(format!("scene exceeds the {MAX_SCENE_NODES}-node limit"));
    }
    let Some(root) = snapshot.nodes.get(snapshot.root) else {
        return Err("scene root does not reference an existing node".to_string());
    };
    if root.parent.is_some() {
        return Err("scene root must not have a parent".to_string());
    }

    let expected_edges = snapshot.nodes.len().saturating_sub(1);
    let mut edge_count = 0usize;
    let mut listed_edges = HashSet::with_capacity(expected_edges);
    for (parent_id, node) in snapshot.nodes.iter() {
        for child_id in &node.children {
            edge_count = edge_count.saturating_add(1);
            if !listed_edges.insert((parent_id, *child_id)) {
                return Err(format!(
                    "node {:?} contains duplicate child references",
                    parent_id
                ));
            }
        }
    }
    for (id, node) in snapshot.nodes.iter() {
        if let Some(parent_id) = node.parent {
            if !snapshot.nodes.contains_key(parent_id) {
                return Err(format!(
                    "node {:?} references missing parent {:?}",
                    id, parent_id
                ));
            }
        }
        for child_id in &node.children {
            if !snapshot.nodes.contains_key(*child_id) {
                return Err(format!(
                    "node {:?} references missing child {:?}",
                    id, child_id
                ));
            }
        }
    }
    if edge_count > expected_edges {
        return Err("scene hierarchy has too many child references".to_string());
    }
    if edge_count != expected_edges {
        return Err("scene hierarchy has missing child references".to_string());
    }

    for (id, node) in snapshot.nodes.iter() {
        if !node.transform.translation.is_finite()
            || node.transform.translation.abs().max_element() > 1.0e6
            || !normalize_rotation(node.transform.rotation)
            || !node.transform.scale.is_finite()
            || node.transform.scale.abs().max_element() > 1.0e6
        {
            return Err(format!("node {:?} has a non-finite transform", id));
        }
        if let Some(mesh) = &node.mesh_renderer {
            if mesh
                .material
                .base_color
                .iter()
                .any(|v| !v.is_finite() || v.abs() > 1.0e6)
                || !mesh.material.metallic.is_finite()
                || !mesh.material.roughness.is_finite()
                || mesh.morph_weights.iter().any(|v| !v.is_finite())
                || matches!(&mesh.mesh, MeshKind::Gltf { path, .. } if path.contains('\0'))
            {
                return Err(format!("node {:?} has invalid mesh or material data", id));
            }
        }
        if let Some(light) = &node.light {
            let invalid_range = matches!(light.kind, LightKind::Point { range } if !range.is_finite() || range.abs() > 1.0e6);
            if light
                .color
                .iter()
                .any(|v| !v.is_finite() || v.abs() > 1.0e6)
                || !light.intensity.is_finite()
                || light.intensity.abs() > 1.0e6
                || invalid_range
            {
                return Err(format!("node {:?} has invalid light data", id));
            }
        }
        if let Some(physics) = &node.physics {
            if !physics.half_extents.is_finite()
                || physics.half_extents.abs().max_element() > 1.0e6
                || !physics.initial_velocity.is_finite()
                || physics.initial_velocity.abs().max_element() > 1.0e6
                || !physics.restitution.is_finite()
                || !physics.friction.is_finite()
            {
                return Err(format!("node {:?} has invalid physics data", id));
            }
        }
        if let Some(sensor) = &node.raycast_sensor {
            fengine_scene::validate_raycast_sensor(sensor)
                .map_err(|error| format!("node {:?} has invalid raycast sensor: {error}", id))?;
        }
        if let Some(skeleton) = &node.skeleton {
            validate_skeleton_component(skeleton)?;
        }
        for child_id in &node.children {
            let Some(child) = snapshot.nodes.get(*child_id) else {
                return Err(format!(
                    "node {:?} references missing child {:?}",
                    id, child_id
                ));
            };
            if child.parent != Some(id) {
                return Err(format!("child {:?} has inconsistent parent link", child_id));
            }
        }
        if let Some(parent_id) = node.parent {
            let Some(parent) = snapshot.nodes.get(parent_id) else {
                return Err(format!(
                    "node {:?} references missing parent {:?}",
                    id, parent_id
                ));
            };
            if !listed_edges.contains(&(parent_id, id)) {
                return Err(format!(
                    "node {:?} is absent from its parent's children",
                    id
                ));
            }
        } else if id != snapshot.root {
            return Err(format!("non-root node {:?} has no parent", id));
        }
    }

    let mut visited = HashSet::new();
    let mut stack = vec![snapshot.root];
    while let Some(id) = stack.pop() {
        if !visited.insert(id) {
            return Err(format!("scene hierarchy contains a cycle at node {:?}", id));
        }
        let node = snapshot.nodes.get(id).expect("references checked above");
        stack.extend(node.children.iter().copied());
    }
    if visited.len() != snapshot.nodes.len() {
        return Err("scene contains nodes disconnected from the root".to_string());
    }
    Ok(())
}

fn validate_skeleton_component(component: &SkeletonComponent) -> Result<(), String> {
    if component.skeleton_path.trim().is_empty() || component.skeleton_path.contains('\0') {
        return Err(format!("skeleton component has an invalid skeleton path"));
    }
    if component
        .animation_path
        .as_deref()
        .is_some_and(|path| path.contains('\0'))
        || component
            .morph_animation_path
            .as_deref()
            .is_some_and(|path| path.contains('\0'))
    {
        return Err("skeleton component has an invalid animation path".to_string());
    }
    if !component.playback_speed.is_finite() || !component.start_time.is_finite() {
        return Err("skeleton component has non-finite playback values".to_string());
    }
    Ok(())
}

fn normalize_rotation(rotation: fengine_math::Quat) -> bool {
    if !rotation.is_finite() {
        return false;
    }
    let scale = rotation
        .x
        .abs()
        .max(rotation.y.abs())
        .max(rotation.z.abs())
        .max(rotation.w.abs());
    scale.is_finite() && scale > 0.0 && scale <= 1.0e6
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn accepts_valid_scene_snapshots() {
        let mut world = SceneWorld::new();
        world.spawn_node("child", None);
        let json = serialize_scene(&world).unwrap();
        let parsed = parse_scene_json(&json).unwrap();
        assert_eq!(parsed.nodes.len(), 2);
    }

    #[test]
    fn load_scene_rejects_oversized_files_before_deserializing() {
        let path = std::env::temp_dir().join(format!(
            "fengine-scene-oversized-{}.json",
            std::process::id()
        ));
        std::fs::File::create(&path)
            .unwrap()
            .set_len(MAX_SCENE_FILE_BYTES + 1)
            .unwrap();
        let error = load_scene(&path).unwrap_err();
        assert!(error.contains("size limit"));
        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn rejects_broken_hierarchy_before_restore() {
        let mut world = SceneWorld::new();
        let child = world.spawn_node("child", None);
        let mut snapshot = world.snapshot();
        snapshot.nodes[child].parent = Some(child);
        let json = serde_json::to_string(&snapshot).unwrap();
        let error = parse_scene_json(&json).unwrap_err();
        assert!(error.contains("inconsistent parent") || error.contains("cycle"));
    }

    #[test]
    fn rejects_disconnected_and_non_finite_nodes() {
        let mut world = SceneWorld::new();
        let child = world.spawn_node("child", None);
        let other = world.spawn_node("other", None);
        let mut disconnected = world.snapshot();
        disconnected.nodes[disconnected.root].children.clear();
        disconnected.nodes[child].parent = Some(other);
        disconnected.nodes[child].children = vec![other];
        disconnected.nodes[other].parent = Some(child);
        disconnected.nodes[other].children = vec![child];
        assert!(validate_snapshot(&disconnected)
            .unwrap_err()
            .contains("disconnected"));

        let mut non_finite = world.snapshot();
        non_finite.nodes[child].transform.translation.x = f32::NAN;
        assert!(validate_snapshot(&non_finite)
            .unwrap_err()
            .contains("non-finite"));
    }

    #[test]
    fn rejects_duplicate_children_and_missing_references() {
        let mut world = SceneWorld::new();
        let child = world.spawn_node("child", None);
        let mut duplicate = world.snapshot();
        duplicate.nodes[duplicate.root].children.push(child);
        let json = serde_json::to_string(&duplicate).unwrap();
        assert!(parse_scene_json(&json)
            .unwrap_err()
            .contains("duplicate child"));

        let mut missing_parent = world.snapshot();
        let missing_parent_id = missing_parent
            .nodes
            .insert(fengine_scene::Node::empty("missing", None));
        missing_parent.nodes.remove(missing_parent_id);
        missing_parent.nodes[child].parent = Some(missing_parent_id);
        let json = serde_json::to_string(&missing_parent).unwrap();
        assert!(parse_scene_json(&json)
            .unwrap_err()
            .contains("missing parent"));
    }
}
