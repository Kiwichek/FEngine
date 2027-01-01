//! Minimal URDF robot importer (links, box/sphere/cylinder collisions, basic joints).

use std::collections::{HashMap, HashSet, VecDeque};

use fengine_math::{EulerRot, Quat, Vec3};

use crate::{
    JointComponent, JointKind, MaterialData, MeshKind, MeshRendererComponent, NodeId,
    PhysicsBodyType, PhysicsComponent, SceneError, SceneWorld,
};

struct XmlNode {
    name: String,
    attrs: HashMap<String, String>,
    children: Vec<XmlNode>,
}

impl XmlNode {
    fn attr(&self, name: &str) -> Option<&str> {
        self.attrs.get(name).map(String::as_str)
    }
}

fn parse_attrs(input: &str) -> Result<HashMap<String, String>, String> {
    let mut attrs = HashMap::new();
    let mut rest = input.trim();
    while !rest.is_empty() {
        let name_end = rest
            .find(|c: char| c.is_whitespace() || c == '=')
            .ok_or_else(|| "malformed XML attribute".to_string())?;
        let name = &rest[..name_end];
        rest = rest[name_end..].trim_start();
        if !rest.starts_with('=') {
            return Err(format!("malformed XML attribute '{name}'"));
        }
        rest = rest[1..].trim_start();
        let quote = rest
            .chars()
            .next()
            .ok_or_else(|| "missing XML attribute value".to_string())?;
        if quote != '"' && quote != '\'' {
            return Err("XML attribute values must be quoted".into());
        }
        rest = &rest[quote.len_utf8()..];
        let end = rest
            .find(quote)
            .ok_or_else(|| "unterminated XML attribute value".to_string())?;
        attrs.insert(name.to_string(), rest[..end].to_string());
        rest = rest[end + quote.len_utf8()..].trim_start();
    }
    Ok(attrs)
}

fn find_tag_end(s: &str) -> Result<usize, String> {
    let bytes = s.as_bytes();
    let mut quote: Option<u8> = None;
    let mut i = 1;
    while i < bytes.len() {
        let b = bytes[i];
        match quote {
            Some(q) if b == q => quote = None,
            Some(_) => {}
            None if b == b'"' || b == b'\'' => quote = Some(b),
            None if b == b'>' => return Ok(i),
            None => {}
        }
        i += 1;
    }
    Err("unterminated XML tag".into())
}

fn parse_xml(xml: &str) -> Result<Vec<XmlNode>, String> {
    let mut stack = vec![XmlNode {
        name: "__document".into(),
        attrs: HashMap::new(),
        children: Vec::new(),
    }];
    let mut rest = xml;
    loop {
        rest = rest.trim_start();
        if rest.is_empty() {
            break;
        }
        if let Some(after) = rest.strip_prefix("<?") {
            let end = after
                .find("?>")
                .ok_or_else(|| "unterminated XML declaration".to_string())?;
            rest = &after[end + 2..];
        } else if let Some(after) = rest.strip_prefix("<!--") {
            let end = after
                .find("-->")
                .ok_or_else(|| "unterminated XML comment".to_string())?;
            rest = &after[end + 3..];
        } else if let Some(after) = rest.strip_prefix("<!") {
            let end = after
                .find('>')
                .ok_or_else(|| "unterminated XML declaration".to_string())?;
            rest = &after[end + 1..];
        } else if let Some(after) = rest.strip_prefix("</") {
            let end = after
                .find('>')
                .ok_or_else(|| "unterminated XML closing tag".to_string())?;
            let name = after[..end].trim();
            let node = stack.pop();
            match node {
                Some(node) if node.name == name && stack.len() >= 1 => {
                    stack
                        .last_mut()
                        .expect("root kept on stack")
                        .children
                        .push(node);
                }
                Some(node) if node.name == "__document" => {
                    return Err("mismatched XML closing tag".into());
                }
                _ => return Err(format!("mismatched XML closing tag </{name}>")),
            }
            rest = &after[end + 1..];
        } else if rest.starts_with('<') {
            let end = find_tag_end(rest)?;
            let inner = rest[1..end].trim_end();
            let self_closing = inner.ends_with('/');
            let inner = inner.trim_end_matches('/').trim_end();
            let name_end = inner
                .find(|c: char| c.is_whitespace())
                .unwrap_or(inner.len());
            let name = inner[..name_end].to_string();
            if name.is_empty() {
                return Err("empty XML tag name".into());
            }
            let attrs = parse_attrs(&inner[name_end..])?;
            rest = &rest[end + 1..];
            let node = XmlNode {
                name,
                attrs,
                children: Vec::new(),
            };
            if self_closing {
                stack.last_mut().expect("root kept on stack").children.push(node);
            } else {
                stack.push(node);
            }
        } else {
            let next = rest.find('<').unwrap_or(rest.len());
            rest = &rest[next..];
        }
    }
    if stack.len() != 1 {
        return Err("unclosed XML element".into());
    }
    Ok(stack.pop().expect("root kept on stack").children)
}

fn parse_floats(value: &str, expected: usize, what: &str) -> Result<Vec<f32>, SceneError> {
    let mut out = Vec::with_capacity(expected);
    for token in value.split_whitespace() {
        let parsed: f32 = token
            .parse()
            .map_err(|_| SceneError::Urdf(format!("invalid {what} value '{token}'")))?;
        if !parsed.is_finite() {
            return Err(SceneError::Urdf(format!("non-finite {what} value")));
        }
        out.push(parsed);
    }
    if out.len() != expected {
        return Err(SceneError::Urdf(format!(
            "expected {expected} {what} values, got {}",
            out.len()
        )));
    }
    Ok(out)
}

fn parse_vec3(value: &str, what: &str) -> Result<Vec3, SceneError> {
    let v = parse_floats(value, 3, what)?;
    Ok(Vec3::new(v[0], v[1], v[2]))
}

fn parse_f32(value: &str, what: &str) -> Result<f32, SceneError> {
    let parsed: f32 = value
        .trim()
        .parse()
        .map_err(|_| SceneError::Urdf(format!("invalid {what} value '{value}'")))?;
    if !parsed.is_finite() {
        return Err(SceneError::Urdf(format!("non-finite {what} value")));
    }
    Ok(parsed)
}

fn link_collision_half_extents(link: &XmlNode) -> Result<Option<Vec3>, SceneError> {
    for collision in link.children.iter().filter(|e| e.name == "collision") {
        let Some(geometry) = collision.children.iter().find(|e| e.name == "geometry") else {
            continue;
        };
        for shape in &geometry.children {
            match shape.name.as_str() {
                "box" => {
                    let Some(size) = shape.attr("size") else {
                        return Err(SceneError::Urdf("box collision is missing 'size'".into()));
                    };
                    return Ok(Some(parse_vec3(size, "box size")? * 0.5));
                }
                "sphere" => {
                    let Some(radius) = shape.attr("radius") else {
                        return Err(SceneError::Urdf("sphere collision is missing 'radius'".into()));
                    };
                    return Ok(Some(Vec3::splat(parse_f32(radius, "sphere radius")?)));
                }
                "cylinder" => {
                    let radius = shape
                        .attr("radius")
                        .ok_or_else(|| SceneError::Urdf("cylinder is missing 'radius'".into()))?;
                    let length = shape
                        .attr("length")
                        .ok_or_else(|| SceneError::Urdf("cylinder is missing 'length'".into()))?;
                    let radius = parse_f32(radius, "cylinder radius")?;
                    let length = parse_f32(length, "cylinder length")?;
                    return Ok(Some(Vec3::new(radius, length * 0.5, radius)));
                }
                _ => continue,
            }
        }
    }
    Ok(None)
}

struct UrdfJoint {
    parent: String,
    child: String,
    kind: JointKind,
    origin_xyz: Vec3,
    origin_rpy: Vec3,
    limits: Option<[f32; 2]>,
}

/// Parses a minimal URDF document into a `SceneWorld` ready for physics.
pub fn load_urdf_str(xml: &str) -> Result<SceneWorld, SceneError> {
    let document = parse_xml(xml).map_err(SceneError::Urdf)?;
    let robot = document
        .into_iter()
        .find(|element| element.name == "robot")
        .ok_or_else(|| SceneError::Urdf("missing <robot> element".into()))?;

    let mut world = SceneWorld::new();
    let mut links: HashMap<String, NodeId> = HashMap::new();

    for link in robot.children.iter().filter(|e| e.name == "link") {
        let name = link
            .attr("name")
            .ok_or_else(|| SceneError::Urdf("<link> is missing a name".into()))?;
        if links.contains_key(name) {
            return Err(SceneError::Urdf(format!("duplicate link '{name}'")));
        }
        let id = world.spawn_node(name, None);
        links.insert(name.to_string(), id);
    }
    if links.is_empty() {
        return Err(SceneError::Urdf("URDF has no links".into()));
    }

    let mut joints = Vec::new();
    for joint in robot.children.iter().filter(|e| e.name == "joint") {
        let name = joint.attr("name").unwrap_or("joint");
        let joint_type = joint
            .attr("type")
            .ok_or_else(|| SceneError::Urdf(format!("joint '{name}' is missing a type")))?;
        let parent = joint
            .children
            .iter()
            .find(|e| e.name == "parent")
            .and_then(|e| e.attr("link"))
            .ok_or_else(|| SceneError::Urdf(format!("joint '{name}' is missing a parent")))?;
        let child = joint
            .children
            .iter()
            .find(|e| e.name == "child")
            .and_then(|e| e.attr("link"))
            .ok_or_else(|| SceneError::Urdf(format!("joint '{name}' is missing a child")))?;
        if !links.contains_key(parent) || !links.contains_key(child) {
            return Err(SceneError::Urdf(format!(
                "joint '{name}' references an unknown link"
            )));
        }
        if parent == child {
            return Err(SceneError::Urdf(format!(
                "joint '{name}' connects a link to itself"
            )));
        }
        let origin = joint.children.iter().find(|e| e.name == "origin");
        let origin_xyz = match origin.and_then(|e| e.attr("xyz")) {
            Some(value) => parse_vec3(value, "joint origin xyz")?,
            None => Vec3::ZERO,
        };
        let origin_rpy = match origin.and_then(|e| e.attr("rpy")) {
            Some(value) => parse_vec3(value, "joint origin rpy")?,
            None => Vec3::ZERO,
        };
        let axis = match joint
            .children
            .iter()
            .find(|e| e.name == "axis")
            .and_then(|e| e.attr("xyz"))
        {
            Some(value) => parse_vec3(value, "joint axis")?,
            None => Vec3::X,
        };
        let kind = match joint_type {
            "fixed" => JointKind::Fixed,
            "revolute" | "continuous" => {
                if axis.length_squared() < 1e-8 {
                    return Err(SceneError::Urdf(format!("joint '{name}' has a zero axis")));
                }
                JointKind::Revolute { axis }
            }
            "prismatic" => {
                if axis.length_squared() < 1e-8 {
                    return Err(SceneError::Urdf(format!("joint '{name}' has a zero axis")));
                }
                JointKind::Prismatic { axis }
            }
            other => {
                return Err(SceneError::Urdf(format!(
                    "unsupported joint type '{other}'"
                )));
            }
        };
        let limits = if matches!(joint_type, "revolute" | "prismatic") {
            let limit = joint.children.iter().find(|e| e.name == "limit");
            match (
                limit.and_then(|e| e.attr("lower")),
                limit.and_then(|e| e.attr("upper")),
            ) {
                (Some(lower), Some(upper)) => {
                    let lower = parse_f32(lower, "joint limit")?;
                    let upper = parse_f32(upper, "joint limit")?;
                    if lower > upper {
                        return Err(SceneError::Urdf(format!(
                            "joint '{name}' has inverted limits"
                        )));
                    }
                    Some([lower, upper])
                }
                _ => None,
            }
        } else {
            None
        };
        joints.push(UrdfJoint {
            parent: parent.to_string(),
            child: child.to_string(),
            kind,
            origin_xyz,
            origin_rpy,
            limits,
        });
    }

    let child_links: HashSet<&str> = joints.iter().map(|j| j.child.as_str()).collect();
    for (name, id) in &links {
        let half_extents = {
            let link = robot
                .children
                .iter()
                .find(|e| e.name == "link" && e.attr("name") == Some(name.as_str()))
                .expect("link node came from robot children");
            link_collision_half_extents(link)?.unwrap_or(Vec3::splat(0.05))
        };
        let body_type = if child_links.contains(name.as_str()) {
            PhysicsBodyType::Dynamic
        } else {
            PhysicsBodyType::Static
        };
        world.nodes[*id].physics = Some(PhysicsComponent {
            body_type,
            half_extents,
            ..Default::default()
        });
        world.nodes[*id].mesh_renderer = Some(MeshRendererComponent {
            mesh: MeshKind::Cube,
            material: MaterialData::default(),
            morph_weights: Vec::new(),
        });
    }

    // Accumulate link world poses from joint origins along the kinematic tree.
    let mut poses: HashMap<String, (Vec3, Quat)> = HashMap::new();
    let mut queue: VecDeque<String> = links
        .keys()
        .filter(|name| !child_links.contains(name.as_str()))
        .cloned()
        .collect();
    for name in &queue {
        poses.insert(name.clone(), (Vec3::ZERO, Quat::IDENTITY));
    }
    while let Some(parent_name) = queue.pop_front() {
        let Some(&(parent_pos, parent_rot)) = poses.get(&parent_name) else {
            continue;
        };
        for joint in joints.iter().filter(|j| j.parent == parent_name) {
            let origin_rot = Quat::from_euler(
                EulerRot::XYZ,
                joint.origin_rpy.x,
                joint.origin_rpy.y,
                joint.origin_rpy.z,
            );
            let child_pos = parent_pos + parent_rot * joint.origin_xyz;
            let child_rot = parent_rot * origin_rot;
            if poses.insert(joint.child.clone(), (child_pos, child_rot)).is_none() {
                queue.push_back(joint.child.clone());
            }
        }
    }
    if poses.len() != links.len() {
        return Err(SceneError::Urdf(
            "joint graph is disconnected or contains a cycle".into(),
        ));
    }

    for (name, id) in &links {
        if let Some(&(translation, rotation)) = poses.get(name) {
            world.nodes[*id].transform.translation = translation;
            world.nodes[*id].transform.rotation = rotation;
        }
    }
    for joint in &joints {
        let parent_id = links[&joint.parent];
        let child_id = links[&joint.child];
        world.nodes[child_id].joint = Some(JointComponent {
            parent: parent_id,
            kind: joint.kind.clone(),
            local_anchor_parent: joint.origin_xyz,
            local_anchor_child: Vec3::ZERO,
            limits: joint.limits,
            motor: None,
        });
    }

    world.rebuild_physics();
    Ok(world)
}
