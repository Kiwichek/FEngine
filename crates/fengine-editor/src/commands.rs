use fengine_math::Transform;
use fengine_scene::{
    LightComponent, MeshRendererComponent, Node, NodeId, PhysicsComponent, RaycastSensorComponent,
    SceneWorld, ScriptComponent, SkeletonComponent, StateExtractorComponent,
};

/// Reversible editor action stored in the Command Stack.
#[derive(Debug, Clone)]
pub enum EditorCommand {
    SetTransform {
        node: NodeId,
        label: &'static str,
        old: Transform,
        new: Transform,
    },
    RenameNode {
        node: NodeId,
        old: String,
        new: String,
    },
    SetEnabled {
        node: NodeId,
        old: bool,
        new: bool,
    },
    SetMeshRenderer {
        node: NodeId,
        old: Option<MeshRendererComponent>,
        new: Option<MeshRendererComponent>,
    },
    SetLight {
        node: NodeId,
        old: Option<LightComponent>,
        new: Option<LightComponent>,
    },
    SetPhysics {
        node: NodeId,
        old: Option<PhysicsComponent>,
        new: Option<PhysicsComponent>,
    },
    SetScript {
        node: NodeId,
        old: Option<ScriptComponent>,
        new: Option<ScriptComponent>,
    },
    SetRaycastSensor {
        node: NodeId,
        old: Option<RaycastSensorComponent>,
        new: Option<RaycastSensorComponent>,
    },
    SetStateExtractor {
        node: NodeId,
        old: Option<StateExtractorComponent>,
        new: Option<StateExtractorComponent>,
    },
    SetSkeleton {
        node: NodeId,
        old: Option<SkeletonComponent>,
        new: Option<SkeletonComponent>,
    },
    CreateNode {
        created: Option<NodeId>,
        parent: NodeId,
        template: Node,
    },
    DeleteNode {
        target: NodeId,
        backup: Option<Node>,
    },
}

impl EditorCommand {
    pub fn title(&self) -> String {
        match self {
            Self::SetTransform { label, .. } => (*label).to_string(),
            Self::RenameNode { new, .. } => format!("Rename -> {new}"),
            Self::SetEnabled { new, .. } => format!("Set Enabled = {new}"),
            Self::SetMeshRenderer { .. } => "Edit MeshRenderer".to_string(),
            Self::SetLight { .. } => "Edit Light".to_string(),
            Self::SetPhysics { .. } => "Edit Physics".to_string(),
            Self::SetScript { .. } => "Edit Script".to_string(),
            Self::SetRaycastSensor { .. } => "Edit Raycast Sensor".to_string(),
            Self::SetStateExtractor { .. } => "Edit State Extractor".to_string(),
            Self::SetSkeleton { .. } => "Edit Skeleton".to_string(),
            Self::CreateNode { template, .. } => format!("Create '{}'", template.name),
            Self::DeleteNode { backup, .. } => {
                let name = backup.as_ref().map(|n| n.name.as_str()).unwrap_or("Node");
                format!("Delete '{name}'")
            }
        }
    }

    pub fn execute(&mut self, world: &mut SceneWorld, selected: &mut Option<NodeId>) {
        match self {
            Self::SetTransform { node, new, .. } => {
                let mut rebuild = false;
                if let Some(n) = world.nodes.get_mut(*node) {
                    n.transform = *new;
                    rebuild = n.physics.is_some();
                }
                if rebuild {
                    world.rebuild_physics();
                }
            }
            Self::RenameNode { node, new, .. } => {
                if let Some(n) = world.nodes.get_mut(*node) {
                    n.name = new.clone();
                }
            }
            Self::SetEnabled { node, new, .. } => {
                if let Some(n) = world.nodes.get_mut(*node) {
                    n.enabled = *new;
                }
            }
            Self::SetMeshRenderer { node, new, .. } => {
                if let Some(n) = world.nodes.get_mut(*node) {
                    n.mesh_renderer = new.clone();
                }
            }
            Self::SetLight { node, new, .. } => {
                if let Some(n) = world.nodes.get_mut(*node) {
                    n.light = new.clone();
                }
            }
            Self::SetPhysics { node, new, .. } => {
                if let Some(n) = world.nodes.get_mut(*node) {
                    n.physics = new.clone();
                }
                world.rebuild_physics();
            }
            Self::SetScript { node, new, .. } => {
                if let Some(n) = world.nodes.get_mut(*node) {
                    n.script = new.clone();
                }
            }
            Self::SetRaycastSensor { node, new, .. } => {
                if let Some(n) = world.nodes.get_mut(*node) {
                    n.raycast_sensor = new.clone();
                }
            }
            Self::SetStateExtractor { node, new, .. } => {
                if let Some(n) = world.nodes.get_mut(*node) {
                    n.state_extractor = new.clone();
                }
            }
            Self::SetSkeleton { node, new, .. } => {
                if let Some(n) = world.nodes.get_mut(*node) {
                    n.skeleton = new.clone();
                }
                // Reloading rebuilds `animation_runtimes` from the serialized
                // components so added, edited or removed skeletons take effect
                // immediately in the editor.
                world.load_skeletons();
            }
            Self::CreateNode {
                created,
                parent,
                template,
            } => {
                let id = world.nodes.insert(template.clone());
                if let Some(n) = world.nodes.get_mut(id) {
                    n.parent = Some(*parent);
                    n.children.clear();
                }
                if let Some(p) = world.nodes.get_mut(*parent) {
                    p.children.push(id);
                }
                world.rebuild_physics();
                if template.skeleton.is_some() {
                    world.load_skeletons();
                }
                *created = Some(id);
                *selected = Some(id);
            }
            Self::DeleteNode { target, backup } => {
                if *target != world.root {
                    *backup = world.nodes.get(*target).cloned();
                    world.delete_node(*target);
                    if *selected == Some(*target) {
                        *selected = None;
                    }
                }
            }
        }
    }

    pub fn undo(&mut self, world: &mut SceneWorld, selected: &mut Option<NodeId>) {
        match self {
            Self::SetTransform { node, old, .. } => {
                let mut rebuild = false;
                if let Some(n) = world.nodes.get_mut(*node) {
                    n.transform = *old;
                    rebuild = n.physics.is_some();
                }
                if rebuild {
                    world.rebuild_physics();
                }
            }
            Self::RenameNode { node, old, .. } => {
                if let Some(n) = world.nodes.get_mut(*node) {
                    n.name = old.clone();
                }
            }
            Self::SetEnabled { node, old, .. } => {
                if let Some(n) = world.nodes.get_mut(*node) {
                    n.enabled = *old;
                }
            }
            Self::SetMeshRenderer { node, old, .. } => {
                if let Some(n) = world.nodes.get_mut(*node) {
                    n.mesh_renderer = old.clone();
                }
            }
            Self::SetLight { node, old, .. } => {
                if let Some(n) = world.nodes.get_mut(*node) {
                    n.light = old.clone();
                }
            }
            Self::SetPhysics { node, old, .. } => {
                if let Some(n) = world.nodes.get_mut(*node) {
                    n.physics = old.clone();
                }
                world.rebuild_physics();
            }
            Self::SetScript { node, old, .. } => {
                if let Some(n) = world.nodes.get_mut(*node) {
                    n.script = old.clone();
                }
            }
            Self::SetRaycastSensor { node, old, .. } => {
                if let Some(n) = world.nodes.get_mut(*node) {
                    n.raycast_sensor = old.clone();
                }
            }
            Self::SetStateExtractor { node, old, .. } => {
                if let Some(n) = world.nodes.get_mut(*node) {
                    n.state_extractor = old.clone();
                }
            }
            Self::SetSkeleton { node, old, .. } => {
                if let Some(n) = world.nodes.get_mut(*node) {
                    n.skeleton = old.clone();
                }
                world.load_skeletons();
            }
            Self::CreateNode { created, .. } => {
                if let Some(id) = created.take() {
                    world.delete_node(id);
                    if *selected == Some(id) {
                        *selected = None;
                    }
                }
            }
            Self::DeleteNode { target, backup } => {
                if let Some(node_data) = backup.take() {
                    let parent = node_data.parent.unwrap_or(world.root);
                    let has_skeleton = node_data.skeleton.is_some();
                    let id = world.nodes.insert(node_data);
                    if let Some(p) = world.nodes.get_mut(parent) {
                        p.children.push(id);
                    }
                    world.rebuild_physics();
                    if has_skeleton {
                        world.load_skeletons();
                    }
                    *target = id;
                    *selected = Some(id);
                }
            }
        }
    }
}

/// Undo/Redo history stack for the editor.
#[derive(Default)]
pub struct CommandStack {
    pub history: Vec<EditorCommand>,
    pub cursor: usize, // number of executed commands from start
}

impl CommandStack {
    pub fn push_and_execute(
        &mut self,
        mut cmd: EditorCommand,
        world: &mut SceneWorld,
        selected: &mut Option<NodeId>,
    ) {
        self.history.truncate(self.cursor);
        cmd.execute(world, selected);
        self.history.push(cmd);
        self.cursor = self.history.len();
    }

    pub fn can_undo(&self) -> bool {
        self.cursor > 0
    }

    pub fn can_redo(&self) -> bool {
        self.cursor < self.history.len()
    }

    pub fn undo(&mut self, world: &mut SceneWorld, selected: &mut Option<NodeId>) {
        if self.can_undo() {
            self.cursor -= 1;
            self.history[self.cursor].undo(world, selected);
        }
    }

    pub fn redo(&mut self, world: &mut SceneWorld, selected: &mut Option<NodeId>) {
        if self.can_redo() {
            self.history[self.cursor].execute(world, selected);
            self.cursor += 1;
        }
    }

    pub fn clear(&mut self) {
        self.history.clear();
        self.cursor = 0;
    }
}
