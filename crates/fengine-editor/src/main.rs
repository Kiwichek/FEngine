mod camera;
mod commands;
mod export;
mod gltf_safety;
mod node_graph;
mod panels;
mod path_safety;
mod scene_io;

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use egui::{Color32, RichText, Sense, Ui};
use egui_dock::{DockArea, DockState, NodeIndex, Style, TabViewer};
use egui_snarl::Snarl;
use fengine_core::{init_engine_logger, EngineConfig, EngineContext, GameCallbacks};
use fengine_math::{Transform, Vec3};
use fengine_rhi::{
    DebugLineList, SceneDrawItem, SceneFrameDrawData, SceneMeshUpload, SceneMorphDelta,
    SceneVertex, MAX_SCENE_MORPH_WEIGHTS, MAX_SCENE_SKIN_MATRICES,
};
use fengine_scene::mesh::{
    create_cube, create_plane, create_uv_sphere, load_gltf_meshes, MeshData,
};
use fengine_scene::{
    LightComponent, LightKind, MaterialData, MeshKind, MeshRendererComponent, Node, NodeId,
    PhysicsBodyType, PhysicsComponent, SceneSnapshot, SceneWorld,
};
use fengine_vfs::project::{FEngineProject, PROJECT_FILE_NAME};
use fengine_vfs::{HotReloadWatcher, VfsManager};
use transform_gizmo_egui::prelude::*;

use crate::camera::EditorCamera;
use crate::commands::{CommandStack, EditorCommand};
use crate::export::{show_export_dialog, ExportDialogState};
use crate::node_graph::{create_default_snarl, show_node_graph_ui, GraphNode};
use crate::panels::{
    show_asset_browser, show_audio_context, show_command_stack, show_inspector, show_message_log,
    show_world_viewer, AssetAction, AssetBrowserState, InspectorState, MessageLogState,
    WorldViewerState,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum EditorTab {
    WorldViewer,
    ScenePreview,
    Inspector,
    AssetBrowser,
    CommandStack,
    MessageLog,
    AudioContext,
    NodeGraph,
}

impl EditorTab {
    fn title(&self) -> &'static str {
        match self {
            Self::WorldViewer => "World Viewer",
            Self::ScenePreview => "Scene Preview",
            Self::Inspector => "Inspector",
            Self::AssetBrowser => "Asset Browser",
            Self::CommandStack => "Command Stack",
            Self::MessageLog => "Message Log",
            Self::AudioContext => "Audio Context",
            Self::NodeGraph => "Node Graph",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PlayState {
    Editing,
    Playing,
    Paused,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum HotReloadStatus {
    Disabled,
    Active,
    Unavailable,
}

impl HotReloadStatus {
    fn label(self) -> &'static str {
        match self {
            Self::Disabled => "Hot Reload: Off",
            Self::Active => "Hot Reload: On",
            Self::Unavailable => "Hot Reload: Retry",
        }
    }

    fn tooltip(self) -> &'static str {
        match self {
            Self::Disabled => {
                "Watch project files and reload Luau scripts automatically. Click to enable."
            }
            Self::Active => {
                "Watch project files and reload Luau scripts automatically. Click to disable."
            }
            Self::Unavailable => "Hot reload could not start. Click to retry.",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum EditorGizmoTool {
    Translate,
    Rotate,
    Scale,
    Universal,
}

impl EditorGizmoTool {
    fn modes(self) -> EnumSet<GizmoMode> {
        match self {
            Self::Translate => GizmoMode::all_translate(),
            Self::Rotate => GizmoMode::all_rotate(),
            Self::Scale => GizmoMode::all_scale(),
            Self::Universal => GizmoMode::all(),
        }
    }
}

struct MeshCache {
    cpu_meshes: HashMap<u64, MeshData>,
    uploaded_keys: std::collections::HashSet<u64>,
}

impl MeshCache {
    fn new() -> Self {
        let mut cpu_meshes = HashMap::new();
        cpu_meshes.insert(1, create_cube());
        cpu_meshes.insert(2, create_uv_sphere(16, 24));
        cpu_meshes.insert(3, create_plane(10.0));
        Self {
            cpu_meshes,
            uploaded_keys: std::collections::HashSet::new(),
        }
    }

    fn key_for(
        &mut self,
        kind: &MeshKind,
        project_root: &Path,
        trusted_external_models: &std::collections::HashSet<PathBuf>,
    ) -> u64 {
        match kind {
            MeshKind::Cube => 1,
            MeshKind::Sphere => 2,
            MeshKind::Plane => 3,
            MeshKind::Gltf { path, mesh_index } => {
                use std::hash::{Hash, Hasher};
                let mut h = std::collections::hash_map::DefaultHasher::new();
                path.hash(&mut h);
                mesh_index.hash(&mut h);
                let key = (h.finish() & 0x7FFF_FFFF_FFFF_FFFF).max(100);
                if !self.cpu_meshes.contains_key(&key) {
                    let (resolved_path, is_external) =
                        match crate::gltf_safety::resolve_project_model_path(
                            Path::new(path),
                            project_root,
                        ) {
                            Ok((resolved, _)) => (resolved, false),
                            Err(project_error) => {
                                match crate::gltf_safety::resolve_editor_model_path(
                                    Path::new(path),
                                    project_root,
                                ) {
                                    Ok(resolved) if trusted_external_models.contains(&resolved) => {
                                        (resolved, true)
                                    }
                                    _ => {
                                        log::error!(
                                            "Refusing unsafe glTF mesh {path}: {project_error}"
                                        );
                                        return 1;
                                    }
                                }
                            }
                        };
                    let preflight = if is_external {
                        crate::gltf_safety::preflight_gltf_editor_model(
                            &resolved_path,
                            project_root,
                        )
                    } else {
                        crate::gltf_safety::preflight_gltf_resources(&resolved_path, project_root)
                    };
                    if let Err(err) = preflight {
                        log::error!("Refusing unsafe or oversized glTF mesh {path}: {err}");
                        return 1;
                    }
                    match load_gltf_meshes(&resolved_path) {
                        Ok(meshes) => {
                            if let Some(m) = meshes.into_iter().nth(*mesh_index) {
                                self.cpu_meshes.insert(key, m);
                            } else {
                                return 1;
                            }
                        }
                        Err(err) => {
                            log::error!("Failed to load glTF mesh {path}: {err}");
                            return 1;
                        }
                    }
                }
                key
            }
        }
    }

    fn drain_pending_uploads(&mut self) -> Vec<SceneMeshUpload> {
        let mut uploads = Vec::new();
        for (&key, data) in &self.cpu_meshes {
            if self.uploaded_keys.insert(key) {
                let vertices = data
                    .vertices
                    .iter()
                    .map(|v| SceneVertex {
                        pos: v.pos,
                        normal: v.normal,
                        uv: v.uv,
                        color: v.color,
                        joints: v.joints,
                        weights: v.weights,
                    })
                    .collect();
                let morph_deltas = data
                    .morph_deltas
                    .iter()
                    .map(|delta| SceneMorphDelta {
                        position: [delta.position[0], delta.position[1], delta.position[2], 0.0],
                        normal: [delta.normal[0], delta.normal[1], delta.normal[2], 0.0],
                    })
                    .collect();
                uploads.push(SceneMeshUpload {
                    key,
                    vertices,
                    indices: data.indices.clone(),
                    base_color_texture: data.base_color_texture.clone(),
                    morph_count: data.morph_target_count as u32,
                    morph_deltas,
                });
            }
        }
        uploads
    }
}

fn default_dock_state() -> DockState<EditorTab> {
    let mut dock = DockState::new(vec![EditorTab::ScenePreview]);
    let surface = dock.main_surface_mut();
    let [center, left] = surface.split_left(NodeIndex::root(), 0.20, vec![EditorTab::WorldViewer]);
    let [center, _right] = surface.split_right(center, 0.74, vec![EditorTab::Inspector]);
    let [_center, _bottom] = surface.split_below(
        center,
        0.70,
        vec![
            EditorTab::AssetBrowser,
            EditorTab::CommandStack,
            EditorTab::MessageLog,
            EditorTab::AudioContext,
            EditorTab::NodeGraph,
        ],
    );
    let _ = left;
    dock
}

struct ActiveProject {
    manifest: FEngineProject,
    root_dir: PathBuf,
    fproj_path: PathBuf,
}

struct FEngineEditor {
    dock_state: DockState<EditorTab>,
    selected_node: Option<NodeId>,
    selected_nodes: Vec<NodeId>,
    box_select_start: Option<egui::Pos2>,
    camera: EditorCamera,
    gizmo: Gizmo,
    gizmo_tool: EditorGizmoTool,
    gizmo_orientation: GizmoOrientation,
    gizmo_drag_start: Option<(NodeId, Transform)>,
    show_grid: bool,
    show_trajectory: bool,
    show_lights: bool,
    viewport_menu_pos: Option<egui::Pos2>,
    cached_trajectory: Vec<DebugLineList>,
    cached_trajectory_hash: u64,
    play_state: PlayState,
    play_snapshot: Option<SceneSnapshot>,
    current_scene_path: Option<PathBuf>,
    active_project: Option<ActiveProject>,
    show_project_hub: bool,
    new_project_name: String,
    new_project_parent: PathBuf,
    recent_project: Option<PathBuf>,
    export_dialog: ExportDialogState,
    commands: CommandStack,
    world_viewer: WorldViewerState,
    inspector: InspectorState,
    asset_browser: AssetBrowserState,
    message_log: MessageLogState,
    snarl: Snarl<GraphNode>,
    vfs: VfsManager,
    watcher_root: PathBuf,
    watcher: Option<HotReloadWatcher>,
    hot_reload_enabled: bool,
    hot_reload_error: Option<String>,
    mesh_cache: MeshCache,
    trusted_external_models: std::collections::HashSet<PathBuf>,
}

impl FEngineEditor {
    fn new(project_root: PathBuf) -> Self {
        let hot_reload_enabled = true;
        let (watcher, hot_reload_error) =
            Self::create_hot_reload_watcher(&project_root, hot_reload_enabled);
        let default_parent = project_root
            .parent()
            .map(PathBuf::from)
            .unwrap_or_else(|| project_root.clone());

        Self {
            dock_state: default_dock_state(),
            selected_node: None,
            selected_nodes: Vec::new(),
            box_select_start: None,
            camera: EditorCamera::default(),
            gizmo: Gizmo::default(),
            gizmo_tool: EditorGizmoTool::Translate,
            gizmo_orientation: GizmoOrientation::Local,
            gizmo_drag_start: None,
            show_grid: true,
            show_trajectory: true,
            show_lights: true,
            viewport_menu_pos: None,
            cached_trajectory: Vec::new(),
            cached_trajectory_hash: 0,
            play_state: PlayState::Editing,
            play_snapshot: None,
            current_scene_path: None,
            active_project: None,
            show_project_hub: true,
            new_project_name: "MyMobileGame".to_string(),
            new_project_parent: default_parent,
            recent_project: FEngineProject::load_recent_project(),
            export_dialog: ExportDialogState::default(),
            commands: CommandStack::default(),
            world_viewer: WorldViewerState::default(),
            inspector: InspectorState::default(),
            asset_browser: AssetBrowserState::new(project_root.clone()),
            message_log: MessageLogState::new(),
            snarl: create_default_snarl(),
            vfs: VfsManager::new(project_root.clone()),
            watcher_root: project_root,
            watcher,
            hot_reload_enabled,
            hot_reload_error,
            mesh_cache: MeshCache::new(),
            trusted_external_models: std::collections::HashSet::new(),
        }
    }

    fn create_hot_reload_watcher(
        root: &Path,
        enabled: bool,
    ) -> (Option<HotReloadWatcher>, Option<String>) {
        if !enabled {
            return (None, None);
        }

        match HotReloadWatcher::new(root) {
            Ok(watcher) => (Some(watcher), None),
            Err(error) => {
                log::warn!("HotReloadWatcher disabled: {error}");
                (None, Some(error.to_string()))
            }
        }
    }

    fn refresh_hot_reload_watcher(&mut self) {
        let (watcher, error) =
            Self::create_hot_reload_watcher(&self.watcher_root, self.hot_reload_enabled);
        self.watcher = watcher;
        self.hot_reload_error = error;
    }

    fn toggle_hot_reload(&mut self) {
        // If initialization failed, keep the setting enabled and let the button
        // retry without requiring the user to toggle the feature twice.
        if self.hot_reload_enabled && self.watcher.is_none() {
            self.refresh_hot_reload_watcher();
            return;
        }

        self.hot_reload_enabled = !self.hot_reload_enabled;
        self.refresh_hot_reload_watcher();
        log::info!(
            "Hot reload {}",
            if self.hot_reload_enabled {
                "enabled"
            } else {
                "disabled"
            }
        );
    }

    fn hot_reload_status(&self) -> HotReloadStatus {
        hot_reload_status(self.hot_reload_enabled, self.watcher.is_some())
    }

    fn hot_reload_tooltip(&self) -> String {
        if self.hot_reload_status() == HotReloadStatus::Unavailable {
            format!(
                "{} Last error: {}",
                HotReloadStatus::Unavailable.tooltip(),
                self.hot_reload_error.as_deref().unwrap_or("unknown error")
            )
        } else {
            self.hot_reload_status().tooltip().to_string()
        }
    }

    fn setup_starter_scene(world: &mut SceneWorld, selected: &mut Option<NodeId>) {
        let ground = world.spawn_node("Ground", None);
        if let Some(n) = world.nodes.get_mut(ground) {
            n.mesh_renderer = Some(MeshRendererComponent {
                mesh: MeshKind::Plane,
                material: MaterialData {
                    base_color: [0.28, 0.31, 0.36, 1.0],
                    metallic: 0.05,
                    roughness: 0.85,
                },
                morph_weights: Vec::new(),
            });
            n.physics = Some(PhysicsComponent {
                body_type: PhysicsBodyType::Static,
                half_extents: Vec3::new(5.0, 0.05, 5.0),
                restitution: 0.2,
                friction: 0.8,
                ..Default::default()
            });
        }

        let cube = world.spawn_node("HeroCube", None);
        if let Some(n) = world.nodes.get_mut(cube) {
            n.transform.translation = Vec3::new(0.0, 1.5, 0.0);
            n.mesh_renderer = Some(MeshRendererComponent {
                mesh: MeshKind::Cube,
                material: MaterialData {
                    base_color: [0.92, 0.45, 0.22, 1.0],
                    metallic: 0.2,
                    roughness: 0.35,
                },
                morph_weights: Vec::new(),
            });
            n.physics = Some(PhysicsComponent::default());
        }

        let sphere = world.spawn_node("MetalSphere", None);
        if let Some(n) = world.nodes.get_mut(sphere) {
            n.transform.translation = Vec3::new(2.0, 0.8, -0.5);
            n.mesh_renderer = Some(MeshRendererComponent {
                mesh: MeshKind::Sphere,
                material: MaterialData {
                    base_color: [0.30, 0.72, 0.95, 1.0],
                    metallic: 0.85,
                    roughness: 0.22,
                },
                morph_weights: Vec::new(),
            });
        }

        let sun = world.spawn_node("SunLight", None);
        if let Some(n) = world.nodes.get_mut(sun) {
            n.transform.translation = Vec3::new(3.0, 5.0, 3.0);
            n.transform.rotation =
                fengine_math::Quat::from_euler(fengine_math::EulerRot::YXZ, 0.6, -0.9, 0.0);
            n.light = Some(LightComponent {
                kind: LightKind::Directional,
                color: [1.0, 0.97, 0.92],
                intensity: 1.5,
            });
        }

        world.rebuild_physics();
        *selected = Some(cube);
    }

    fn toggle_play(&mut self, engine: &mut EngineContext<'_>) {
        match self.play_state {
            PlayState::Editing => {
                self.play_snapshot = Some(engine.scene.snapshot());
                engine.scene.rebuild_physics();
                *engine.physics_paused = false;
                *engine.scripts_paused = false;
                self.play_state = PlayState::Playing;
                log::info!("Entered Play Mode");
            }
            PlayState::Playing | PlayState::Paused => {
                *engine.physics_paused = false;
                *engine.scripts_paused = false;
                self.play_state = PlayState::Playing;
            }
        }
    }

    fn pause_play(&mut self, engine: &mut EngineContext<'_>) {
        if self.play_state == PlayState::Playing {
            *engine.physics_paused = true;
            *engine.scripts_paused = true;
            self.play_state = PlayState::Paused;
        }
    }

    fn stop_play(&mut self, engine: &mut EngineContext<'_>) {
        if self.play_state != PlayState::Editing {
            *engine.physics_paused = true;
            *engine.scripts_paused = true;
            if let Some(snap) = self.play_snapshot.take() {
                engine.scene.restore(snap);
            }
            self.play_state = PlayState::Editing;
            log::info!("Stopped Play Mode (scene restored)");
        }
    }

    fn save_scene(&mut self, world: &SceneWorld, save_as: bool) {
        let target = if !save_as {
            self.current_scene_path.clone()
        } else {
            None
        };
        let path = target.or_else(|| {
            let mut dlg = rfd::FileDialog::new()
                .add_filter("FEngine Scene", &["fscene.json", "json"])
                .set_file_name("scene.fscene.json");
            if let Some(proj) = &self.active_project {
                dlg = dlg.set_directory(proj.root_dir.join("scenes"));
            }
            dlg.save_file()
        });
        if let Some(p) = path {
            match scene_io::save_scene(world, &p) {
                Ok(()) => {
                    log::info!("Saved scene to {}", p.display());
                    self.current_scene_path = Some(p);
                    self.asset_browser.needs_refresh = true;
                }
                Err(err) => log::error!("Save scene failed: {err}"),
            }
        }
    }

    fn create_and_open_project(
        &mut self,
        parent_dir: &PathBuf,
        name: &str,
        world: &mut SceneWorld,
        script: &mut fengine_script::ScriptEngine,
    ) {
        let clean_name = name.trim();
        if !path_safety::safe_file_name_component(clean_name) {
            log::error!("Project name must be a safe single folder name");
            return;
        }
        let project_dir = parent_dir.join(clean_name);

        let mut starter = SceneWorld::new();
        let mut starter_sel = None;
        Self::setup_starter_scene(&mut starter, &mut starter_sel);
        let starter_json = match scene_io::serialize_scene(&starter) {
            Ok(json) => json,
            Err(error) => {
                log::error!("Could not serialize starter scene: {error}");
                return;
            }
        };

        match FEngineProject::create_in_dir(&project_dir, clean_name, &starter_json) {
            Ok(_) => {
                let fproj = project_dir.join(PROJECT_FILE_NAME);
                self.open_project(fproj, world, script);
            }
            Err(err) => log::error!("Failed to create project: {err}"),
        }
    }

    fn open_project(
        &mut self,
        fproj_path: PathBuf,
        world: &mut SceneWorld,
        script: &mut fengine_script::ScriptEngine,
    ) {
        let Some(raw_root_dir) = fproj_path.parent().map(PathBuf::from) else {
            return;
        };
        let Some(root_dir) = path_safety::canonical_project_root(&raw_root_dir) else {
            log::error!(
                "Refusing project with an unsafe or missing root: {}",
                raw_root_dir.display()
            );
            return;
        };
        let Some(manifest_name) = fproj_path.file_name() else {
            log::error!(
                "Project manifest has no file name: {}",
                fproj_path.display()
            );
            return;
        };
        if manifest_name != std::ffi::OsStr::new(PROJECT_FILE_NAME) {
            log::error!("Selected file is not named {}", PROJECT_FILE_NAME);
            return;
        }
        let safe_manifest_candidate = root_dir.join(manifest_name);
        let (safe_fproj_path, manifest_json) =
            match path_safety::read_project_regular_file(&root_dir, &safe_manifest_candidate) {
                Ok(value) => value,
                Err(err) => {
                    log::error!(
                        "Refusing unsafe project manifest {}: {err}",
                        fproj_path.display()
                    );
                    return;
                }
            };
        let manifest: FEngineProject = match serde_json::from_str(&manifest_json) {
            Ok(m) => m,
            Err(err) => {
                log::error!(
                    "Failed to parse project {}: {err}",
                    safe_fproj_path.display()
                );
                return;
            }
        };
        if [
            manifest.default_scene.as_str(),
            manifest.entry_script.as_str(),
            manifest.assets_dir.as_str(),
        ]
        .iter()
        .any(|path| path_safety::relative_path(path).is_none())
        {
            log::error!("Project manifest contains an unsafe relative path");
            return;
        }

        let scene_path = match path_safety::safe_project_path(
            &root_dir,
            &path_safety::relative_path(&manifest.default_scene).unwrap_or_default(),
        ) {
            Some(path) => path,
            None => {
                log::error!(
                    "Project default scene path is unsafe: {}",
                    manifest.default_scene
                );
                return;
            }
        };
        let script_path = match path_safety::safe_project_path(
            &root_dir,
            &path_safety::relative_path(&manifest.entry_script).unwrap_or_default(),
        ) {
            Some(path) => path,
            None => {
                log::error!(
                    "Project entry script path is unsafe: {}",
                    manifest.entry_script
                );
                return;
            }
        };
        let loaded_scene = if scene_path.exists() {
            match scene_io::load_scene(&scene_path) {
                Ok(snapshot) => Some(snapshot),
                Err(error) => {
                    log::error!(
                        "Failed to load project scene {}: {error}",
                        scene_path.display()
                    );
                    return;
                }
            }
        } else {
            None
        };

        self.vfs = VfsManager::new(&root_dir);
        self.trusted_external_models.clear();
        self.watcher_root = root_dir.clone();
        self.asset_browser = AssetBrowserState::new(root_dir.clone());
        self.refresh_hot_reload_watcher();

        if let Some(snapshot) = loaded_scene {
            world.restore(snapshot);
            self.current_scene_path = Some(scene_path.clone());
            self.selected_node = None;
            self.commands.clear();
            log::info!("Loaded scene from {}", scene_path.display());
        } else {
            *world = SceneWorld::new();
            Self::setup_starter_scene(world, &mut self.selected_node);
            self.current_scene_path = Some(scene_path);
        }

        if script_path.exists() {
            match path_safety::read_project_regular_file(&root_dir, &script_path) {
                Ok((safe_path, source)) => {
                    if let Err(err) =
                        script.load_source(&source, safe_path.to_string_lossy().as_ref())
                    {
                        log::error!(
                            "Failed to load project script {}: {err}",
                            safe_path.display()
                        );
                    }
                }
                Err(err) => log::error!(
                    "Refusing unsafe project script {}: {err}",
                    script_path.display()
                ),
            }
        }

        FEngineProject::save_recent_project(&safe_fproj_path);
        self.recent_project = Some(safe_fproj_path.clone());
        self.show_project_hub = false;
        log::info!(
            "Opened project '{}' ({})",
            manifest.name,
            root_dir.display()
        );
        self.active_project = Some(ActiveProject {
            manifest,
            root_dir,
            fproj_path: safe_fproj_path,
        });
    }

    fn open_scene(&mut self, path: PathBuf, world: &mut SceneWorld) -> bool {
        match scene_io::load_scene(&path) {
            Ok(snapshot) => {
                world.restore(snapshot);
                self.current_scene_path = Some(path.clone());
                self.selected_node = None;
                self.commands.clear();
                log::info!("Loaded scene from {}", path.display());
                true
            }
            Err(err) => {
                log::error!("Open scene failed: {err}");
                false
            }
        }
    }
}

fn hot_reload_status(enabled: bool, watcher_available: bool) -> HotReloadStatus {
    if !enabled {
        HotReloadStatus::Disabled
    } else if watcher_available {
        HotReloadStatus::Active
    } else {
        HotReloadStatus::Unavailable
    }
}

#[cfg(test)]
mod tests {
    use super::{hot_reload_status, HotReloadStatus};

    #[test]
    fn hot_reload_status_reflects_toggle_and_watcher_state() {
        assert_eq!(hot_reload_status(false, false), HotReloadStatus::Disabled);
        assert_eq!(hot_reload_status(false, true), HotReloadStatus::Disabled);
        assert_eq!(hot_reload_status(true, true), HotReloadStatus::Active);
        assert_eq!(hot_reload_status(true, false), HotReloadStatus::Unavailable);
    }

    #[test]
    fn hot_reload_status_labels_are_actionable() {
        assert_eq!(HotReloadStatus::Disabled.label(), "Hot Reload: Off");
        assert_eq!(HotReloadStatus::Active.label(), "Hot Reload: On");
        assert_eq!(HotReloadStatus::Unavailable.label(), "Hot Reload: Retry");
    }
}

struct EditorTabViewer<'a, 'b> {
    editor: &'a mut FEngineEditor,
    engine: &'a mut EngineContext<'b>,
}

impl<'a, 'b> TabViewer for EditorTabViewer<'a, 'b> {
    type Tab = EditorTab;

    fn title(&mut self, tab: &mut Self::Tab) -> egui::WidgetText {
        tab.title().into()
    }

    fn ui(&mut self, ui: &mut Ui, tab: &mut Self::Tab) {
        match tab {
            EditorTab::WorldViewer => {
                show_world_viewer(
                    ui,
                    &mut self.editor.world_viewer,
                    self.engine.scene,
                    &mut self.editor.selected_node,
                    &mut self.editor.selected_nodes,
                    &mut self.editor.commands,
                );
            }
            EditorTab::Inspector => {
                show_inspector(
                    ui,
                    &mut self.editor.inspector,
                    self.engine.scene,
                    &mut self.editor.selected_node,
                    &mut self.editor.commands,
                );
            }
            EditorTab::AssetBrowser => {
                match show_asset_browser(ui, &mut self.editor.asset_browser, &self.editor.vfs) {
                    AssetAction::ImportGltf(path) => {
                        if let Err(error) = gltf_safety::preflight_gltf_editor_model(
                            &path,
                            self.editor.vfs.project_root(),
                        ) {
                            log::error!("glTF import rejected: {error}");
                            return;
                        }
                        let resolved_path = match gltf_safety::resolve_editor_model_path(
                            &path,
                            self.editor.vfs.project_root(),
                        ) {
                            Ok(path) => path,
                            Err(error) => {
                                log::error!("glTF import rejected: {error}");
                                return;
                            }
                        };
                        if !resolved_path.starts_with(self.editor.vfs.project_root()) {
                            self.editor
                                .trusted_external_models
                                .insert(resolved_path.clone());
                        }
                        match self.engine.scene.import_gltf_hierarchy(&resolved_path) {
                            Ok(ids) => {
                                log::info!("Imported {} nodes from {}", ids.len(), path.display());
                                if let Some(&first) = ids.first() {
                                    self.editor.selected_node = Some(first);
                                }
                            }
                            Err(err) => log::error!("glTF import failed: {err}"),
                        }
                    }
                    AssetAction::OpenScene(path) => {
                        if let Some(path) = path_safety::safe_project_abs_path(
                            self.editor.vfs.project_root(),
                            &path,
                        ) {
                            self.editor.open_scene(path, self.engine.scene);
                        } else {
                            log::error!("Refusing to open an unsafe or stale project scene path");
                        }
                    }
                    AssetAction::AttachScript(path) => {
                        let Some(path) = path_safety::safe_project_abs_path(
                            self.editor.vfs.project_root(),
                            &path,
                        ) else {
                            log::error!(
                                "Refusing to attach an unsafe or stale project script path"
                            );
                            return;
                        };
                        if let Some(sel) = self.editor.selected_node {
                            let old = self
                                .engine
                                .scene
                                .nodes
                                .get(sel)
                                .and_then(|n| n.script.clone());
                            self.editor.commands.push_and_execute(
                                EditorCommand::SetScript {
                                    node: sel,
                                    old,
                                    new: Some(fengine_scene::ScriptComponent {
                                        path: path.to_string_lossy().to_string(),
                                    }),
                                },
                                self.engine.scene,
                                &mut self.editor.selected_node,
                            );
                        }
                    }
                    AssetAction::BakeOzz(path) => {
                        if let Err(error) = gltf_safety::preflight_gltf_editor_model(
                            &path,
                            self.editor.vfs.project_root(),
                        ) {
                            log::error!("glTF -> .ozz bake rejected: {error}");
                            return;
                        }
                        let resolved_path = match gltf_safety::resolve_editor_model_path(
                            &path,
                            self.editor.vfs.project_root(),
                        ) {
                            Ok(path) => path,
                            Err(error) => {
                                log::error!("glTF -> .ozz bake rejected: {error}");
                                return;
                            }
                        };
                        let out_dir = resolved_path
                            .parent()
                            .unwrap_or(self.editor.vfs.project_root());
                        match fengine_scene::ozz_bake::bake_gltf_to_ozz(&resolved_path, out_dir) {
                            Ok(baked) => {
                                log::info!(
                                    "Baked {} ({} animations) to {}",
                                    path.display(),
                                    baked.animation_paths.len(),
                                    baked.skeleton_path.display()
                                );
                                self.editor.asset_browser.needs_refresh = true;
                            }
                            Err(error) => log::error!("glTF -> .ozz bake failed: {error}"),
                        }
                    }
                    AssetAction::None => {}
                }
            }
            EditorTab::CommandStack => {
                show_command_stack(
                    ui,
                    &mut self.editor.commands,
                    self.engine.scene,
                    &mut self.editor.selected_node,
                );
            }
            EditorTab::MessageLog => {
                show_message_log(ui, &mut self.editor.message_log);
            }
            EditorTab::AudioContext => {
                show_audio_context(ui, self.engine.audio);
            }
            EditorTab::NodeGraph => {
                show_node_graph_ui(ui, &mut self.editor.snarl);
            }
            EditorTab::ScenePreview => {
                self.show_scene_preview(ui);
            }
        }
    }
}

impl<'a, 'b> EditorTabViewer<'a, 'b> {
    fn show_scene_preview(&mut self, ui: &mut Ui) {
        // Toolbar
        ui.horizontal(|ui| {
            let play_col = if self.editor.play_state == PlayState::Playing {
                Color32::from_rgb(90, 210, 110)
            } else {
                ui.visuals().text_color()
            };
            if ui.button(RichText::new("▶ Play").color(play_col)).clicked() {
                self.editor.toggle_play(self.engine);
            }
            if ui
                .add_enabled(
                    self.editor.play_state == PlayState::Playing,
                    egui::Button::new("⏸ Pause"),
                )
                .clicked()
            {
                self.editor.pause_play(self.engine);
            }
            if ui
                .add_enabled(
                    self.editor.play_state != PlayState::Editing,
                    egui::Button::new("⏹ Stop"),
                )
                .clicked()
            {
                self.editor.stop_play(self.engine);
            }

            ui.separator();
            ui.selectable_value(
                &mut self.editor.gizmo_tool,
                EditorGizmoTool::Translate,
                "Move (W)",
            );
            ui.selectable_value(
                &mut self.editor.gizmo_tool,
                EditorGizmoTool::Rotate,
                "Rotate (E)",
            );
            ui.selectable_value(
                &mut self.editor.gizmo_tool,
                EditorGizmoTool::Scale,
                "Scale (R)",
            );
            ui.selectable_value(
                &mut self.editor.gizmo_tool,
                EditorGizmoTool::Universal,
                "All (T)",
            );

            ui.separator();
            ui.selectable_value(
                &mut self.editor.gizmo_orientation,
                GizmoOrientation::Local,
                "Local",
            );
            ui.selectable_value(
                &mut self.editor.gizmo_orientation,
                GizmoOrientation::Global,
                "World",
            );

            ui.separator();
            ui.checkbox(&mut self.editor.show_grid, "Grid");
            ui.checkbox(&mut self.editor.show_trajectory, "Trajectory");
            ui.checkbox(&mut self.editor.show_lights, "Lights");
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                ui.label(format!("FPS: {:.0}", self.engine.fps));
            });
        });
        ui.separator();

        // 3D Viewport Area
        let avail = ui.available_size();
        let vp_w = (avail.x * ui.ctx().pixels_per_point()).max(64.0) as u32;
        let vp_h = (avail.y * ui.ctx().pixels_per_point()).max(64.0) as u32;

        let (rect, response) = ui.allocate_exact_size(avail, Sense::click_and_drag());
        ui.painter().image(
            self.engine.viewport_texture_id,
            rect,
            egui::Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(1.0, 1.0)),
            Color32::WHITE,
        );

        self.editor
            .camera
            .handle_input(ui, &response, self.engine.dt);

        // Gizmo interaction on selected node
        let aspect = rect.width().max(1.0) / rect.height().max(1.0);
        let view = self.editor.camera.view_matrix();
        let proj = self.editor.camera.proj_matrix(aspect);

        let mut gizmo_used = false;
        if let Some(sel_id) = self.editor.selected_node {
            if let Some(node) = self.engine.scene.nodes.get(sel_id) {
                let tf = node.transform;
                let gizmo_tf =
                    transform_gizmo_egui::math::Transform::from_scale_rotation_translation(
                        transform_gizmo_egui::math::DVec3::new(
                            tf.scale.x as f64,
                            tf.scale.y as f64,
                            tf.scale.z as f64,
                        ),
                        transform_gizmo_egui::math::DQuat::from_xyzw(
                            tf.rotation.x as f64,
                            tf.rotation.y as f64,
                            tf.rotation.z as f64,
                            tf.rotation.w as f64,
                        ),
                        transform_gizmo_egui::math::DVec3::new(
                            tf.translation.x as f64,
                            tf.translation.y as f64,
                            tf.translation.z as f64,
                        ),
                    );

                self.editor.gizmo.update_config(GizmoConfig {
                    view_matrix: view.as_dmat4().transpose().to_cols_array_2d().into(),
                    projection_matrix: proj.as_dmat4().transpose().to_cols_array_2d().into(),
                    viewport: rect,
                    modes: self.editor.gizmo_tool.modes(),
                    orientation: self.editor.gizmo_orientation,
                    pixels_per_point: ui.ctx().pixels_per_point(),
                    ..Default::default()
                });

                let pointer_in_viewport = ui.rect_contains_pointer(rect);
                if pointer_in_viewport || self.editor.gizmo_drag_start.is_some() {
                    if let Some((_res, new_tfs)) = self.editor.gizmo.interact(ui, &[gizmo_tf]) {
                        gizmo_used = true;
                        if self.editor.gizmo_drag_start.is_none() {
                            self.editor.gizmo_drag_start = Some((sel_id, tf));
                        }
                        if let Some(nt) = new_tfs.first() {
                            if let Some(n) = self.engine.scene.nodes.get_mut(sel_id) {
                                n.transform.translation = Vec3::new(
                                    nt.translation.x as f32,
                                    nt.translation.y as f32,
                                    nt.translation.z as f32,
                                );
                                n.transform.rotation = fengine_math::Quat::from_xyzw(
                                    nt.rotation.v.x as f32,
                                    nt.rotation.v.y as f32,
                                    nt.rotation.v.z as f32,
                                    nt.rotation.s as f32,
                                );
                                n.transform.scale = Vec3::new(
                                    nt.scale.x as f32,
                                    nt.scale.y as f32,
                                    nt.scale.z as f32,
                                );
                            }
                            if self.editor.play_state == PlayState::Editing {
                                self.engine.scene.rebuild_physics();
                            }
                        }
                    }
                } else {
                    // Draw gizmo without creating an egui `ui.interact` widget under the cursor outside the viewport.
                    let _ = self.editor.gizmo.update(
                        GizmoInteraction {
                            cursor_pos: (-10000.0, -10000.0),
                            hovered: false,
                            drag_started: false,
                            dragging: false,
                        },
                        &[gizmo_tf],
                    );
                    let draw_data = self.editor.gizmo.draw();
                    egui::Painter::new(ui.ctx().clone(), ui.layer_id(), rect).add(egui::Mesh {
                        indices: draw_data.indices,
                        vertices: draw_data
                            .vertices
                            .into_iter()
                            .zip(draw_data.colors)
                            .map(|(pos, [r, g, b, a])| egui::epaint::Vertex {
                                pos: pos.into(),
                                uv: egui::Pos2::default(),
                                color: egui::Rgba::from_rgba_premultiplied(r, g, b, a).into(),
                            })
                            .collect(),
                        ..Default::default()
                    });
                }

                if !gizmo_used && !ui.input(|i| i.pointer.primary_down()) {
                    if let Some((start_id, start_tf)) = self.editor.gizmo_drag_start.take() {
                        if let Some(cur_tf) =
                            self.engine.scene.nodes.get(start_id).map(|n| n.transform)
                        {
                            if cur_tf != start_tf {
                                self.editor.commands.push_and_execute(
                                    EditorCommand::SetTransform {
                                        node: start_id,
                                        label: "Gizmo Transform",
                                        old: start_tf,
                                        new: cur_tf,
                                    },
                                    self.engine.scene,
                                    &mut self.editor.selected_node,
                                );
                            }
                        }
                    }
                }
            }
        }

        // Marquee (LMB drag) & Raycast picking (LMB/RMB click)
        let pointer_in_vp = ui.rect_contains_pointer(rect);
        let lmb_pressed = pointer_in_vp && ui.input(|i| i.pointer.primary_pressed());
        let lmb_down = ui.input(|i| i.pointer.primary_down());
        let lmb_released = ui.input(|i| i.pointer.primary_released());
        let lmb_clicked = pointer_in_vp && ui.input(|i| i.pointer.primary_clicked());
        let rmb_clicked = pointer_in_vp && ui.input(|i| i.pointer.secondary_clicked());

        if gizmo_used {
            self.editor.box_select_start = None;
        } else if lmb_pressed && self.editor.viewport_menu_pos.is_none() {
            self.editor.box_select_start = ui.input(|i| i.pointer.interact_pos());
        }

        if let Some(start) = self.editor.box_select_start {
            let cur = ui
                .input(|i| i.pointer.hover_pos().or_else(|| i.pointer.interact_pos()))
                .unwrap_or(start);
            let sel_rect = egui::Rect::from_two_pos(start, cur);
            let is_drag = start.distance(cur) > 5.0;

            if lmb_down && is_drag {
                ui.painter().rect_filled(
                    sel_rect,
                    0.0,
                    Color32::from_rgba_unmultiplied(65, 150, 255, 45),
                );
                ui.painter().rect_stroke(
                    sel_rect,
                    0.0,
                    egui::Stroke::new(1.5_f32, Color32::from_rgb(95, 180, 255)),
                    egui::StrokeKind::Inside,
                );
            }

            if lmb_released {
                self.editor.box_select_start = None;
                if is_drag {
                    let vp = proj * view;
                    let shift = ui.input(|i| i.modifiers.shift);
                    if !shift {
                        self.editor.selected_nodes.clear();
                    }
                    for (id, node) in self.engine.scene.nodes.iter() {
                        if id == self.engine.scene.root || !node.enabled {
                            continue;
                        }
                        if node.mesh_renderer.is_none() && node.light.is_none() {
                            continue;
                        }
                        let world_pos = self
                            .engine
                            .scene
                            .world_matrix(id)
                            .transform_point3(Vec3::ZERO);
                        let clip = vp
                            * fengine_math::Vec4::new(world_pos.x, world_pos.y, world_pos.z, 1.0);
                        if clip.w > 0.001 {
                            let ndc_x = clip.x / clip.w;
                            let ndc_y = clip.y / clip.w;
                            let sx = rect.min.x + (ndc_x * 0.5 + 0.5) * rect.width();
                            let sy = rect.min.y + (0.5 - ndc_y * 0.5) * rect.height();
                            if sel_rect.contains(egui::pos2(sx, sy))
                                && !self.editor.selected_nodes.contains(&id)
                            {
                                self.editor.selected_nodes.push(id);
                            }
                        }
                    }
                    self.editor.selected_node = self.editor.selected_nodes.first().copied();
                }
            }
        }

        if !gizmo_used && (lmb_clicked || rmb_clicked) {
            if let Some(pos) = ui.input(|i| i.pointer.interact_pos()) {
                let (ray_o, ray_d) = self.editor.camera.screen_to_ray(pos, rect);
                if let Some((hit_id, _dist)) = self.engine.scene.raycast_nodes(ray_o, ray_d) {
                    if lmb_clicked && ui.input(|i| i.modifiers.shift) {
                        if !self.editor.selected_nodes.contains(&hit_id) {
                            self.editor.selected_nodes.push(hit_id);
                        }
                    } else {
                        self.editor.selected_nodes = vec![hit_id];
                    }
                    self.editor.selected_node = Some(hit_id);
                } else if lmb_clicked && self.editor.viewport_menu_pos.is_none() {
                    self.editor.selected_nodes.clear();
                    self.editor.selected_node = None;
                }
                if rmb_clicked {
                    self.editor.viewport_menu_pos = Some(pos);
                }
            }
        }

        // 3D Viewport Right-Click Context Menu
        if let Some(menu_pos) = self.editor.viewport_menu_pos {
            let mut close_menu = ui.input(|i| i.key_pressed(egui::Key::Escape));
            let area_resp = egui::Area::new(ui.id().with("vp_ctx_menu"))
                .order(egui::Order::Foreground)
                .fixed_pos(menu_pos)
                .show(ui.ctx(), |ui| {
                    egui::Frame::popup(ui.style()).show(ui, |ui| {
                        ui.set_min_width(170.0);
                        if let Some(sel) = self.editor.selected_node {
                            if sel != self.engine.scene.root {
                                let node_name = self
                                    .engine
                                    .scene
                                    .nodes
                                    .get(sel)
                                    .map(|n| n.name.clone())
                                    .unwrap_or_else(|| "Node".to_string());
                                ui.label(RichText::new(format!("Selected: {node_name}")).strong());
                                if ui.button("🎯 Focus Camera").clicked() {
                                    if let Some(n) = self.engine.scene.nodes.get(sel) {
                                        self.editor.camera.position = n.transform.translation
                                            - self.editor.camera.forward() * 5.0;
                                    }
                                    close_menu = true;
                                }
                                if ui.button("📋 Duplicate").clicked() {
                                    if let Some(mut clone) =
                                        self.engine.scene.nodes.get(sel).cloned()
                                    {
                                        clone.name = format!("{}_Copy", clone.name);
                                        clone.transform.translation += Vec3::new(0.8, 0.0, 0.8);
                                        clone.children.clear();
                                        clone.rigid_body = None;
                                        let parent = clone.parent.unwrap_or(self.engine.scene.root);
                                        self.editor.commands.push_and_execute(
                                            EditorCommand::CreateNode {
                                                created: None,
                                                parent,
                                                template: clone,
                                            },
                                            self.engine.scene,
                                            &mut self.editor.selected_node,
                                        );
                                    }
                                    close_menu = true;
                                }
                                if ui
                                    .button(
                                        RichText::new("🗑 Delete (Del)").color(Color32::LIGHT_RED),
                                    )
                                    .clicked()
                                {
                                    let to_delete: Vec<NodeId> =
                                        if self.editor.selected_nodes.is_empty() {
                                            vec![sel]
                                        } else {
                                            self.editor.selected_nodes.clone()
                                        };
                                    for id in to_delete {
                                        if id != self.engine.scene.root {
                                            self.editor.commands.push_and_execute(
                                                EditorCommand::DeleteNode {
                                                    target: id,
                                                    backup: None,
                                                },
                                                self.engine.scene,
                                                &mut self.editor.selected_node,
                                            );
                                        }
                                    }
                                    self.editor.selected_nodes.clear();
                                    close_menu = true;
                                }
                                ui.separator();
                            }
                        }

                        let parent = self.editor.selected_node.unwrap_or(self.engine.scene.root);
                        if ui.button("+ Cube").clicked() {
                            let mut t = Node::empty("Cube", Some(parent));
                            t.mesh_renderer = Some(MeshRendererComponent {
                                mesh: MeshKind::Cube,
                                material: MaterialData::default(),
                                morph_weights: Vec::new(),
                            });
                            self.editor.commands.push_and_execute(
                                EditorCommand::CreateNode {
                                    created: None,
                                    parent,
                                    template: t,
                                },
                                self.engine.scene,
                                &mut self.editor.selected_node,
                            );
                            close_menu = true;
                        }
                        if ui.button("+ Sphere").clicked() {
                            let mut t = Node::empty("Sphere", Some(parent));
                            t.mesh_renderer = Some(MeshRendererComponent {
                                mesh: MeshKind::Sphere,
                                material: MaterialData::default(),
                                morph_weights: Vec::new(),
                            });
                            self.editor.commands.push_and_execute(
                                EditorCommand::CreateNode {
                                    created: None,
                                    parent,
                                    template: t,
                                },
                                self.engine.scene,
                                &mut self.editor.selected_node,
                            );
                            close_menu = true;
                        }
                        if ui.button("+ Point Light").clicked() {
                            let mut t = Node::empty("PointLight", Some(parent));
                            t.light = Some(LightComponent::default());
                            self.editor.commands.push_and_execute(
                                EditorCommand::CreateNode {
                                    created: None,
                                    parent,
                                    template: t,
                                },
                                self.engine.scene,
                                &mut self.editor.selected_node,
                            );
                            close_menu = true;
                        }
                        if ui.button("+ Empty Node").clicked() {
                            self.editor.commands.push_and_execute(
                                EditorCommand::CreateNode {
                                    created: None,
                                    parent,
                                    template: Node::empty("EmptyNode", Some(parent)),
                                },
                                self.engine.scene,
                                &mut self.editor.selected_node,
                            );
                            close_menu = true;
                        }
                    });
                });

            // Close if clicked outside the popup (on a frame after opening)
            if !rmb_clicked
                && ui.input(|i| i.pointer.any_click())
                && !area_resp.response.contains_pointer()
            {
                close_menu = true;
            }
            if close_menu {
                self.editor.viewport_menu_pos = None;
            }
        }

        // Build 3D scene draw list for Vulkan offscreen pass
        let mut items = Vec::new();
        let mut skin_palettes: Vec<[[f32; 4]; 4]> = Vec::new();
        let mut frame_morph_weights: Vec<f32> = Vec::new();
        let mut light_dir = Vec3::new(0.4, 0.85, 0.4).normalize();
        let mut light_color = [1.0, 0.98, 0.95];
        let mut point_light_pos = [0.0f32; 3];
        let mut point_light_range = 0.0f32;
        let mut point_light_color = [0.0f32; 3];
        let mut light_gizmos: Vec<DebugLineList> = Vec::new();

        let node_ids: Vec<NodeId> = self.engine.scene.nodes.keys().collect();
        for id in node_ids {
            let Some(node) = self.engine.scene.nodes.get(id) else {
                continue;
            };
            if !node.enabled {
                continue;
            }
            if let Some(light) = &node.light {
                let is_sel = self.editor.selected_node == Some(id)
                    || self.editor.selected_nodes.contains(&id);
                let gizmo_col = if is_sel {
                    [1.0, 0.85, 0.2, 1.0]
                } else {
                    [light.color[0], light.color[1], light.color[2], 0.85]
                };
                let world_mat = self.engine.scene.world_matrix(id);
                let pos = world_mat.transform_point3(Vec3::ZERO);

                match light.kind {
                    LightKind::Directional => {
                        let shine_dir = (node.transform.rotation * Vec3::NEG_Z).normalize_or_zero();
                        let shine_dir = if shine_dir.length_squared() > 0.01 {
                            shine_dir
                        } else {
                            Vec3::new(-0.4, -0.85, -0.4).normalize()
                        };
                        light_dir = -shine_dir;
                        light_color = [
                            light.color[0] * light.intensity,
                            light.color[1] * light.intensity,
                            light.color[2] * light.intensity,
                        ];

                        if self.editor.show_lights {
                            let mut segs = Vec::new();
                            let right = shine_dir.any_orthogonal_vector().normalize();
                            let up = shine_dir.cross(right).normalize();
                            let r = 0.45f32;
                            let ray_len = 2.4f32;
                            let steps = 16usize;
                            for s in 0..steps {
                                let a0 = (s as f32 / steps as f32) * std::f32::consts::TAU;
                                let a1 = ((s + 1) as f32 / steps as f32) * std::f32::consts::TAU;
                                let p0 = pos + (right * a0.cos() + up * a0.sin()) * r;
                                let p1 = pos + (right * a1.cos() + up * a1.sin()) * r;
                                segs.push((p0.to_array(), p1.to_array()));
                                if s % 2 == 0 {
                                    let end = p0 + shine_dir * ray_len;
                                    segs.push((p0.to_array(), end.to_array()));
                                }
                            }
                            light_gizmos.push(DebugLineList {
                                segments: segs,
                                color: gizmo_col,
                            });
                        }
                    }
                    LightKind::Point { range } => {
                        if point_light_range <= 0.0 {
                            point_light_pos = pos.to_array();
                            point_light_range = range.max(0.1);
                            point_light_color = [
                                light.color[0] * light.intensity,
                                light.color[1] * light.intensity,
                                light.color[2] * light.intensity,
                            ];
                        }

                        if self.editor.show_lights {
                            let mut segs = Vec::new();
                            // Inner bulb star
                            let b = 0.25f32;
                            segs.push(([pos.x - b, pos.y, pos.z], [pos.x + b, pos.y, pos.z]));
                            segs.push(([pos.x, pos.y - b, pos.z], [pos.x, pos.y + b, pos.z]));
                            segs.push(([pos.x, pos.y, pos.z - b], [pos.x, pos.y, pos.z + b]));

                            // 3 orthogonal range circles (XY, XZ, YZ) like Unity/Godot
                            let steps = 32usize;
                            let r = range.max(0.1);
                            for s in 0..steps {
                                let a0 = (s as f32 / steps as f32) * std::f32::consts::TAU;
                                let a1 = ((s + 1) as f32 / steps as f32) * std::f32::consts::TAU;
                                let (s0, c0) = a0.sin_cos();
                                let (s1, c1) = a1.sin_cos();
                                // XY
                                segs.push((
                                    [pos.x + c0 * r, pos.y + s0 * r, pos.z],
                                    [pos.x + c1 * r, pos.y + s1 * r, pos.z],
                                ));
                                // XZ
                                segs.push((
                                    [pos.x + c0 * r, pos.y, pos.z + s0 * r],
                                    [pos.x + c1 * r, pos.y, pos.z + s1 * r],
                                ));
                                // YZ
                                segs.push((
                                    [pos.x, pos.y + c0 * r, pos.z + s0 * r],
                                    [pos.x, pos.y + c1 * r, pos.z + s1 * r],
                                ));
                            }
                            light_gizmos.push(DebugLineList {
                                segments: segs,
                                color: gizmo_col,
                            });
                        }
                    }
                }
            }
            if node.raycast_sensor.is_some() {
                // AI lidar preview: draw every sensor ray up to its hit point
                // (or max distance) and mark hit points with small crosses.
                let rays = self.engine.scene.raycast_sensor(id);
                if !rays.is_empty() {
                    let is_sel = self.editor.selected_node == Some(id)
                        || self.editor.selected_nodes.contains(&id);
                    let mut beams = Vec::with_capacity(rays.len());
                    let mut hits = Vec::new();
                    for ray in &rays {
                        let end = ray.end();
                        beams.push((ray.origin.to_array(), end.to_array()));
                        if ray.hit {
                            let r = (ray.distance * 0.03).clamp(0.04, 0.18);
                            hits.push((
                                (end - Vec3::X * r).to_array(),
                                (end + Vec3::X * r).to_array(),
                            ));
                            hits.push((
                                (end - Vec3::Y * r).to_array(),
                                (end + Vec3::Y * r).to_array(),
                            ));
                        }
                    }
                    light_gizmos.push(DebugLineList {
                        segments: beams,
                        color: if is_sel {
                            [1.0, 0.72, 0.15, 0.95]
                        } else {
                            [0.25, 0.75, 1.0, 0.8]
                        },
                    });
                    if !hits.is_empty() {
                        light_gizmos.push(DebugLineList {
                            segments: hits,
                            color: [0.35, 1.0, 0.5, 0.95],
                        });
                    }
                }
            }
            if let Some(mr) = &node.mesh_renderer {
                let mesh_key = self.editor.mesh_cache.key_for(
                    &mr.mesh,
                    self.editor.vfs.project_root(),
                    &self.editor.trusted_external_models,
                );
                let cpu_mesh = self.editor.mesh_cache.cpu_meshes.get(&mesh_key);
                let (bmin, bmax) = cpu_mesh
                    .map(|m| (m.bounds_min.to_array(), m.bounds_max.to_array()))
                    .unwrap_or(([-0.5; 3], [0.5; 3]));
                let model = self.engine.scene.world_matrix(id).to_cols_array_2d();
                let (skin_offset, skin_count) = cpu_mesh
                    .and_then(|mesh| mesh.skin.as_ref())
                    .and_then(|skin| self.engine.scene.skin_palette(id, skin))
                    .filter(|palette| {
                        !palette.is_empty()
                            && skin_palettes
                                .len()
                                .checked_add(palette.len())
                                .is_some_and(|len| len <= MAX_SCENE_SKIN_MATRICES)
                    })
                    .map(|palette| {
                        let offset = skin_palettes.len() as u32;
                        let count = palette.len() as u32;
                        skin_palettes.extend(palette.iter().map(|m| m.to_cols_array_2d()));
                        (offset, count)
                    })
                    .unwrap_or((0, 0));
                let (morph_offset, morph_count) = cpu_mesh
                    .filter(|mesh| mesh.morph_target_count > 0)
                    .and_then(|mesh| {
                        let count = mesh.morph_target_count;
                        let weights: Vec<f32> = (0..count)
                            .map(|i| {
                                if mr.morph_weights.is_empty() {
                                    mesh.default_morph_weights.get(i).copied().unwrap_or(0.0)
                                } else {
                                    mr.morph_weights.get(i).copied().unwrap_or_else(|| {
                                        mesh.default_morph_weights.get(i).copied().unwrap_or(0.0)
                                    })
                                }
                            })
                            .collect();
                        let len = frame_morph_weights.len().checked_add(count)?;
                        (len <= MAX_SCENE_MORPH_WEIGHTS).then(|| {
                            let offset = frame_morph_weights.len() as u32;
                            frame_morph_weights.extend(weights);
                            (offset, count as u32)
                        })
                    })
                    .unwrap_or((0, 0));
                items.push(SceneDrawItem {
                    mesh_key,
                    model,
                    base_color: mr.material.base_color,
                    metallic: mr.material.metallic,
                    roughness: mr.material.roughness,
                    selected: self.editor.selected_node == Some(id)
                        || self.editor.selected_nodes.contains(&id),
                    bounds_min: bmin,
                    bounds_max: bmax,
                    skin_offset,
                    skin_count,
                    morph_offset,
                    morph_count,
                });
            }
        }

        let mut debug_lines = light_gizmos;

        // Draw loaded ozz skeletons as parent-child lines. This gives the
        // editor an immediate way to inspect imported joint hierarchies while
        // the current forward renderer still uses its existing static mesh
        // path.
        for &node_id in self.engine.scene.animation_runtimes.keys() {
            let segments = self.engine.scene.skeleton_debug_lines(node_id);
            if segments.is_empty() {
                continue;
            }
            let selected = self.editor.selected_node == Some(node_id)
                || self.editor.selected_nodes.contains(&node_id);
            debug_lines.push(DebugLineList {
                segments,
                color: if selected {
                    [1.0, 0.75, 0.15, 1.0]
                } else {
                    [0.2, 0.85, 1.0, 1.0]
                },
            });
        }

        if self.editor.show_trajectory {
            use std::hash::{Hash, Hasher};
            let mut hasher = std::collections::hash_map::DefaultHasher::new();
            self.editor.selected_node.hash(&mut hasher);
            for (id, n) in self.engine.scene.nodes.iter() {
                if let Some(p) = &n.physics {
                    id.hash(&mut hasher);
                    n.enabled.hash(&mut hasher);
                    for v in n.transform.translation.to_array() {
                        v.to_bits().hash(&mut hasher);
                    }
                    for v in n.transform.rotation.to_array() {
                        v.to_bits().hash(&mut hasher);
                    }
                    for v in n.transform.scale.to_array() {
                        v.to_bits().hash(&mut hasher);
                    }
                    (p.body_type as u8).hash(&mut hasher);
                    for v in p.half_extents.to_array() {
                        v.to_bits().hash(&mut hasher);
                    }
                    p.restitution.to_bits().hash(&mut hasher);
                    p.friction.to_bits().hash(&mut hasher);
                    for v in p.initial_velocity.to_array() {
                        v.to_bits().hash(&mut hasher);
                    }
                }
            }
            let state_hash = hasher.finish();

            if state_hash != self.editor.cached_trajectory_hash {
                self.editor.cached_trajectory_hash = state_hash;
                self.editor.cached_trajectory.clear();

                let targets: Vec<NodeId> = match self.editor.selected_node {
                    Some(sel)
                        if self
                            .engine
                            .scene
                            .nodes
                            .get(sel)
                            .is_some_and(|n| n.physics.is_some()) =>
                    {
                        vec![sel]
                    }
                    _ => self
                        .engine
                        .scene
                        .nodes
                        .iter()
                        .filter(|(_, n)| {
                            n.enabled
                                && n.physics
                                    .as_ref()
                                    .is_some_and(|p| p.body_type == PhysicsBodyType::Dynamic)
                        })
                        .map(|(id, _)| id)
                        .collect(),
                };

                for id in targets {
                    let pts = self.engine.scene.predict_trajectory(id, 80, 1.0 / 30.0);
                    if pts.len() >= 2 {
                        let segments: Vec<([f32; 3], [f32; 3])> = pts
                            .windows(2)
                            .map(|w| (w[0].to_array(), w[1].to_array()))
                            .collect();
                        self.editor.cached_trajectory.push(DebugLineList {
                            segments,
                            color: [0.15, 0.95, 0.85, 1.0],
                        });

                        if let Some(&end) = pts.last() {
                            let r = 0.25;
                            self.editor.cached_trajectory.push(DebugLineList {
                                segments: vec![
                                    ([end.x - r, end.y, end.z], [end.x + r, end.y, end.z]),
                                    ([end.x, end.y - r, end.z], [end.x, end.y + r, end.z]),
                                    ([end.x, end.y, end.z - r], [end.x, end.y, end.z + r]),
                                ],
                                color: [0.30, 1.0, 0.40, 1.0],
                            });
                        }
                    }
                }
            }

            debug_lines.extend(self.editor.cached_trajectory.iter().cloned());
        }

        let meshes_to_upload = self.editor.mesh_cache.drain_pending_uploads();
        *self.engine.scene_draw = Some(SceneFrameDrawData {
            viewport_size: [vp_w, vp_h],
            view_proj: (proj * view).to_cols_array_2d(),
            camera_pos: self.editor.camera.position.to_array(),
            light_dir: light_dir.to_array(),
            light_color,
            point_light_pos,
            point_light_range,
            point_light_color,
            show_grid: self.editor.show_grid,
            clear_color: [0.11, 0.12, 0.15, 1.0],
            meshes_to_upload,
            items,
            debug_lines,
            skin_palettes,
            morph_weights: frame_morph_weights,
        });
    }
}

impl GameCallbacks for FEngineEditor {
    fn on_init(&mut self, engine: &mut EngineContext<'_>) {
        Self::setup_starter_scene(engine.scene, &mut self.selected_node);
        log::info!("FEngine Editor initialized");
    }

    fn on_ui(&mut self, ui: &mut Ui, engine: &mut EngineContext<'_>) {
        let ctx = ui.ctx().clone();
        // Poll hot-reload watcher
        if let Some(ref watcher) = self.watcher {
            let changed = watcher.poll_changes();
            if !changed.is_empty() {
                self.asset_browser.needs_refresh = true;
                for path in changed {
                    if path.extension().and_then(|e| e.to_str()) == Some("luau") {
                        if let Ok((safe_path, source)) =
                            path_safety::read_project_regular_file(&self.watcher_root, &path)
                        {
                            log::info!("Hot-reloading Luau script: {}", safe_path.display());
                            if let Err(error) = engine
                                .script
                                .load_source(&source, safe_path.to_string_lossy().as_ref())
                            {
                                log::error!(
                                    "Hot-reload failed for {}: {error}",
                                    safe_path.display()
                                );
                            }
                        } else {
                            log::warn!(
                                "Ignoring unsafe, missing, or non-regular hot-reload path: {}",
                                path.display()
                            );
                        }
                    }
                }
            }
        }

        // Global shortcuts (when not typing in a text field)
        if !ctx.egui_wants_keyboard_input() {
            ctx.input(|i| {
                if i.modifiers.ctrl && i.key_pressed(egui::Key::Z) {
                    self.commands.undo(engine.scene, &mut self.selected_node);
                }
                if i.modifiers.ctrl && i.key_pressed(egui::Key::Y) {
                    self.commands.redo(engine.scene, &mut self.selected_node);
                }
                if i.modifiers.ctrl && i.key_pressed(egui::Key::S) {
                    self.save_scene(engine.scene, false);
                }
                if i.key_pressed(egui::Key::W) && !i.pointer.secondary_down() {
                    self.gizmo_tool = EditorGizmoTool::Translate;
                }
                if i.key_pressed(egui::Key::E) && !i.pointer.secondary_down() {
                    self.gizmo_tool = EditorGizmoTool::Rotate;
                }
                if i.key_pressed(egui::Key::R) && !i.pointer.secondary_down() {
                    self.gizmo_tool = EditorGizmoTool::Scale;
                }
                if i.key_pressed(egui::Key::T) && !i.pointer.secondary_down() {
                    self.gizmo_tool = EditorGizmoTool::Universal;
                }
                if i.key_pressed(egui::Key::Delete) {
                    let to_delete: Vec<NodeId> = if !self.selected_nodes.is_empty() {
                        self.selected_nodes.clone()
                    } else if let Some(sel) = self.selected_node {
                        vec![sel]
                    } else {
                        Vec::new()
                    };
                    for id in to_delete {
                        if id != engine.scene.root {
                            self.commands.push_and_execute(
                                EditorCommand::DeleteNode {
                                    target: id,
                                    backup: None,
                                },
                                engine.scene,
                                &mut self.selected_node,
                            );
                        }
                    }
                    self.selected_nodes.clear();
                }
            });
        }

        // Top Menu Bar
        egui::Panel::top("editor_menu_bar").show_inside(ui, |ui| {
            egui::MenuBar::new().ui(ui, |ui| {
                ui.menu_button("File", |ui| {
                    if ui.button("Project Hub...").clicked() {
                        self.show_project_hub = true;
                        ui.close();
                    }
                    if ui.button("New Project...").clicked() {
                        self.show_project_hub = true;
                        ui.close();
                    }
                    if ui.button("Open Project (.fproj)...").clicked() {
                        if let Some(p) = rfd::FileDialog::new()
                            .add_filter("FEngine Project", &["fproj"])
                            .pick_file()
                        {
                            self.open_project(p, engine.scene, engine.script);
                        }
                        ui.close();
                    }
                    if let Some(proj) = &self.active_project {
                        if ui.button("Save Project & Scene").clicked() {
                            match serde_json::to_string_pretty(&proj.manifest) {
                                Ok(json) => {
                                    if let Err(error) = path_safety::write_project_regular_file(
                                        &proj.root_dir,
                                        &proj.fproj_path,
                                        json.as_bytes(),
                                    ) {
                                        log::error!("Failed to save project manifest: {error}");
                                    }
                                }
                                Err(error) => {
                                    log::error!("Failed to serialize project manifest: {error}")
                                }
                            }
                            self.save_scene(engine.scene, false);
                            ui.close();
                        }
                    }
                    if ui
                        .button("🚀 Export Game (Win / Android / iOS)...")
                        .clicked()
                    {
                        self.export_dialog.open = true;
                        ui.close();
                    }
                    ui.separator();
                    if ui.button("New Scene").clicked() {
                        *engine.scene = SceneWorld::new();
                        Self::setup_starter_scene(engine.scene, &mut self.selected_node);
                        self.current_scene_path = None;
                        self.commands.clear();
                        ui.close();
                    }
                    if ui.button("Open Scene...").clicked() {
                        let mut dlg = rfd::FileDialog::new()
                            .add_filter("FEngine Scene", &["fscene.json", "json"]);
                        if let Some(proj) = &self.active_project {
                            dlg = dlg.set_directory(proj.root_dir.join("scenes"));
                        }
                        if let Some(p) = dlg.pick_file() {
                            if let Some(safe_path) =
                                path_safety::safe_project_abs_path(self.vfs.project_root(), &p)
                            {
                                self.open_scene(safe_path, engine.scene);
                            } else {
                                log::error!("Refusing to open a scene outside the active project");
                            }
                        }
                        ui.close();
                    }
                    if ui.button("Save Scene (Ctrl+S)").clicked() {
                        self.save_scene(engine.scene, false);
                        ui.close();
                    }
                    if ui.button("Save Scene As...").clicked() {
                        self.save_scene(engine.scene, true);
                        ui.close();
                    }
                });

                ui.menu_button("Create", |ui| {
                    let parent = self.selected_node.unwrap_or(engine.scene.root);
                    if ui.button("Empty Node").clicked() {
                        self.commands.push_and_execute(
                            EditorCommand::CreateNode {
                                created: None,
                                parent,
                                template: Node::empty("EmptyNode", Some(parent)),
                            },
                            engine.scene,
                            &mut self.selected_node,
                        );
                        ui.close();
                    }
                    if ui.button("Cube").clicked() {
                        let mut t = Node::empty("Cube", Some(parent));
                        t.mesh_renderer = Some(MeshRendererComponent {
                            mesh: MeshKind::Cube,
                            material: MaterialData::default(),
                            morph_weights: Vec::new(),
                        });
                        self.commands.push_and_execute(
                            EditorCommand::CreateNode {
                                created: None,
                                parent,
                                template: t,
                            },
                            engine.scene,
                            &mut self.selected_node,
                        );
                        ui.close();
                    }
                    if ui.button("Sphere").clicked() {
                        let mut t = Node::empty("Sphere", Some(parent));
                        t.mesh_renderer = Some(MeshRendererComponent {
                            mesh: MeshKind::Sphere,
                            material: MaterialData::default(),
                            morph_weights: Vec::new(),
                        });
                        self.commands.push_and_execute(
                            EditorCommand::CreateNode {
                                created: None,
                                parent,
                                template: t,
                            },
                            engine.scene,
                            &mut self.selected_node,
                        );
                        ui.close();
                    }
                    if ui.button("Plane").clicked() {
                        let mut t = Node::empty("Plane", Some(parent));
                        t.mesh_renderer = Some(MeshRendererComponent {
                            mesh: MeshKind::Plane,
                            material: MaterialData::default(),
                            morph_weights: Vec::new(),
                        });
                        self.commands.push_and_execute(
                            EditorCommand::CreateNode {
                                created: None,
                                parent,
                                template: t,
                            },
                            engine.scene,
                            &mut self.selected_node,
                        );
                        ui.close();
                    }
                    if ui.button("Point Light").clicked() {
                        let mut t = Node::empty("PointLight", Some(parent));
                        t.light = Some(LightComponent::default());
                        self.commands.push_and_execute(
                            EditorCommand::CreateNode {
                                created: None,
                                parent,
                                template: t,
                            },
                            engine.scene,
                            &mut self.selected_node,
                        );
                        ui.close();
                    }
                    ui.separator();
                    if ui.button("Import glTF / GLB...").clicked() {
                        if let Some(p) = rfd::FileDialog::new()
                            .add_filter("glTF 3D", &["gltf", "glb"])
                            .pick_file()
                        {
                            match gltf_safety::preflight_gltf_editor_model(
                                &p,
                                self.vfs.project_root(),
                            ) {
                                Ok(()) => {
                                    match gltf_safety::resolve_editor_model_path(
                                        &p,
                                        self.vfs.project_root(),
                                    ) {
                                        Ok(resolved_path) => {
                                            if !resolved_path.starts_with(self.vfs.project_root()) {
                                                self.trusted_external_models
                                                    .insert(resolved_path.clone());
                                            }
                                            match engine.scene.import_gltf_hierarchy(&resolved_path)
                                            {
                                                Ok(ids) => {
                                                    log::info!("Imported {} glTF nodes", ids.len());
                                                    if let Some(&first) = ids.first() {
                                                        self.selected_node = Some(first);
                                                    }
                                                }
                                                Err(err) => {
                                                    log::error!("Import glTF failed: {err}")
                                                }
                                            }
                                        }
                                        Err(error) => log::error!("glTF import rejected: {error}"),
                                    }
                                }
                                Err(error) => log::error!("glTF import rejected: {error}"),
                            }
                        }
                        ui.close();
                    }
                });

                ui.menu_button("View", |ui| {
                    if ui.button("Reset Dock Layout").clicked() {
                        self.dock_state = default_dock_state();
                        ui.close();
                    }
                });

                let hot_reload_status = self.hot_reload_status();
                let hot_reload_color = match hot_reload_status {
                    HotReloadStatus::Active => Color32::from_rgb(120, 220, 150),
                    HotReloadStatus::Disabled => ui.visuals().text_color(),
                    HotReloadStatus::Unavailable => Color32::from_rgb(240, 170, 90),
                };
                if ui
                    .button(RichText::new(hot_reload_status.label()).color(hot_reload_color))
                    .on_hover_text(self.hot_reload_tooltip())
                    .clicked()
                {
                    self.toggle_hot_reload();
                }

                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if ui.button("Project Hub").clicked() {
                        self.show_project_hub = true;
                    }
                    if let Some(proj) = &self.active_project {
                        ui.label(
                            RichText::new(format!(
                                "Project: {} ({})",
                                proj.manifest.name,
                                proj.root_dir.display()
                            ))
                            .color(Color32::from_rgb(130, 210, 150)),
                        );
                    } else {
                        ui.label(
                            RichText::new("No Project Open (Sandbox)")
                                .color(Color32::from_rgb(220, 180, 100)),
                        );
                    }
                });
            });
        });

        if self.show_project_hub {
            let mut open = self.show_project_hub;
            egui::Window::new("FEngine Project Hub (.fproj)")
                .open(&mut open)
                .collapsible(false)
                .resizable(false)
                .anchor(egui::Align2::CENTER_CENTER, [0.0, 0.0])
                .default_width(480.0)
                .show(&ctx, |ui| {
                    ui.heading("Create New Game Project");
                    ui.horizontal(|ui| {
                        ui.label("Project Name:");
                        ui.text_edit_singleline(&mut self.new_project_name);
                    });
                    ui.horizontal(|ui| {
                        ui.label("Parent Folder:");
                        ui.monospace(self.new_project_parent.display().to_string());
                        if ui.button("Browse...").clicked() {
                            if let Some(dir) = rfd::FileDialog::new().pick_folder() {
                                self.new_project_parent = dir;
                            }
                        }
                    });
                    ui.label(
                        RichText::new(format!(
                            "Creates: {}\\project.fproj + scenes/ + assets/ + scripts/",
                            self.new_project_parent
                                .join(self.new_project_name.trim())
                                .display()
                        ))
                        .small()
                        .color(Color32::GRAY),
                    );
                    if ui.button("✨ Create & Open Project").clicked() {
                        let parent = self.new_project_parent.clone();
                        let name = self.new_project_name.clone();
                        self.create_and_open_project(&parent, &name, engine.scene, engine.script);
                    }

                    ui.separator();
                    ui.heading("Open Existing Project");
                    ui.horizontal(|ui| {
                        if ui.button("📂 Open project.fproj...").clicked() {
                            if let Some(p) = rfd::FileDialog::new()
                                .add_filter("FEngine Project", &["fproj"])
                                .pick_file()
                            {
                                self.open_project(p, engine.scene, engine.script);
                            }
                        }
                        if let Some(recent) = self.recent_project.clone() {
                            if ui
                                .button(format!(
                                    "🕒 Recent: {}",
                                    recent
                                        .parent()
                                        .and_then(|p| p.file_name())
                                        .and_then(|n| n.to_str())
                                        .unwrap_or("project.fproj")
                                ))
                                .clicked()
                            {
                                self.open_project(recent, engine.scene, engine.script);
                            }
                        }
                    });
                });
            if self.show_project_hub {
                self.show_project_hub = open;
            }
        }

        let (proj_name, proj_root, has_project) = match &self.active_project {
            Some(p) => (p.manifest.name.as_str(), p.root_dir.as_path(), true),
            None => ("SandboxGame", self.vfs.project_root(), false),
        };
        // Always export the scene as it currently looks in the editor,
        // not just when no project is open: with a project open, the
        // in-memory scene may contain unsaved edits (or the user may
        // have "Save As"-ed a different scene than the project's
        // default one), and shipping the stale file from disk was a
        // classic "exported game is empty/outdated" bug.
        let live_scene_json = if self.export_dialog.open {
            match scene_io::serialize_scene(engine.scene) {
                Ok(json) => Some(Ok(json)),
                Err(err) => {
                    log::error!("Could not serialize the current scene for export: {err}");
                    Some(Err(err))
                }
            }
        } else {
            None
        };
        show_export_dialog(
            &ctx,
            &mut self.export_dialog,
            proj_name,
            proj_root,
            has_project,
            live_scene_json.as_ref().map(|result| match result {
                Ok(json) => Ok(json.as_str()),
                Err(error) => Err(error.as_str()),
            }),
        );

        // Main DockArea
        egui::CentralPanel::default()
            .frame(egui::Frame::NONE)
            .show_inside(ui, |ui| {
                let style = Style::from_egui(ctx.global_style().as_ref());
                let mut dock_state =
                    std::mem::replace(&mut self.dock_state, DockState::new(vec![]));
                let mut viewer = EditorTabViewer {
                    editor: self,
                    engine,
                };
                DockArea::new(&mut dock_state)
                    .style(style)
                    .show_inside(ui, &mut viewer);
                self.dock_state = dock_state;
            });
    }
}

fn main() {
    init_engine_logger();
    let project_root = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));

    let config = EngineConfig {
        title: "FEngine Scene Editor".to_string(),
        width: 1280,
        height: 760,
        clear_color: [0.07, 0.08, 0.10, 1.0],
        script_path: None,
        run_scripts_on_start: false,
        icon_png: Some(include_bytes!("../../../assets/icon.png")),
    };

    fengine_core::run(config, FEngineEditor::new(project_root));
}
