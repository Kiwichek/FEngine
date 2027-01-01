use std::path::PathBuf;

use egui::{Color32, RichText, Ui};
use fengine_audio::AudioEngine;
use fengine_core::{clear_engine_logs, snapshot_engine_logs};
use fengine_math::Transform;
use fengine_scene::{
    LightComponent, LightKind, MaterialData, MeshKind, MeshRendererComponent, Node, NodeId,
    PhysicsBodyType, PhysicsComponent, RaycastSensorComponent, SceneWorld, ScriptComponent,
    SkeletonComponent, StateExtractorComponent,
};
use fengine_vfs::{AssetEntry, AssetKind, VfsManager};

use crate::commands::{CommandStack, EditorCommand};

/// State for the World Viewer panel.
#[derive(Default)]
pub struct WorldViewerState {
    pub search: String,
    pub last_clicked: Option<NodeId>,
    pub visible_order: Vec<NodeId>,
}

pub fn show_world_viewer(
    ui: &mut Ui,
    state: &mut WorldViewerState,
    world: &mut SceneWorld,
    selected: &mut Option<NodeId>,
    selected_nodes: &mut Vec<NodeId>,
    commands: &mut CommandStack,
) {
    ui.horizontal(|ui| {
        ui.label("Search:");
        ui.text_edit_singleline(&mut state.search);
        if !state.search.is_empty() && ui.button("x").clicked() {
            state.search.clear();
        }
    });
    if selected_nodes.len() > 1 {
        ui.label(
            RichText::new(format!("Selected: {} nodes", selected_nodes.len()))
                .small()
                .color(Color32::from_rgb(255, 190, 90)),
        );
    }
    ui.separator();

    let prev_order = state.visible_order.clone();
    state.visible_order.clear();

    egui::ScrollArea::vertical().show(ui, |ui| {
        let root = world.root;
        draw_node_tree(
            ui,
            root,
            &state.search.to_lowercase(),
            world,
            selected,
            selected_nodes,
            &mut state.last_clicked,
            &mut state.visible_order,
            &prev_order,
            commands,
        );
    });
}

#[allow(clippy::too_many_arguments)]
fn draw_node_tree(
    ui: &mut Ui,
    node_id: NodeId,
    filter: &str,
    world: &mut SceneWorld,
    selected: &mut Option<NodeId>,
    selected_nodes: &mut Vec<NodeId>,
    last_clicked: &mut Option<NodeId>,
    visible_order: &mut Vec<NodeId>,
    prev_order: &[NodeId],
    commands: &mut CommandStack,
) {
    let Some(node) = world.nodes.get(node_id).cloned() else {
        return;
    };

    let matches_filter = filter.is_empty() || node.name.to_lowercase().contains(filter);
    let icon = if node_id == world.root {
        "🌐"
    } else if node.light.is_some() {
        "💡"
    } else if node.mesh_renderer.is_some() {
        "📦"
    } else {
        "📁"
    };

    let is_selected = *selected == Some(node_id) || selected_nodes.contains(&node_id);
    let label_text = format!("{icon} {}", node.name);

    if node.children.is_empty() {
        if matches_filter {
            visible_order.push(node_id);
            let resp = ui.selectable_label(is_selected, label_text);
            if resp.clicked() {
                apply_node_click(
                    ui,
                    node_id,
                    world.root,
                    selected,
                    selected_nodes,
                    last_clicked,
                    prev_order,
                );
            }
            node_context_menu(&resp, node_id, world, selected, selected_nodes, commands);
        }
    } else {
        visible_order.push(node_id);
        let header = egui::CollapsingHeader::new(RichText::new(label_text).color(if is_selected {
            Color32::from_rgb(255, 190, 90)
        } else {
            ui.visuals().text_color()
        }))
        .id_salt(node_id)
        .default_open(true)
        .show(ui, |ui| {
            for child in node.children {
                draw_node_tree(
                    ui,
                    child,
                    filter,
                    world,
                    selected,
                    selected_nodes,
                    last_clicked,
                    visible_order,
                    prev_order,
                    commands,
                );
            }
        });
        if header.header_response.clicked() {
            apply_node_click(
                ui,
                node_id,
                world.root,
                selected,
                selected_nodes,
                last_clicked,
                prev_order,
            );
        }
        node_context_menu(
            &header.header_response,
            node_id,
            world,
            selected,
            selected_nodes,
            commands,
        );
    }
}

fn apply_node_click(
    ui: &Ui,
    node_id: NodeId,
    root: NodeId,
    selected: &mut Option<NodeId>,
    selected_nodes: &mut Vec<NodeId>,
    last_clicked: &mut Option<NodeId>,
    prev_order: &[NodeId],
) {
    let ctrl = ui.input(|i| i.modifiers.ctrl || i.modifiers.command);
    let shift = ui.input(|i| i.modifiers.shift);
    if shift {
        if let Some(anchor) = *last_clicked {
            let a = prev_order.iter().position(|&id| id == anchor);
            let b = prev_order.iter().position(|&id| id == node_id);
            if let (Some(ia), Some(ib)) = (a, b) {
                let (lo, hi) = if ia <= ib { (ia, ib) } else { (ib, ia) };
                if !ctrl {
                    selected_nodes.clear();
                }
                for &id in &prev_order[lo..=hi] {
                    if id != root && !selected_nodes.contains(&id) {
                        selected_nodes.push(id);
                    }
                }
                *selected = Some(node_id);
                return;
            }
        }
        *selected_nodes = vec![node_id];
        *selected = Some(node_id);
        *last_clicked = Some(node_id);
    } else if ctrl {
        if let Some(pos) = selected_nodes.iter().position(|&id| id == node_id) {
            selected_nodes.remove(pos);
            if *selected == Some(node_id) {
                *selected = selected_nodes.first().copied();
            }
        } else {
            selected_nodes.push(node_id);
            *selected = Some(node_id);
        }
        *last_clicked = Some(node_id);
    } else {
        *selected_nodes = vec![node_id];
        *selected = Some(node_id);
        *last_clicked = Some(node_id);
    }
}

fn node_context_menu(
    resp: &egui::Response,
    node_id: NodeId,
    world: &mut SceneWorld,
    selected: &mut Option<NodeId>,
    selected_nodes: &mut Vec<NodeId>,
    commands: &mut CommandStack,
) {
    resp.context_menu(|ui| {
        if ui.button("Add Empty Child").clicked() {
            commands.push_and_execute(
                EditorCommand::CreateNode {
                    created: None,
                    parent: node_id,
                    template: Node::empty("EmptyNode", Some(node_id)),
                },
                world,
                selected,
            );
            ui.close();
        }
        if ui.button("Add Child Cube").clicked() {
            let mut template = Node::empty("Cube", Some(node_id));
            template.mesh_renderer = Some(MeshRendererComponent {
                mesh: MeshKind::Cube,
                material: MaterialData::default(),
                morph_weights: Vec::new(),
            });
            commands.push_and_execute(
                EditorCommand::CreateNode {
                    created: None,
                    parent: node_id,
                    template,
                },
                world,
                selected,
            );
            ui.close();
        }
        if ui.button("Add Child Sphere").clicked() {
            let mut template = Node::empty("Sphere", Some(node_id));
            template.mesh_renderer = Some(MeshRendererComponent {
                mesh: MeshKind::Sphere,
                material: MaterialData::default(),
                morph_weights: Vec::new(),
            });
            commands.push_and_execute(
                EditorCommand::CreateNode {
                    created: None,
                    parent: node_id,
                    template,
                },
                world,
                selected,
            );
            ui.close();
        }
        if node_id != world.root {
            ui.separator();
            let del_count = if selected_nodes.contains(&node_id) && selected_nodes.len() > 1 {
                selected_nodes.len()
            } else {
                1
            };
            let del_label = if del_count > 1 {
                format!("Delete Selected ({del_count})")
            } else {
                "Delete Node".to_string()
            };
            if ui
                .button(RichText::new(del_label).color(Color32::LIGHT_RED))
                .clicked()
            {
                let to_delete: Vec<NodeId> = if del_count > 1 {
                    selected_nodes.clone()
                } else {
                    vec![node_id]
                };
                for id in to_delete {
                    if id != world.root {
                        commands.push_and_execute(
                            EditorCommand::DeleteNode {
                                target: id,
                                backup: None,
                            },
                            world,
                            selected,
                        );
                    }
                }
                selected_nodes.clear();
                ui.close();
            }
        }
    });
}

/// State for coalescing DragValue edits into a single Undo command.
#[derive(Default)]
pub struct InspectorState {
    transform_drag_start: Option<(NodeId, Transform)>,
}

pub fn show_inspector(
    ui: &mut Ui,
    state: &mut InspectorState,
    world: &mut SceneWorld,
    selected: &mut Option<NodeId>,
    commands: &mut CommandStack,
) {
    let Some(node_id) = *selected else {
        ui.centered_and_justified(|ui| {
            ui.label("Select a node in World Viewer or 3D Viewport.");
        });
        return;
    };

    let Some(mut node) = world.nodes.get(node_id).cloned() else {
        *selected = None;
        return;
    };

    egui::ScrollArea::vertical().show(ui, |ui| {
        ui.horizontal(|ui| {
            let mut enabled = node.enabled;
            if ui.checkbox(&mut enabled, "").changed() {
                commands.push_and_execute(
                    EditorCommand::SetEnabled {
                        node: node_id,
                        old: node.enabled,
                        new: enabled,
                    },
                    world,
                    selected,
                );
            }
            let mut name_buf = node.name.clone();
            let resp = ui.text_edit_singleline(&mut name_buf);
            if resp.changed() {
                if let Some(n) = world.nodes.get_mut(node_id) {
                    n.name = name_buf.clone();
                }
            }
            if resp.lost_focus() && name_buf != node.name {
                commands.push_and_execute(
                    EditorCommand::RenameNode {
                        node: node_id,
                        old: node.name.clone(),
                        new: name_buf,
                    },
                    world,
                    selected,
                );
            }
        });

        ui.separator();
        ui.collapsing("Transform", |ui| {
            let old_tf = node.transform;
            let mut tf = old_tf;
            let mut any_changed = false;
            let mut any_drag_started = false;
            let mut any_drag_stopped = false;

            egui::Grid::new("tf_grid").num_columns(4).show(ui, |ui| {
                ui.label("Position");
                for val in [
                    &mut tf.translation.x,
                    &mut tf.translation.y,
                    &mut tf.translation.z,
                ] {
                    let r = ui.add(egui::DragValue::new(val).speed(0.05));
                    any_changed |= r.changed();
                    any_drag_started |= r.drag_started();
                    any_drag_stopped |= r.drag_stopped();
                }
                ui.end_row();

                let mut euler = tf.euler_degrees();
                ui.label("Rotation");
                let mut rot_changed = false;
                for val in [&mut euler.x, &mut euler.y, &mut euler.z] {
                    let r = ui.add(egui::DragValue::new(val).speed(0.5).suffix("°"));
                    rot_changed |= r.changed();
                    any_drag_started |= r.drag_started();
                    any_drag_stopped |= r.drag_stopped();
                }
                if rot_changed {
                    tf.set_euler_degrees(euler);
                    any_changed = true;
                }
                ui.end_row();

                ui.label("Scale");
                for val in [&mut tf.scale.x, &mut tf.scale.y, &mut tf.scale.z] {
                    let r = ui.add(egui::DragValue::new(val).speed(0.02));
                    any_changed |= r.changed();
                    any_drag_started |= r.drag_started();
                    any_drag_stopped |= r.drag_stopped();
                }
                ui.end_row();
            });

            if any_drag_started {
                state.transform_drag_start = Some((node_id, old_tf));
            }
            if any_changed {
                if let Some(n) = world.nodes.get_mut(node_id) {
                    n.transform = tf;
                }
                world.rebuild_physics();
            }
            if any_drag_stopped {
                if let Some((start_id, start_tf)) = state.transform_drag_start.take() {
                    if start_id == node_id && start_tf != tf {
                        commands.push_and_execute(
                            EditorCommand::SetTransform {
                                node: node_id,
                                label: "Edit Transform",
                                old: start_tf,
                                new: tf,
                            },
                            world,
                            selected,
                        );
                    }
                }
            }
        });

        // MeshRenderer Component
        if let Some(mr) = node.mesh_renderer.take() {
            let mut edited = mr.clone();
            let mut remove = false;
            ui.collapsing("Mesh Renderer", |ui| {
                ui.horizontal(|ui| {
                    ui.label("Mesh:");
                    egui::ComboBox::from_id_salt("mesh_kind_cb")
                        .selected_text(format!("{:?}", edited.mesh))
                        .show_ui(ui, |ui| {
                            ui.selectable_value(&mut edited.mesh, MeshKind::Cube, "Cube");
                            ui.selectable_value(&mut edited.mesh, MeshKind::Sphere, "Sphere");
                            ui.selectable_value(&mut edited.mesh, MeshKind::Plane, "Plane");
                        });
                });
                ui.horizontal(|ui| {
                    ui.label("Base Color:");
                    ui.color_edit_button_rgba_unmultiplied(&mut edited.material.base_color);
                });
                ui.add(
                    egui::Slider::new(&mut edited.material.metallic, 0.0..=1.0).text("Metallic"),
                );
                ui.add(
                    egui::Slider::new(&mut edited.material.roughness, 0.05..=1.0).text("Roughness"),
                );
                if !edited.morph_weights.is_empty() {
                    ui.label("Morph Targets:");
                    for (i, weight) in edited.morph_weights.iter_mut().enumerate() {
                        ui.add(
                            egui::Slider::new(weight, 0.0..=1.0).text(format!("Target {i}")),
                        );
                    }
                }
                if ui.button("Remove MeshRenderer").clicked() {
                    remove = true;
                }
            });
            if remove {
                commands.push_and_execute(
                    EditorCommand::SetMeshRenderer {
                        node: node_id,
                        old: Some(mr),
                        new: None,
                    },
                    world,
                    selected,
                );
            } else if edited != mr {
                if let Some(n) = world.nodes.get_mut(node_id) {
                    n.mesh_renderer = Some(edited);
                }
            }
        }

        // Light Component
        if let Some(light) = node.light.take() {
            let mut edited = light.clone();
            let mut remove = false;
            ui.collapsing("Light", |ui| {
                ui.horizontal(|ui| {
                    ui.label("Color:");
                    ui.color_edit_button_rgb(&mut edited.color);
                });
                ui.add(
                    egui::DragValue::new(&mut edited.intensity)
                        .speed(0.05)
                        .prefix("Intensity: "),
                );
                if let LightKind::Point { ref mut range } = edited.kind {
                    ui.add(egui::DragValue::new(range).speed(0.1).prefix("Range: "));
                }
                if ui.button("Remove Light").clicked() {
                    remove = true;
                }
            });
            if remove {
                commands.push_and_execute(
                    EditorCommand::SetLight {
                        node: node_id,
                        old: Some(light),
                        new: None,
                    },
                    world,
                    selected,
                );
            } else if edited != light {
                if let Some(n) = world.nodes.get_mut(node_id) {
                    n.light = Some(edited);
                }
            }
        }

        // Physics Component
        if let Some(phys) = node.physics.take() {
            let mut edited = phys.clone();
            let mut remove = false;
            ui.collapsing("Physics (Rapier3D)", |ui| {
                ui.horizontal(|ui| {
                    ui.label("Body Type:");
                    egui::ComboBox::from_id_salt("phys_type_cb")
                        .selected_text(format!("{:?}", edited.body_type))
                        .show_ui(ui, |ui| {
                            ui.selectable_value(
                                &mut edited.body_type,
                                PhysicsBodyType::Dynamic,
                                "Dynamic",
                            );
                            ui.selectable_value(
                                &mut edited.body_type,
                                PhysicsBodyType::Static,
                                "Static",
                            );
                            ui.selectable_value(
                                &mut edited.body_type,
                                PhysicsBodyType::Kinematic,
                                "Kinematic",
                            );
                        });
                });
                ui.add(egui::Slider::new(&mut edited.restitution, 0.0..=1.0).text("Restitution"));
                ui.add(egui::Slider::new(&mut edited.friction, 0.0..=2.0).text("Friction"));
                ui.horizontal(|ui| {
                    ui.label("Init Vel:");
                    ui.add(
                        egui::DragValue::new(&mut edited.initial_velocity.x)
                            .speed(0.1)
                            .prefix("X:"),
                    );
                    ui.add(
                        egui::DragValue::new(&mut edited.initial_velocity.y)
                            .speed(0.1)
                            .prefix("Y:"),
                    );
                    ui.add(
                        egui::DragValue::new(&mut edited.initial_velocity.z)
                            .speed(0.1)
                            .prefix("Z:"),
                    );
                });
                if ui.button("Remove Physics").clicked() {
                    remove = true;
                }
            });
            if remove {
                commands.push_and_execute(
                    EditorCommand::SetPhysics {
                        node: node_id,
                        old: Some(phys),
                        new: None,
                    },
                    world,
                    selected,
                );
            } else if edited != phys {
                commands.push_and_execute(
                    EditorCommand::SetPhysics {
                        node: node_id,
                        old: Some(phys),
                        new: Some(edited),
                    },
                    world,
                    selected,
                );
            }
        }

        // Script Component
        if let Some(scr) = node.script.take() {
            let mut edited = scr.clone();
            let mut remove = false;
            ui.collapsing("Luau Script", |ui| {
                ui.horizontal(|ui| {
                    ui.label("Path:");
                    ui.text_edit_singleline(&mut edited.path);
                    if ui.button("...").clicked() {
                        if let Some(p) = rfd::FileDialog::new()
                            .add_filter("Luau", &["luau", "lua"])
                            .pick_file()
                        {
                            edited.path = p.to_string_lossy().to_string();
                        }
                    }
                });
                if ui.button("Remove Script").clicked() {
                    remove = true;
                }
            });
            if remove {
                commands.push_and_execute(
                    EditorCommand::SetScript {
                        node: node_id,
                        old: Some(scr),
                        new: None,
                    },
                    world,
                    selected,
                );
            } else if edited != scr {
                if let Some(n) = world.nodes.get_mut(node_id) {
                    n.script = Some(edited);
                }
            }
        }

        // Skeleton Component (ozz skeletal animation)
        if let Some(skeleton) = node.skeleton.take() {
            let mut edited = skeleton.clone();
            let mut remove = false;
            ui.collapsing("Skeleton (ozz)", |ui| {
                ui.horizontal(|ui| {
                    ui.label("Skeleton:");
                    ui.text_edit_singleline(&mut edited.skeleton_path);
                    if ui.button("...").clicked() {
                        if let Some(p) = rfd::FileDialog::new()
                            .add_filter("ozz", &["ozz"])
                            .pick_file()
                        {
                            edited.skeleton_path = p.to_string_lossy().to_string();
                        }
                    }
                });
                ui.horizontal(|ui| {
                    ui.label("Animation:");
                    let mut animation_path = edited.animation_path.clone().unwrap_or_default();
                    if ui.text_edit_singleline(&mut animation_path).changed() {
                        edited.animation_path = if animation_path.trim().is_empty() {
                            None
                        } else {
                            Some(animation_path)
                        };
                    }
                    if ui.button("...").clicked() {
                        if let Some(p) = rfd::FileDialog::new()
                            .add_filter("ozz", &["ozz"])
                            .pick_file()
                        {
                            edited.animation_path = Some(p.to_string_lossy().to_string());
                        }
                    }
                    if ui.button("Clear").clicked() {
                        edited.animation_path = None;
                    }
                });
                ui.horizontal(|ui| {
                    ui.label("Morph Clip:");
                    let mut morph_path = edited.morph_animation_path.clone().unwrap_or_default();
                    if ui.text_edit_singleline(&mut morph_path).changed() {
                        edited.morph_animation_path = if morph_path.trim().is_empty() {
                            None
                        } else {
                            Some(morph_path)
                        };
                    }
                    if ui.button("...").clicked() {
                        if let Some(p) = rfd::FileDialog::new()
                            .add_filter("morph clip", &["json"])
                            .pick_file()
                        {
                            edited.morph_animation_path = Some(p.to_string_lossy().to_string());
                        }
                    }
                    if ui.button("Clear").clicked() {
                        edited.morph_animation_path = None;
                    }
                });
                ui.add(
                    egui::DragValue::new(&mut edited.playback_speed)
                        .speed(0.05)
                        .prefix("Playback Speed: "),
                );
                ui.checkbox(&mut edited.looping, "Looping");
                ui.checkbox(&mut edited.playing, "Playing");
                ui.add(
                    egui::DragValue::new(&mut edited.start_time)
                        .speed(0.05)
                        .prefix("Start Time: "),
                );
                ui.label(
                    RichText::new(
                        "Paths reference .ozz resources exported with the official ozz tools.",
                    )
                    .small()
                    .weak(),
                );
                if ui.button("Remove Skeleton").clicked() {
                    remove = true;
                }
            });
            if remove {
                commands.push_and_execute(
                    EditorCommand::SetSkeleton {
                        node: node_id,
                        old: Some(skeleton),
                        new: None,
                    },
                    world,
                    selected,
                );
            } else if edited != skeleton {
                commands.push_and_execute(
                    EditorCommand::SetSkeleton {
                        node: node_id,
                        old: Some(skeleton),
                        new: Some(edited),
                    },
                    world,
                    selected,
                );
            }
        }

        // Raycast Sensor Component (AI "whiskers" / 2D lidar)
        if let Some(sensor) = node.raycast_sensor.take() {
            let mut edited = sensor.clone();
            let mut remove = false;
            ui.collapsing("Raycast Sensor (Lidar)", |ui| {
                ui.add(
                    egui::Slider::new(
                        &mut edited.ray_count,
                        1..=fengine_scene::sensors::MAX_RAYCAST_SENSOR_RAYS,
                    )
                    .text("Rays")
                    .integer(),
                );
                ui.add(egui::Slider::new(&mut edited.fov_degrees, 0.0..=360.0).text("FOV°"));
                ui.add(
                    egui::Slider::new(&mut edited.max_distance, 0.1..=200.0).text("Max Distance"),
                );
                ui.horizontal(|ui| {
                    ui.label("Yaw°:");
                    ui.add(egui::DragValue::new(&mut edited.yaw_degrees).speed(1.0));
                    ui.label("Pitch°:");
                    ui.add(egui::DragValue::new(&mut edited.pitch_degrees).speed(1.0));
                });
                ui.horizontal(|ui| {
                    ui.label("Origin Offset:");
                    for (label, value) in [
                        ("X", &mut edited.origin_offset.x),
                        ("Y", &mut edited.origin_offset.y),
                        ("Z", &mut edited.origin_offset.z),
                    ] {
                        ui.add(
                            egui::DragValue::new(value)
                                .speed(0.05)
                                .prefix(format!("{label}:")),
                        );
                    }
                });
                ui.label(
                    RichText::new(
                        "Forward = local -Z. Rays hit Rapier colliders; the node's own rigid body is ignored.",
                    )
                    .small()
                    .weak(),
                );
                if ui.button("Remove Raycast Sensor").clicked() {
                    remove = true;
                }
            });
            if remove {
                commands.push_and_execute(
                    EditorCommand::SetRaycastSensor {
                        node: node_id,
                        old: Some(sensor),
                        new: None,
                    },
                    world,
                    selected,
                );
            } else if edited != sensor {
                if let Some(n) = world.nodes.get_mut(node_id) {
                    n.raycast_sensor = Some(edited);
                }
            }
        }

        // State Extractor Component (AI observation vector)
        if let Some(extractor) = node.state_extractor.take() {
            let mut edited = extractor.clone();
            let mut remove = false;
            ui.collapsing("State Extractor (Observation)", |ui| {
                ui.checkbox(&mut edited.position, "Position (3)");
                ui.checkbox(&mut edited.rotation, "Rotation quaternion (4)");
                ui.checkbox(&mut edited.linear_velocity, "Linear velocity (3)");
                ui.checkbox(&mut edited.angular_velocity, "Angular velocity (3)");
                let target_label = match edited.target.and_then(|id| world.nodes.get(id)) {
                    Some(target) => format!("Target: {}", target.name),
                    None => "Target: none".to_string(),
                };
                egui::ComboBox::from_id_salt("state_extractor_target_cb")
                    .selected_text(target_label)
                    .show_ui(ui, |ui| {
                        if ui
                            .selectable_label(edited.target.is_none(), "None")
                            .clicked()
                        {
                            edited.target = None;
                        }
                        let ids: Vec<NodeId> = world.nodes.keys().collect();
                        for id in ids {
                            if id == node_id {
                                continue;
                            }
                            let Some(candidate) = world.nodes.get(id) else {
                                continue;
                            };
                            if ui
                                .selectable_label(
                                    edited.target == Some(id),
                                    format!("{}##{id:?}", candidate.name),
                                )
                                .clicked()
                            {
                                edited.target = Some(id);
                            }
                        }
                    });
                ui.label(
                    RichText::new(
                        "Target adds relative vector (3) + distance (1); a missing target adds four zeros.",
                    )
                    .small()
                    .weak(),
                );
                if ui.button("Remove State Extractor").clicked() {
                    remove = true;
                }
            });
            if remove {
                commands.push_and_execute(
                    EditorCommand::SetStateExtractor {
                        node: node_id,
                        old: Some(extractor),
                        new: None,
                    },
                    world,
                    selected,
                );
            } else if edited != extractor {
                if let Some(n) = world.nodes.get_mut(node_id) {
                    n.state_extractor = Some(edited);
                }
            }
        }

        // Live preview of the combined observation vector for this node.
        let preview = world.observation(node_id);
        if !preview.is_empty() {
            ui.collapsing("Observation Preview", |ui| {
                ui.label(format!(
                    "{} values: state extractor, then raycast distances",
                    preview.len()
                ));
                let text = preview
                    .iter()
                    .map(|value| format!("{value:.3}"))
                    .collect::<Vec<_>>()
                    .join(", ");
                egui::ScrollArea::horizontal().show(ui, |ui| {
                    ui.monospace(format!("[{text}]"));
                });
            });
        }

        ui.separator();
        ui.menu_button("+ Add Component", |ui| {
            if world
                .nodes
                .get(node_id)
                .is_some_and(|n| n.mesh_renderer.is_none())
                && ui.button("Mesh Renderer (Cube)").clicked()
            {
                commands.push_and_execute(
                    EditorCommand::SetMeshRenderer {
                        node: node_id,
                        old: None,
                        new: Some(MeshRendererComponent {
                            mesh: MeshKind::Cube,
                            material: MaterialData::default(),
                            morph_weights: Vec::new(),
                        }),
                    },
                    world,
                    selected,
                );
                ui.close();
            }
            if world
                .nodes
                .get(node_id)
                .is_some_and(|n| n.physics.is_none())
                && ui.button("Physics (Rapier3D Box)").clicked()
            {
                commands.push_and_execute(
                    EditorCommand::SetPhysics {
                        node: node_id,
                        old: None,
                        new: Some(PhysicsComponent::default()),
                    },
                    world,
                    selected,
                );
                ui.close();
            }
            if world.nodes.get(node_id).is_some_and(|n| n.light.is_none())
                && ui.button("Point Light").clicked()
            {
                commands.push_and_execute(
                    EditorCommand::SetLight {
                        node: node_id,
                        old: None,
                        new: Some(LightComponent::default()),
                    },
                    world,
                    selected,
                );
                ui.close();
            }
            if world.nodes.get(node_id).is_some_and(|n| n.script.is_none())
                && ui.button("Luau Script").clicked()
            {
                commands.push_and_execute(
                    EditorCommand::SetScript {
                        node: node_id,
                        old: None,
                        new: Some(ScriptComponent {
                            path: String::new(),
                        }),
                    },
                    world,
                    selected,
                );
                ui.close();
            }
            if world
                .nodes
                .get(node_id)
                .is_some_and(|n| n.skeleton.is_none())
                && ui.button("Skeleton (ozz)").clicked()
            {
                commands.push_and_execute(
                    EditorCommand::SetSkeleton {
                        node: node_id,
                        old: None,
                        new: Some(SkeletonComponent::default()),
                    },
                    world,
                    selected,
                );
                ui.close();
            }
            if world
                .nodes
                .get(node_id)
                .is_some_and(|n| n.raycast_sensor.is_none())
                && ui.button("Raycast Sensor (Lidar)").clicked()
            {
                commands.push_and_execute(
                    EditorCommand::SetRaycastSensor {
                        node: node_id,
                        old: None,
                        new: Some(RaycastSensorComponent::default()),
                    },
                    world,
                    selected,
                );
                ui.close();
            }
            if world
                .nodes
                .get(node_id)
                .is_some_and(|n| n.state_extractor.is_none())
                && ui.button("State Extractor (Observation)").clicked()
            {
                commands.push_and_execute(
                    EditorCommand::SetStateExtractor {
                        node: node_id,
                        old: None,
                        new: Some(StateExtractorComponent::default()),
                    },
                    world,
                    selected,
                );
                ui.close();
            }
        });
    });
}

pub struct AssetBrowserState {
    pub current_dir: PathBuf,
    pub entries: Vec<AssetEntry>,
    pub search: String,
    pub needs_refresh: bool,
    pub new_item_name: String,
    pub selected_paths: Vec<PathBuf>,
    pub last_clicked: Option<PathBuf>,
    pub box_select_start: Option<egui::Pos2>,
    pub pending_delete: Vec<AssetEntry>,
}

impl AssetBrowserState {
    pub fn new(root: PathBuf) -> Self {
        Self {
            current_dir: root,
            entries: Vec::new(),
            search: String::new(),
            needs_refresh: true,
            new_item_name: "new_script".to_string(),
            selected_paths: Vec::new(),
            last_clicked: None,
            box_select_start: None,
            pending_delete: Vec::new(),
        }
    }

    pub fn refresh(&mut self, vfs: &VfsManager) {
        self.entries = vfs.scan_directory(&self.current_dir);
        self.selected_paths
            .retain(|p| self.entries.iter().any(|e| &e.abs_path == p));
        self.needs_refresh = false;
    }
}

pub enum AssetAction {
    None,
    ImportGltf(PathBuf),
    OpenScene(PathBuf),
    AttachScript(PathBuf),
    BakeOzz(PathBuf),
}

pub fn show_asset_browser(
    ui: &mut Ui,
    state: &mut AssetBrowserState,
    vfs: &VfsManager,
) -> AssetAction {
    let current_is_safe =
        crate::path_safety::safe_project_abs_path(vfs.project_root(), &state.current_dir)
            .is_some_and(|path| {
                std::fs::symlink_metadata(path)
                    .is_ok_and(|metadata| metadata.is_dir() && !metadata.file_type().is_symlink())
            });
    if !current_is_safe {
        state.selected_paths.clear();
        state.pending_delete.clear();
        if let Some(root) = crate::path_safety::canonical_project_root(vfs.project_root()) {
            state.current_dir = root;
            state.needs_refresh = true;
        } else {
            // Do not refresh through a project root that was replaced by a
            // symlink; WalkDir would otherwise scan the link target.
            state.entries.clear();
            state.needs_refresh = false;
            return AssetAction::None;
        }
    }
    if state.needs_refresh {
        state.refresh(vfs);
    }

    let mut action = AssetAction::None;
    ui.horizontal(|ui| {
        if ui.button("⬆ Up").clicked() && state.current_dir.as_path() != vfs.project_root() {
            if let Some(parent) = state.current_dir.parent() {
                state.current_dir = parent.to_path_buf();
                state.needs_refresh = true;
            }
        }
        if ui.button("🔄 Refresh").clicked() {
            state.needs_refresh = true;
        }
        ui.separator();
        ui.label("Name:");
        ui.add(egui::TextEdit::singleline(&mut state.new_item_name).desired_width(110.0));
        if ui.button("+ Folder").clicked() {
            let name = state.new_item_name.trim();
            match crate::path_safety::create_project_directory(
                vfs.project_root(),
                &state.current_dir,
                name,
            ) {
                Ok(target) => {
                    log::info!("Created folder {}", target.display());
                    state.needs_refresh = true;
                }
                Err(err) => log::error!("Create folder failed: {err}"),
            }
        }
        if ui.button("+ Luau").clicked() {
            let raw = state.new_item_name.trim();
            if crate::path_safety::safe_file_name_component(raw) {
                let file_name = if raw.ends_with(".luau") {
                    raw.to_string()
                } else {
                    format!("{raw}.luau")
                };
                let template = format!(
                    "-- {file_name}\n\nfunction on_init()\n    engine.log(\"{file_name} initialized\")\nend\n\nfunction on_update(dt: number)\nend\n"
                );
                match crate::path_safety::create_project_file(
                    vfs.project_root(),
                    &state.current_dir,
                    &file_name,
                    template.as_bytes(),
                ) {
                    Ok(target) => {
                    log::info!("Created script {}", target.display());
                    state.needs_refresh = true;
                    }
                    Err(err) => log::error!("Create script failed: {err}"),
                }
            } else {
                log::error!("Script name must be a safe single file name");
            }
        }
        if ui.button("+ Scene").clicked() {
            let raw = state.new_item_name.trim();
            if crate::path_safety::safe_file_name_component(raw) {
                let file_name = if raw.ends_with(".fscene.json") || raw.ends_with(".json") {
                    raw.to_string()
                } else {
                    format!("{raw}.fscene.json")
                };
                let empty_scene = SceneWorld::new();
                let result = crate::scene_io::serialize_scene(&empty_scene).and_then(|json| {
                    crate::path_safety::create_project_file(
                        vfs.project_root(),
                        &state.current_dir,
                        &file_name,
                        json.as_bytes(),
                    )
                    .map_err(|error| error.to_string())
                });
                match result {
                    Ok(target) => {
                    log::info!("Created scene {}", target.display());
                    state.needs_refresh = true;
                    }
                    Err(err) => log::error!("Create scene failed: {err}"),
                }
            } else {
                log::error!("Scene name must be a safe single file name");
            }
        }
        ui.separator();
        ui.label("Filter:");
        ui.add(egui::TextEdit::singleline(&mut state.search).desired_width(100.0));
        if !state.selected_paths.is_empty() {
            ui.separator();
            if ui
                .button(
                    RichText::new(format!("🗑 Delete ({})", state.selected_paths.len()))
                        .color(Color32::LIGHT_RED),
                )
                .clicked()
            {
                state.pending_delete = state
                    .entries
                    .iter()
                    .filter(|e| state.selected_paths.contains(&e.abs_path))
                    .cloned()
                    .collect();
            }
        }
    });
    ui.label(
        RichText::new(format!(
            "Dir: {}",
            state
                .current_dir
                .strip_prefix(vfs.project_root())
                .map(|p| p.display().to_string())
                .unwrap_or_else(|_| ".".to_string())
        ))
        .small()
        .color(Color32::GRAY),
    );
    ui.separator();

    let filter = state.search.to_lowercase();
    let visible_entries: Vec<AssetEntry> = state
        .entries
        .iter()
        .filter(|e| filter.is_empty() || e.name.to_lowercase().contains(&filter))
        .cloned()
        .collect();

    let mut item_rects: Vec<(PathBuf, egui::Rect)> = Vec::with_capacity(visible_entries.len());
    let scroll_out = egui::ScrollArea::vertical().show(ui, |ui| {
        ui.horizontal_wrapped(|ui| {
            for entry in &visible_entries {
                let icon = match entry.kind {
                    AssetKind::Directory => "📁",
                    AssetKind::Scene => "🎬",
                    AssetKind::Model => "🗿",
                    AssetKind::Script => "📜",
                    AssetKind::Audio => "🔊",
                    AssetKind::Image => "🖼",
                    AssetKind::Other => "📄",
                };
                let is_selected = state.selected_paths.contains(&entry.abs_path);
                let btn = ui.add(egui::Button::new(format!("{icon}\n{}", entry.name)).selected(is_selected));
                item_rects.push((entry.abs_path.clone(), btn.rect));

                if btn.clicked() {
                    let ctrl = ui.input(|i| i.modifiers.ctrl || i.modifiers.command);
                    let shift = ui.input(|i| i.modifiers.shift);
                    if shift {
                        if let Some(anchor) = &state.last_clicked {
                            let a_idx = visible_entries.iter().position(|e| &e.abs_path == anchor);
                            let b_idx = visible_entries
                                .iter()
                                .position(|e| e.abs_path == entry.abs_path);
                            if let (Some(a), Some(b)) = (a_idx, b_idx) {
                                let (lo, hi) = if a <= b { (a, b) } else { (b, a) };
                                if !ctrl {
                                    state.selected_paths.clear();
                                }
                                for item in &visible_entries[lo..=hi] {
                                    if !state.selected_paths.contains(&item.abs_path) {
                                        state.selected_paths.push(item.abs_path.clone());
                                    }
                                }
                            }
                        } else {
                            state.selected_paths = vec![entry.abs_path.clone()];
                            state.last_clicked = Some(entry.abs_path.clone());
                        }
                    } else if ctrl {
                        if let Some(pos) = state
                            .selected_paths
                            .iter()
                            .position(|p| p == &entry.abs_path)
                        {
                            state.selected_paths.remove(pos);
                        } else {
                            state.selected_paths.push(entry.abs_path.clone());
                        }
                        state.last_clicked = Some(entry.abs_path.clone());
                    } else {
                        state.selected_paths = vec![entry.abs_path.clone()];
                        state.last_clicked = Some(entry.abs_path.clone());
                    }
                }

                if btn.double_clicked() {
                    match entry.kind {
                        AssetKind::Directory => {
                            if let Some(path) = crate::path_safety::safe_project_abs_path(
                                vfs.project_root(),
                                &entry.abs_path,
                            ) {
                                if std::fs::symlink_metadata(&path).is_ok_and(|m| m.is_dir() && !m.file_type().is_symlink()) {
                                    state.current_dir = path;
                                    state.selected_paths.clear();
                                    state.needs_refresh = true;
                                }
                            }
                        }
                        AssetKind::Model => action = AssetAction::ImportGltf(entry.abs_path.clone()),
                        AssetKind::Scene => action = AssetAction::OpenScene(entry.abs_path.clone()),
                        AssetKind::Script => {
                            action = AssetAction::AttachScript(entry.abs_path.clone())
                        }
                        _ => {}
                    }
                }

                btn.context_menu(|ui| {
                    let open_label = match entry.kind {
                        AssetKind::Directory => "Open Folder",
                        AssetKind::Model => "Import into Scene",
                        AssetKind::Scene => "Open Scene",
                        AssetKind::Script => "Attach to Selected Node",
                        _ => "Open",
                    };
                    if ui.button(open_label).clicked() {
                        match entry.kind {
                            AssetKind::Directory => {
                                if let Some(path) = crate::path_safety::safe_project_abs_path(
                                    vfs.project_root(),
                                    &entry.abs_path,
                                ) {
                                    if std::fs::symlink_metadata(&path).is_ok_and(|m| m.is_dir() && !m.file_type().is_symlink()) {
                                        state.current_dir = path;
                                        state.selected_paths.clear();
                                        state.needs_refresh = true;
                                    }
                                }
                            }
                            AssetKind::Model => {
                                action = AssetAction::ImportGltf(entry.abs_path.clone());
                            }
                            AssetKind::Scene => {
                                action = AssetAction::OpenScene(entry.abs_path.clone());
                            }
                            AssetKind::Script => {
                                action = AssetAction::AttachScript(entry.abs_path.clone());
                            }
                            _ => {}
                        }
                        ui.close();
                    }
                    if entry.kind == AssetKind::Model && ui.button("Bake to .ozz").clicked() {
                        action = AssetAction::BakeOzz(entry.abs_path.clone());
                        ui.close();
                    }
                    ui.separator();
                    let del_count = if state.selected_paths.contains(&entry.abs_path)
                        && state.selected_paths.len() > 1
                    {
                        state.selected_paths.len()
                    } else {
                        1
                    };
                    let del_label = if del_count > 1 {
                        format!("🗑 Delete Selected ({del_count})")
                    } else {
                        "🗑 Delete".to_string()
                    };
                    if ui
                        .button(RichText::new(del_label).color(Color32::LIGHT_RED))
                        .clicked()
                    {
                        if del_count > 1 {
                            state.pending_delete = state
                                .entries
                                .iter()
                                .filter(|e| state.selected_paths.contains(&e.abs_path))
                                .cloned()
                                .collect();
                        } else {
                            state.pending_delete = vec![entry.clone()];
                        }
                        ui.close();
                    }
                });
                btn.on_hover_text(format!(
                    "{}\n{} bytes\nClick: select | Ctrl/Shift+Click or Drag: multi-select | Double-click: open",
                    entry.rel_path, entry.size_bytes
                ));
            }
        });
    });

    // Marquee box selection inside Asset Browser scroll area
    let area_rect = scroll_out.inner_rect;
    let pointer_in_area = ui.rect_contains_pointer(area_rect);
    if pointer_in_area
        && ui.input(|i| i.pointer.primary_pressed())
        && state.pending_delete.is_empty()
    {
        state.box_select_start = ui.input(|i| i.pointer.interact_pos());
    }
    if let Some(start) = state.box_select_start {
        let cur = ui
            .input(|i| i.pointer.hover_pos().or_else(|| i.pointer.interact_pos()))
            .unwrap_or(start);
        let sel_rect = egui::Rect::from_two_pos(start, cur);
        let is_drag = start.distance(cur) > 6.0;
        if ui.input(|i| i.pointer.primary_down()) && is_drag {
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
        if ui.input(|i| i.pointer.primary_released()) {
            state.box_select_start = None;
            if is_drag {
                let ctrl = ui.input(|i| i.modifiers.ctrl || i.modifiers.command);
                if !ctrl {
                    state.selected_paths.clear();
                }
                for (path, rect) in &item_rects {
                    if sel_rect.intersects(*rect) && !state.selected_paths.contains(path) {
                        state.selected_paths.push(path.clone());
                    }
                }
            }
        }
    }

    if !state.pending_delete.is_empty() {
        let targets = state.pending_delete.clone();
        let mut keep_open = true;
        egui::Window::new("Confirm Delete")
            .open(&mut keep_open)
            .collapsible(false)
            .resizable(false)
            .anchor(egui::Align2::CENTER_CENTER, [0.0, 0.0])
            .show(ui.ctx(), |ui| {
                if targets.len() == 1 {
                    let t = &targets[0];
                    ui.label(format!(
                        "Delete '{}'{}?",
                        t.name,
                        if t.is_dir { " (and all contents)" } else { "" }
                    ));
                } else {
                    ui.label(format!("Delete {} selected items?", targets.len()));
                }
                ui.horizontal(|ui| {
                    if ui
                        .button(RichText::new("Delete").color(Color32::LIGHT_RED))
                        .clicked()
                    {
                        for target in &targets {
                            let res = crate::path_safety::delete_project_entry(
                                vfs.project_root(),
                                &target.abs_path,
                                target.is_dir,
                            );
                            match res {
                                Ok(()) => {
                                    log::info!("Deleted {}", target.abs_path.display());
                                }
                                Err(err) => log::error!("Delete failed: {err}"),
                            }
                        }
                        state.selected_paths.clear();
                        state.needs_refresh = true;
                        state.pending_delete.clear();
                    }
                    if ui.button("Cancel").clicked() {
                        state.pending_delete.clear();
                    }
                });
            });
        if !keep_open {
            state.pending_delete.clear();
        }
    }

    action
}

pub fn show_command_stack(
    ui: &mut Ui,
    commands: &mut CommandStack,
    world: &mut SceneWorld,
    selected: &mut Option<NodeId>,
) {
    ui.horizontal(|ui| {
        if ui
            .add_enabled(commands.can_undo(), egui::Button::new("↶ Undo"))
            .clicked()
        {
            commands.undo(world, selected);
        }
        if ui
            .add_enabled(commands.can_redo(), egui::Button::new("↷ Redo"))
            .clicked()
        {
            commands.redo(world, selected);
        }
        if ui.button("Clear").clicked() {
            commands.clear();
        }
    });
    ui.separator();

    egui::ScrollArea::vertical().show(ui, |ui| {
        for (idx, cmd) in commands.history.iter().enumerate() {
            let active = idx < commands.cursor;
            let text = RichText::new(format!("{}. {}", idx + 1, cmd.title())).color(if active {
                ui.visuals().text_color()
            } else {
                Color32::DARK_GRAY
            });
            ui.label(text);
        }
    });
}

#[derive(Default)]
pub struct MessageLogState {
    pub show_info: bool,
    pub show_warn: bool,
    pub show_error: bool,
}

impl MessageLogState {
    pub fn new() -> Self {
        Self {
            show_info: true,
            show_warn: true,
            show_error: true,
        }
    }
}

pub fn show_message_log(ui: &mut Ui, state: &mut MessageLogState) {
    ui.horizontal(|ui| {
        ui.checkbox(&mut state.show_info, "Info");
        ui.checkbox(&mut state.show_warn, "Warn");
        ui.checkbox(&mut state.show_error, "Error");
        if ui.button("Clear").clicked() {
            clear_engine_logs();
        }
    });
    ui.separator();

    egui::ScrollArea::vertical()
        .stick_to_bottom(true)
        .show(ui, |ui| {
            for entry in snapshot_engine_logs() {
                let (show, color) = match entry.level {
                    log::Level::Error => (state.show_error, Color32::LIGHT_RED),
                    log::Level::Warn => (state.show_warn, Color32::YELLOW),
                    _ => (state.show_info, Color32::LIGHT_GRAY),
                };
                if show {
                    ui.colored_label(
                        color,
                        format!("[{}] {}: {}", entry.level, entry.target, entry.message),
                    );
                }
            }
        });
}

pub fn show_audio_context(ui: &mut Ui, audio: &mut AudioEngine) {
    ui.heading("Kira Audio Context");
    ui.label(format!(
        "Backend status: {}",
        if audio.is_active() {
            "Active (DefaultBackend)"
        } else {
            "Disabled / No audio device"
        }
    ));
    let mut vol = audio.master_volume;
    if ui
        .add(egui::Slider::new(&mut vol, 0.0..=1.0).text("Master Volume"))
        .changed()
    {
        audio.set_master_volume(vol);
    }
}
