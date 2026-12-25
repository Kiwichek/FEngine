use egui::{Color32, Pos2, Ui};
use egui_snarl::ui::{PinInfo, SnarlStyle, SnarlViewer, SnarlWidget};
use egui_snarl::{InPin, OutPin, Snarl};

#[derive(Clone, Debug)]
pub enum GraphNode {
    Color([f32; 4]),
    Scalar(f32),
    Multiply,
    PbrMaterialOutput,
}

impl GraphNode {
    pub fn title(&self) -> &'static str {
        match self {
            Self::Color(_) => "Color",
            Self::Scalar(_) => "Scalar",
            Self::Multiply => "Multiply",
            Self::PbrMaterialOutput => "PBR Output",
        }
    }
}

pub struct MaterialGraphViewer;

impl SnarlViewer<GraphNode> for MaterialGraphViewer {
    fn title(&mut self, node: &GraphNode) -> String {
        node.title().to_string()
    }

    fn inputs(&mut self, node: &GraphNode) -> usize {
        match node {
            GraphNode::Color(_) | GraphNode::Scalar(_) => 0,
            GraphNode::Multiply => 2,
            GraphNode::PbrMaterialOutput => 3, // Albedo, Metallic, Roughness
        }
    }

    fn outputs(&mut self, node: &GraphNode) -> usize {
        match node {
            GraphNode::Color(_) | GraphNode::Scalar(_) | GraphNode::Multiply => 1,
            GraphNode::PbrMaterialOutput => 0,
        }
    }

    fn show_input(
        &mut self,
        pin: &InPin,
        ui: &mut Ui,
        snarl: &mut Snarl<GraphNode>,
    ) -> impl egui_snarl::ui::SnarlPin + 'static {
        let label = match &snarl[pin.id.node] {
            GraphNode::Multiply => {
                if pin.id.input == 0 {
                    "A"
                } else {
                    "B"
                }
            }
            GraphNode::PbrMaterialOutput => match pin.id.input {
                0 => "Base Color",
                1 => "Metallic",
                _ => "Roughness",
            },
            _ => "In",
        };
        ui.label(label);
        PinInfo::circle().with_fill(Color32::from_rgb(120, 190, 255))
    }

    fn show_output(
        &mut self,
        pin: &OutPin,
        ui: &mut Ui,
        snarl: &mut Snarl<GraphNode>,
    ) -> impl egui_snarl::ui::SnarlPin + 'static {
        match &mut snarl[pin.id.node] {
            GraphNode::Color(col) => {
                ui.color_edit_button_rgba_unmultiplied(col);
            }
            GraphNode::Scalar(val) => {
                ui.add(egui::DragValue::new(val).speed(0.02).range(0.0..=1.0));
            }
            GraphNode::Multiply => {
                ui.label("Out");
            }
            GraphNode::PbrMaterialOutput => {}
        }
        PinInfo::circle().with_fill(Color32::from_rgb(255, 180, 90))
    }

    fn has_graph_menu(&mut self, _pos: Pos2, _snarl: &mut Snarl<GraphNode>) -> bool {
        true
    }

    fn show_graph_menu(&mut self, pos: Pos2, ui: &mut Ui, snarl: &mut Snarl<GraphNode>) {
        if ui.button("Add Color").clicked() {
            snarl.insert_node(pos, GraphNode::Color([0.8, 0.3, 0.2, 1.0]));
            ui.close();
        }
        if ui.button("Add Scalar").clicked() {
            snarl.insert_node(pos, GraphNode::Scalar(0.5));
            ui.close();
        }
        if ui.button("Add Multiply").clicked() {
            snarl.insert_node(pos, GraphNode::Multiply);
            ui.close();
        }
        if ui.button("Add PBR Output").clicked() {
            snarl.insert_node(pos, GraphNode::PbrMaterialOutput);
            ui.close();
        }
    }
}

pub fn create_default_snarl() -> Snarl<GraphNode> {
    let mut snarl = Snarl::new();
    let color = snarl.insert_node(
        Pos2::new(60.0, 60.0),
        GraphNode::Color([0.25, 0.65, 0.95, 1.0]),
    );
    let rough = snarl.insert_node(Pos2::new(60.0, 170.0), GraphNode::Scalar(0.35));
    let out = snarl.insert_node(Pos2::new(300.0, 90.0), GraphNode::PbrMaterialOutput);
    snarl.connect(
        egui_snarl::OutPinId {
            node: color,
            output: 0,
        },
        egui_snarl::InPinId {
            node: out,
            input: 0,
        },
    );
    snarl.connect(
        egui_snarl::OutPinId {
            node: rough,
            output: 0,
        },
        egui_snarl::InPinId {
            node: out,
            input: 2,
        },
    );
    snarl
}

pub fn show_node_graph_ui(ui: &mut Ui, snarl: &mut Snarl<GraphNode>) {
    ui.horizontal(|ui| {
        ui.label("Right-click canvas to add nodes");
        if ui.button("Reset Graph").clicked() {
            *snarl = create_default_snarl();
        }
    });
    ui.separator();
    let style = SnarlStyle::default();
    SnarlWidget::new()
        .id(egui::Id::new("fengine_material_snarl"))
        .style(style)
        .show(snarl, &mut MaterialGraphViewer, ui);
}
