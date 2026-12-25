use fengine_math::{Mat4, Vec3};

/// 3D editor viewport camera supporting fly (RMB + WASD) and orbit/pan/zoom.
pub struct EditorCamera {
    pub position: Vec3,
    pub yaw: f32,   // radians
    pub pitch: f32, // radians
    pub fov_y_deg: f32,
    pub near: f32,
    pub far: f32,
    pub speed: f32,
}

impl Default for EditorCamera {
    fn default() -> Self {
        Self {
            position: Vec3::new(4.0, 3.2, 6.0),
            yaw: -0.58,
            pitch: -0.38,
            fov_y_deg: 55.0,
            near: 0.1,
            far: 200.0,
            speed: 6.0,
        }
    }
}

impl EditorCamera {
    pub fn forward(&self) -> Vec3 {
        let (sy, cy) = self.yaw.sin_cos();
        let (sp, cp) = self.pitch.sin_cos();
        Vec3::new(sy * cp, sp, -cy * cp).normalize()
    }

    pub fn right(&self) -> Vec3 {
        self.forward().cross(Vec3::Y).normalize()
    }

    pub fn up(&self) -> Vec3 {
        self.right().cross(self.forward()).normalize()
    }

    pub fn view_matrix(&self) -> Mat4 {
        Mat4::look_to_rh(self.position, self.forward(), Vec3::Y)
    }

    pub fn proj_matrix(&self, aspect: f32) -> Mat4 {
        Mat4::perspective_rh(
            self.fov_y_deg.to_radians(),
            aspect.max(0.01),
            self.near,
            self.far,
        )
    }

    /// Converts a cursor position inside `rect` into a world-space ray `(origin, dir)`.
    pub fn screen_to_ray(&self, pos: egui::Pos2, rect: egui::Rect) -> (Vec3, Vec3) {
        let ndc_x = ((pos.x - rect.min.x) / rect.width().max(1.0)) * 2.0 - 1.0;
        let ndc_y = 1.0 - ((pos.y - rect.min.y) / rect.height().max(1.0)) * 2.0;

        let aspect = rect.width().max(1.0) / rect.height().max(1.0);
        let inv_vp = (self.proj_matrix(aspect) * self.view_matrix()).inverse();

        let near_p = inv_vp.project_point3(Vec3::new(ndc_x, ndc_y, 0.0));
        let far_p = inv_vp.project_point3(Vec3::new(ndc_x, ndc_y, 1.0));
        let dir = (far_p - near_p).normalize_or_zero();
        (self.position, dir)
    }

    pub fn handle_input(&mut self, ui: &egui::Ui, response: &egui::Response, dt: f32) {
        let hovered = response.hovered();
        let rmb_down = ui.input(|i| i.pointer.secondary_down());
        let mmb_down = ui.input(|i| i.pointer.middle_down());

        if hovered || rmb_down || mmb_down {
            let delta = ui.input(|i| i.pointer.delta());
            if rmb_down {
                self.yaw += delta.x * 0.005;
                self.pitch = (self.pitch - delta.y * 0.005).clamp(-1.52, 1.52);

                let mut move_dir = Vec3::ZERO;
                ui.input(|i| {
                    if i.key_down(egui::Key::W) {
                        move_dir += self.forward();
                    }
                    if i.key_down(egui::Key::S) {
                        move_dir -= self.forward();
                    }
                    if i.key_down(egui::Key::D) {
                        move_dir += self.right();
                    }
                    if i.key_down(egui::Key::A) {
                        move_dir -= self.right();
                    }
                    if i.key_down(egui::Key::E) {
                        move_dir += Vec3::Y;
                    }
                    if i.key_down(egui::Key::Q) {
                        move_dir -= Vec3::Y;
                    }
                });
                let boost = if ui.input(|i| i.modifiers.shift) {
                    2.5
                } else {
                    1.0
                };
                if move_dir.length_squared() > 0.0 {
                    self.position += move_dir.normalize() * self.speed * boost * dt;
                }
            } else if mmb_down {
                let right = self.right();
                let up = self.up();
                self.position -= right * delta.x * 0.015;
                self.position += up * delta.y * 0.015;
            }
        }

        if hovered {
            let scroll = ui.input(|i| i.smooth_scroll_delta.y);
            if scroll.abs() > 0.01 {
                self.position += self.forward() * (scroll * 0.02);
            }
        }
    }
}
