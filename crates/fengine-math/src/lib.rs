pub use glam::*;
use serde::{Deserialize, Serialize};

/// Local 3D transform (position, rotation, scale) for scene nodes.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Transform {
    pub translation: Vec3,
    pub rotation: Quat,
    pub scale: Vec3,
}

impl Default for Transform {
    fn default() -> Self {
        Self {
            translation: Vec3::ZERO,
            rotation: Quat::IDENTITY,
            scale: Vec3::ONE,
        }
    }
}

impl Transform {
    /// Builds a column-major 4x4 model matrix (TRS order).
    pub fn matrix(&self) -> Mat4 {
        Mat4::from_scale_rotation_translation(self.scale, self.rotation, self.translation)
    }

    /// Extracts XYZ Euler angles in degrees for inspector editing.
    pub fn euler_degrees(&self) -> Vec3 {
        let (x, y, z) = self.rotation.to_euler(EulerRot::XYZ);
        Vec3::new(x.to_degrees(), y.to_degrees(), z.to_degrees())
    }

    /// Sets rotation from XYZ Euler angles in degrees.
    pub fn set_euler_degrees(&mut self, deg: Vec3) {
        self.rotation = Quat::from_euler(
            EulerRot::XYZ,
            deg.x.to_radians(),
            deg.y.to_radians(),
            deg.z.to_radians(),
        );
    }
}
