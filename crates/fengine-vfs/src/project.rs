use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::{VfsError, VfsManager};

pub const PROJECT_FILE_NAME: &str = "project.fproj";

/// Custom FEngine project manifest (`.fproj` JSON format).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FEngineProject {
    pub name: String,
    pub engine_version: String,
    pub default_scene: String,
    pub entry_script: String,
    pub assets_dir: String,
}

impl FEngineProject {
    pub fn new(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            engine_version: "0.1.0".to_string(),
            default_scene: "scenes/main.fscene.json".to_string(),
            entry_script: "scripts/main.luau".to_string(),
            assets_dir: "assets".to_string(),
        }
    }

    /// Creates a new project directory with `project.fproj`, `scenes/`, `assets/`, `scripts/`.
    pub fn create_in_dir(
        project_dir: &Path,
        name: impl Into<String>,
        default_scene_json: &str,
    ) -> Result<Self, VfsError> {
        let project = Self::new(name);
        std::fs::create_dir_all(project_dir)?;
        std::fs::create_dir_all(project_dir.join("scenes"))?;
        std::fs::create_dir_all(project_dir.join("assets/models"))?;
        std::fs::create_dir_all(project_dir.join("assets/textures"))?;
        std::fs::create_dir_all(project_dir.join("assets/audio"))?;
        std::fs::create_dir_all(project_dir.join("scripts"))?;

        let fproj_path = project_dir.join(PROJECT_FILE_NAME);
        project.save(&fproj_path)?;

        let scene_path = project_dir.join(&project.default_scene);
        if !scene_path.exists() {
            std::fs::write(scene_path, default_scene_json)?;
        }

        let script_path = project_dir.join(&project.entry_script);
        if !script_path.exists() {
            std::fs::write(
                script_path,
                format!(
                    "-- {} Main Luau Script\n\nfunction on_init()\n    engine.log(\"Project '{}' initialized!\")\nend\n\nfunction on_update(dt: number)\nend\n",
                    project.name, project.name
                ),
            )?;
        }

        Ok(project)
    }

    pub fn load(fproj_path: &Path) -> Result<Self, VfsError> {
        let text = std::fs::read_to_string(fproj_path)?;
        let proj: Self = serde_json::from_str(&text)
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
        Ok(proj)
    }

    pub fn save(&self, fproj_path: &Path) -> Result<(), VfsError> {
        let json = serde_json::to_string_pretty(self)
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
        std::fs::write(fproj_path, json)?;
        Ok(())
    }

    pub fn save_recent_project(fproj_path: &Path) {
        if let Some(dir) = VfsManager::app_data_dir() {
            let _ = std::fs::create_dir_all(&dir);
            let _ = std::fs::write(
                dir.join("recent_project.txt"),
                fproj_path.to_string_lossy().as_bytes(),
            );
        }
    }

    pub fn load_recent_project() -> Option<PathBuf> {
        let dir = VfsManager::app_data_dir()?;
        let text = std::fs::read_to_string(dir.join("recent_project.txt")).ok()?;
        let path = PathBuf::from(text.trim());
        if path.exists() {
            Some(path)
        } else {
            None
        }
    }
}
