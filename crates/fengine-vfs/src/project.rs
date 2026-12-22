use std::path::{Path, PathBuf};
use std::{io, path::Component};
use std::io::{Read, Write};

use serde::{Deserialize, Serialize};

use crate::{VfsError, VfsManager};

pub const PROJECT_FILE_NAME: &str = "project.fproj";
const MAX_PROJECT_FILE_BYTES: u64 = 1024 * 1024;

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
        project.validate_existing_paths(project_dir)?;
        std::fs::create_dir_all(project_dir.join("scenes"))?;
        std::fs::create_dir_all(project_dir.join("assets/models"))?;
        std::fs::create_dir_all(project_dir.join("assets/textures"))?;
        std::fs::create_dir_all(project_dir.join("assets/audio"))?;
        std::fs::create_dir_all(project_dir.join("scripts"))?;
        project.validate_existing_paths(project_dir)?;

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
                "-- Main Luau Script\n\nfunction on_init()\n    engine.log(\"Project initialized!\")\nend\n\nfunction on_update(dt: number)\nend\n",
            )?;
        }

        Ok(project)
    }

    pub fn load(fproj_path: &Path) -> Result<Self, VfsError> {
        let mut options = std::fs::OpenOptions::new();
        options.read(true);
        configure_no_follow(&mut options);
        let mut file = options.open(fproj_path)?;
        let metadata = file.metadata()?;
        if !metadata.is_file() || metadata.file_type().is_symlink() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "project manifest must be a regular, non-symlink file",
            )
            .into());
        }
        if metadata.len() > MAX_PROJECT_FILE_BYTES {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("project manifest exceeds {MAX_PROJECT_FILE_BYTES} bytes"),
            )
            .into());
        }
        let mut text = String::with_capacity(metadata.len() as usize);
        file.take(MAX_PROJECT_FILE_BYTES + 1)
            .read_to_string(&mut text)?;
        if text.len() as u64 > MAX_PROJECT_FILE_BYTES {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("project manifest exceeds {MAX_PROJECT_FILE_BYTES} bytes"),
            )
            .into());
        }
        let proj: Self = serde_json::from_str(&text)
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
        proj.validate_paths()?;
        let project_dir = fproj_path
            .parent()
            .filter(|parent| !parent.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."));
        proj.validate_existing_paths(project_dir)?;
        Ok(proj)
    }

    pub fn save(&self, fproj_path: &Path) -> Result<(), VfsError> {
        self.validate_paths()?;
        let project_dir = fproj_path
            .parent()
            .filter(|parent| !parent.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."));
        self.validate_existing_paths(project_dir)?;
        let json = serde_json::to_string_pretty(self)
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
        let mut options = std::fs::OpenOptions::new();
        options.write(true).create(true).truncate(true);
        configure_no_follow(&mut options);
        let mut file = options.open(fproj_path)?;
        let metadata = file.metadata()?;
        if !metadata.is_file() || metadata.file_type().is_symlink() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "project manifest path must be a regular, non-symlink file",
            )
            .into());
        }
        file.write_all(json.as_bytes())?;
        Ok(())
    }

    fn validate_paths(&self) -> Result<(), VfsError> {
        for (field, value) in [
            ("default_scene", self.default_scene.as_str()),
            ("entry_script", self.entry_script.as_str()),
            ("assets_dir", self.assets_dir.as_str()),
        ] {
            let normalized = value.replace('\\', "/");
            let path = Path::new(&normalized);
            let safe = !normalized.is_empty()
                && !normalized.starts_with('/')
                && !normalized.contains(':')
                && !normalized.contains('\0')
                && path.components().all(|component| {
                    matches!(component, Component::Normal(_))
                });
            if !safe {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("project field '{field}' must be a safe relative path"),
                )
                .into());
            }
        }
        Ok(())
    }

    fn validate_existing_paths(&self, project_dir: &Path) -> Result<(), VfsError> {
        let root = project_dir.canonicalize()?;
        for (field, value) in [
            ("default_scene", self.default_scene.as_str()),
            ("entry_script", self.entry_script.as_str()),
            ("assets_dir", self.assets_dir.as_str()),
            ("assets/models", "assets/models"),
            ("assets/textures", "assets/textures"),
            ("assets/audio", "assets/audio"),
        ] {
            let normalized = value.replace('\\', "/");
            if normalized.contains('\0') {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("project field '{field}' contains a NUL byte"),
                )
                .into());
            }
            let mut candidate = root.clone();
            for component in normalized.split('/') {
                candidate.push(component);
                match std::fs::symlink_metadata(&candidate) {
                    Ok(metadata) if metadata.file_type().is_symlink() => {
                        return Err(io::Error::new(
                            io::ErrorKind::InvalidData,
                            format!("project field '{field}' uses a symlink component"),
                        )
                        .into());
                    }
                    Ok(_) => {}
                    Err(err) if err.kind() == io::ErrorKind::NotFound => break,
                    Err(err) => return Err(err.into()),
                }
            }
        }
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

fn configure_no_follow(options: &mut std::fs::OpenOptions) {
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
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    static NEXT_TEST_DIR: AtomicUsize = AtomicUsize::new(0);

    struct TestDir(PathBuf);

    impl TestDir {
        fn new() -> Self {
            let id = NEXT_TEST_DIR.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!(
                "fengine-project-{}-{id}",
                std::process::id()
            ));
            std::fs::create_dir_all(&path).unwrap();
            Self(path)
        }
    }

    impl Drop for TestDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn load_rejects_manifest_paths_that_escape_project_root() {
        let dir = TestDir::new();
        let path = dir.0.join(PROJECT_FILE_NAME);
        for unsafe_path in ["../secret.luau", r"..\secret.luau", "C:/secret.luau"] {
            let json = serde_json::json!({
                "name": "test",
                "engine_version": "0.1.0",
                "default_scene": "scenes/main.fscene.json",
                "entry_script": unsafe_path,
                "assets_dir": "assets"
            });
            std::fs::write(&path, json.to_string()).unwrap();
            assert!(FEngineProject::load(&path).is_err(), "accepted {unsafe_path:?}");
        }
    }

    #[test]
    fn load_rejects_oversized_manifest_before_parsing() {
        let dir = TestDir::new();
        let path = dir.0.join(PROJECT_FILE_NAME);
        std::fs::File::create(&path)
            .unwrap()
            .set_len(MAX_PROJECT_FILE_BYTES + 1)
            .unwrap();

        let error = FEngineProject::load(&path).unwrap_err().to_string();
        assert!(error.contains("exceeds"));
    }

    #[test]
    fn load_rejects_manifest_paths_through_symlinks_outside_project() {
        let project = TestDir::new();
        let outside = TestDir::new();
        std::fs::create_dir_all(project.0.join("scripts")).unwrap();
        std::fs::write(outside.0.join("main.luau"), "print('outside')").unwrap();
        let link = project.0.join("scripts").join("external.luau");

        #[cfg(unix)]
        std::os::unix::fs::symlink(outside.0.join("main.luau"), &link).unwrap();
        #[cfg(windows)]
        if std::os::windows::fs::symlink_file(outside.0.join("main.luau"), &link).is_err() {
            return;
        }

        let manifest = FEngineProject {
            entry_script: "scripts/external.luau".into(),
            ..FEngineProject::new("test")
        };
        let fproj_path = project.0.join(PROJECT_FILE_NAME);
        std::fs::write(&fproj_path, serde_json::to_vec(&manifest).unwrap()).unwrap();

        assert!(FEngineProject::load(&fproj_path).is_err());
    }

    #[test]
    fn save_rejects_manifest_paths_that_escape_project_root() {
        let dir = TestDir::new();
        let mut project = FEngineProject::new("test");
        project.assets_dir = "assets/../../outside".to_string();
        assert!(project.save(&dir.0.join(PROJECT_FILE_NAME)).is_err());
    }

    #[test]
    fn generated_script_does_not_interpolate_project_name_as_source_code() {
        let dir = TestDir::new();
        FEngineProject::create_in_dir(
            &dir.0,
            "name\" ); os.execute(\"malicious\") --",
            "{}",
        )
        .unwrap();

        let script = std::fs::read_to_string(dir.0.join("scripts/main.luau")).unwrap();
        assert!(script.contains("engine.log(\"Project initialized!\")"));
        assert!(!script.contains("os.execute"));
    }

    #[test]
    fn save_and_create_reject_manifest_symlink_before_writing() {
        let project = TestDir::new();
        let outside = TestDir::new();
        let target = outside.0.join("important.txt");
        std::fs::write(&target, "keep me").unwrap();
        let manifest = project.0.join(PROJECT_FILE_NAME);

        #[cfg(unix)]
        std::os::unix::fs::symlink(&target, &manifest).unwrap();
        #[cfg(windows)]
        if std::os::windows::fs::symlink_file(&target, &manifest).is_err() {
            return;
        }

        assert!(FEngineProject::create_in_dir(&project.0, "test", "{}").is_err());
        assert!(FEngineProject::new("test").save(&manifest).is_err());
        assert_eq!(std::fs::read_to_string(target).unwrap(), "keep me");
    }
}
