pub mod project;

use std::fs::File;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::mpsc::{self, Receiver};

use directories::ProjectDirs;
use memmap2::Mmap;
use notify::{Event, RecommendedWatcher, RecursiveMode, Watcher};
use thiserror::Error;
use vfs::{PhysicalFS, VfsPath};
use walkdir::WalkDir;

#[derive(Debug, Error)]
pub enum VfsError {
    #[error("VFS error: {0}")]
    Vfs(#[from] vfs::VfsError),
    #[error("IO error: {0}")]
    Io(#[from] std::io::Error),
    #[error("File watcher error: {0}")]
    Notify(#[from] notify::Error),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AssetKind {
    Directory,
    Scene,
    Model,
    Script,
    Audio,
    Image,
    Other,
}

impl AssetKind {
    pub fn from_path(path: &Path, is_dir: bool) -> Self {
        if is_dir {
            return Self::Directory;
        }
        match path
            .extension()
            .and_then(|e| e.to_str())
            .map(|s| s.to_ascii_lowercase())
            .as_deref()
        {
            Some("json") | Some("fscene") => Self::Scene,
            Some("gltf") | Some("glb") => Self::Model,
            Some("luau") | Some("lua") => Self::Script,
            Some("wav") | Some("ogg") | Some("mp3") | Some("flac") => Self::Audio,
            Some("png") | Some("jpg") | Some("jpeg") | Some("ktx2") => Self::Image,
            _ => Self::Other,
        }
    }
}

#[derive(Debug, Clone)]
pub struct AssetEntry {
    pub abs_path: PathBuf,
    pub rel_path: String,
    pub name: String,
    pub is_dir: bool,
    pub kind: AssetKind,
    pub size_bytes: u64,
}

/// Virtual File System + asset scanner + memory-mapped reader.
pub struct VfsManager {
    pub project_root: PathBuf,
    pub root: VfsPath,
}

impl VfsManager {
    pub fn new(project_root: impl Into<PathBuf>) -> Self {
        let project_root = project_root.into();
        let root = VfsPath::new(PhysicalFS::new(&project_root));
        Self { project_root, root }
    }

    pub fn read_bytes(&self, rel_path: &str) -> Result<Vec<u8>, VfsError> {
        let normalized = rel_path.trim_start_matches('/');
        let file = self.root.join(normalized)?;
        let mut reader = file.open_file()?;
        let mut buf = Vec::new();
        reader.read_to_end(&mut buf)?;
        Ok(buf)
    }

    pub fn read_mmap(&self, abs_path: &Path) -> Result<Mmap, VfsError> {
        let file = File::open(abs_path)?;
        let mmap = unsafe { Mmap::map(&file)? };
        Ok(mmap)
    }

    /// Scans `dir` (or `project_root`) using `walkdir`.
    pub fn scan_directory(&self, dir: &Path) -> Vec<AssetEntry> {
        let mut entries = Vec::new();
        for entry in WalkDir::new(dir)
            .min_depth(1)
            .max_depth(1)
            .sort_by_file_name()
            .into_iter()
            .filter_map(Result::ok)
        {
            let abs_path = entry.path().to_path_buf();
            let is_dir = entry.file_type().is_dir();
            let name = entry.file_name().to_string_lossy().to_string();
            if name.starts_with('.') || name == "target" || name == "libs" {
                continue;
            }
            let rel_path = abs_path
                .strip_prefix(&self.project_root)
                .map(|p| p.to_string_lossy().replace('\\', "/"))
                .unwrap_or_else(|_| name.clone());
            let size_bytes = entry.metadata().map(|m| m.len()).unwrap_or(0);
            let kind = AssetKind::from_path(&abs_path, is_dir);

            entries.push(AssetEntry {
                abs_path,
                rel_path,
                name,
                is_dir,
                kind,
                size_bytes,
            });
        }
        entries.sort_by(|a, b| b.is_dir.cmp(&a.is_dir).then_with(|| a.name.cmp(&b.name)));
        entries
    }

    /// Returns the OS-appropriate config/saves directory via `directories`.
    pub fn app_data_dir() -> Option<PathBuf> {
        ProjectDirs::from("com", "FEngine", "FEngineEditor")
            .map(|dirs| dirs.data_local_dir().to_path_buf())
    }
}

/// Watches a project directory for file modifications (hot-reload).
pub struct HotReloadWatcher {
    _watcher: RecommendedWatcher,
    rx: Receiver<PathBuf>,
}

impl HotReloadWatcher {
    pub fn new(watch_root: &Path) -> Result<Self, VfsError> {
        let (tx, rx) = mpsc::channel();
        let mut watcher = notify::recommended_watcher(move |res: notify::Result<Event>| {
            if let Ok(event) = res {
                for path in event.paths {
                    let _ = tx.send(path);
                }
            }
        })?;
        watcher.watch(watch_root, RecursiveMode::Recursive)?;
        Ok(Self {
            _watcher: watcher,
            rx,
        })
    }

    /// Drains any pending changed paths without blocking.
    pub fn poll_changes(&self) -> Vec<PathBuf> {
        let mut out = Vec::new();
        while let Ok(p) = self.rx.try_recv() {
            if !out.contains(&p) {
                out.push(p);
            }
        }
        out
    }
}

#[cfg(target_os = "android")]
pub mod android_assets {
    use ndk::asset::AssetManager;
    use std::ffi::CString;
    use std::io::Read;

    /// Reads a whole file packaged in the APK `assets/` dir.
    ///
    /// NOTE: do not use `Asset::buffer()` here — `AssetManager::open`
    /// opens assets in streaming mode, and `AAsset_getBuffer` only works
    /// for assets opened in buffer mode, so `buffer()` always failed
    /// (returned an error) and every APK asset read as "missing".
    pub fn read_apk_asset(mgr: &AssetManager, path: &str) -> Option<Vec<u8>> {
        let c_path = CString::new(path).ok()?;
        let mut asset = mgr.open(&c_path)?;
        let mut buf = Vec::with_capacity(asset.length());
        asset.read_to_end(&mut buf).ok()?;
        Some(buf)
    }
}
