pub mod project;

use std::fs::File;
use std::io::{self, Read};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver};
use std::sync::Arc;

use directories::ProjectDirs;
use memmap2::{Mmap, MmapOptions};
use notify::{Event, RecommendedWatcher, RecursiveMode, Watcher};
use thiserror::Error;
use walkdir::WalkDir;

const MAX_ASSET_READ_BYTES: u64 = 512 * 1024 * 1024;
const MAX_DIRECTORY_ENTRIES: usize = 4_096;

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
    project_root: PathBuf,
}

impl VfsManager {
    pub fn new(project_root: impl Into<PathBuf>) -> Self {
        let project_root = project_root.into();
        Self { project_root }
    }

    pub fn project_root(&self) -> &Path {
        &self.project_root
    }

    pub fn read_bytes(&self, rel_path: &str) -> Result<Vec<u8>, VfsError> {
        let relative_path = safe_relative_path(rel_path)?;
        let root = self.project_root.canonicalize()?;
        let path = root.join(relative_path).canonicalize()?;
        if !path.starts_with(&root) {
            return Err(invalid_path_error("asset path resolves outside the project"));
        }

        read_limited_asset(open_regular_file(&path)?)
    }

    /// Reads an asset file without creating a file-backed memory mapping.
    ///
    /// File-backed mappings can become unsound when another process truncates or
    /// replaces the mapped file. Paths are restricted to the project root, including
    /// after symlink resolution.
    pub fn read_file(&self, rel_path: &str) -> Result<Vec<u8>, VfsError> {
        self.read_bytes(rel_path)
    }

    /// Returns an immutable memory map containing a private snapshot of a file.
    ///
    /// The file is copied into anonymous memory before returning, so concurrent
    /// writes or truncation of the source cannot invalidate this mapping.
    pub fn read_mmap(&self, abs_path: &Path) -> Result<Mmap, VfsError> {
        let root = self.project_root.canonicalize()?;
        let path = abs_path.canonicalize()?;
        if !path.starts_with(&root) {
            return Err(invalid_path_error("asset path resolves outside the project"));
        }

        let mut file = open_regular_file(&path)?;
        let metadata = file.metadata()?;
        if !metadata.is_file() {
            return Err(invalid_path_error("memory mapping requires a regular file"));
        }
        if metadata.len() > MAX_ASSET_READ_BYTES {
            return Err(invalid_path_error("asset exceeds the 512 MiB read limit"));
        }
        let len = usize::try_from(metadata.len())
            .map_err(|_| invalid_path_error("asset is too large to map on this platform"))?;
        let mut mmap = MmapOptions::new().len(len).map_anon()?;
        if len != 0 {
            file.read_exact(&mut mmap)?;
        }
        Ok(mmap.make_read_only()?)
    }

    /// Scans `dir` (or `project_root`) using `walkdir`.
    pub fn scan_directory(&self, dir: &Path) -> Vec<AssetEntry> {
        let Ok(root) = self.project_root.canonicalize() else {
            return Vec::new();
        };
        let Ok(dir) = dir.canonicalize() else {
            return Vec::new();
        };
        if !dir.starts_with(&root) {
            return Vec::new();
        }

        let mut entries = Vec::new();
        let mut visited = 0usize;
        for entry in WalkDir::new(&dir)
            .min_depth(1)
            .max_depth(1)
            .into_iter()
            .filter_map(Result::ok)
        {
            visited += 1;
            if visited > MAX_DIRECTORY_ENTRIES {
                log::warn!(
                    "Asset directory {} exceeds the {MAX_DIRECTORY_ENTRIES}-entry scan limit; remaining entries were omitted",
                    dir.display()
                );
                break;
            }
            // Do not expose symlinks in the asset browser. They can point outside
            // the project and would otherwise bypass its import/read boundaries.
            if entry.file_type().is_symlink() {
                continue;
            }
            let abs_path = entry.path().to_path_buf();
            let is_dir = entry.file_type().is_dir();
            let name = entry.file_name().to_string_lossy().to_string();
            if name.starts_with('.') || name == "target" || name == "libs" {
                continue;
            }
            let rel_path = abs_path
                .strip_prefix(&root)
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

fn safe_relative_path(path: &str) -> Result<PathBuf, VfsError> {
    // Treat both separator styles as separators on every platform. In particular,
    // a Windows path must not become an ordinary filename when checked on Unix.
    let normalized = path.replace('\\', "/");
    if normalized.is_empty() || normalized.starts_with('/') || normalized.contains('\0') {
        return Err(invalid_path_error("asset path must be relative to the project"));
    }

    let mut relative = PathBuf::new();
    for component in normalized.split('/') {
        if component.is_empty() {
            continue;
        }
        if component == "." || component == ".." || component.contains(':') {
            return Err(invalid_path_error("asset path contains an unsafe component"));
        }
        relative.push(component);
    }

    if relative.as_os_str().is_empty() {
        return Err(invalid_path_error("asset path must name a file"));
    }
    Ok(relative)
}

fn invalid_path_error(message: &str) -> VfsError {
    io::Error::new(io::ErrorKind::InvalidInput, message).into()
}

fn read_limited_asset(mut file: File) -> Result<Vec<u8>, VfsError> {
    let metadata = file.metadata()?;
    if !metadata.is_file() {
        return Err(invalid_path_error("asset must be a regular file"));
    }
    if metadata.len() > MAX_ASSET_READ_BYTES {
        return Err(invalid_path_error("asset exceeds the 512 MiB read limit"));
    }

    let capacity = usize::try_from(metadata.len())
        .map_err(|_| invalid_path_error("asset is too large for this platform"))?;
    let mut bytes = Vec::with_capacity(capacity);
    file.take(MAX_ASSET_READ_BYTES + 1)
        .read_to_end(&mut bytes)?;
    if bytes.len() as u64 > MAX_ASSET_READ_BYTES {
        return Err(invalid_path_error("asset exceeds the 512 MiB read limit"));
    }
    Ok(bytes)
}

fn open_regular_file(path: &Path) -> Result<File, VfsError> {
    let mut options = std::fs::OpenOptions::new();
    options.read(true);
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
    let file = options.open(path)?;
    let metadata = file.metadata()?;
    if !metadata.is_file() || metadata.file_type().is_symlink() {
        return Err(invalid_path_error("asset must be a regular, non-symlink file"));
    }
    Ok(file)
}

/// Watches a project directory for file modifications (hot-reload).
pub struct HotReloadWatcher {
    _watcher: RecommendedWatcher,
    rx: Receiver<PathBuf>,
    watch_root: PathBuf,
    overflowed: Arc<AtomicBool>,
}

impl HotReloadWatcher {
    pub fn new(watch_root: &Path) -> Result<Self, VfsError> {
        // File notification streams can be noisy (for example, generated files
        // repeatedly rewritten by a build tool). Keep the producer callback
        // non-blocking and cap queued paths to avoid unbounded memory growth.
        const MAX_QUEUED_CHANGES: usize = 4096;
        let (tx, rx) = mpsc::sync_channel(MAX_QUEUED_CHANGES);
        let overflowed = Arc::new(AtomicBool::new(false));
        let callback_overflowed = Arc::clone(&overflowed);
        let mut watcher = notify::recommended_watcher(move |res: notify::Result<Event>| {
            if let Ok(event) = res {
                for path in event.paths {
                    if let Err(mpsc::TrySendError::Full(_)) = tx.try_send(path) {
                        callback_overflowed.store(true, Ordering::Release);
                    }
                }
            }
        })?;
        watcher.watch(watch_root, RecursiveMode::Recursive)?;
        Ok(Self {
            _watcher: watcher,
            rx,
            watch_root: watch_root.to_path_buf(),
            overflowed,
        })
    }

    /// Drains any pending changed paths without blocking.
    pub fn poll_changes(&self) -> Vec<PathBuf> {
        let mut out = Vec::new();
        if self.overflowed.swap(false, Ordering::AcqRel) {
            // The consumer should rescan the directory after overflow instead
            // of treating a partial event stream as complete.
            out.push(self.watch_root.clone());
        }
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
        super::safe_relative_path(path).ok()?;
        let c_path = CString::new(path).ok()?;
        let mut asset = mgr.open(&c_path)?;
        let size = asset.length();
        if size as u64 > super::MAX_ASSET_READ_BYTES {
            return None;
        }
        let mut buf = Vec::with_capacity(size);
        asset
            .take(super::MAX_ASSET_READ_BYTES + 1)
            .read_to_end(&mut buf)
            .ok()?;
        if buf.len() as u64 > super::MAX_ASSET_READ_BYTES {
            return None;
        }
        Some(buf)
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
                "fengine-vfs-{}-{id}",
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
    fn read_bytes_rejects_absolute_and_traversal_paths_in_both_separator_styles() {
        let dir = TestDir::new();
        let manager = VfsManager::new(&dir.0);

        for path in [
            "../outside.txt",
            r"..\outside.txt",
            "/outside.txt",
            r"C:\outside.txt",
            "assets/../../outside.txt",
        ] {
            assert!(manager.read_bytes(path).is_err(), "accepted {path:?}");
        }
    }

    #[test]
    fn read_bytes_rejects_symlinks_that_resolve_outside_the_project() {
        let project = TestDir::new();
        let outside = TestDir::new();
        std::fs::write(outside.0.join("secret.txt"), b"secret").unwrap();
        let link = project.0.join("outside");

        #[cfg(unix)]
        std::os::unix::fs::symlink(&outside.0, &link).unwrap();
        #[cfg(windows)]
        if std::os::windows::fs::symlink_dir(&outside.0, &link).is_err() {
            // Creating symlinks can require Developer Mode or elevated privileges.
            return;
        }

        let manager = VfsManager::new(&project.0);
        assert!(manager.read_bytes("outside/secret.txt").is_err());
    }

    #[test]
    fn read_file_reads_files_inside_the_project() {
        let dir = TestDir::new();
        std::fs::create_dir_all(dir.0.join("assets")).unwrap();
        std::fs::write(dir.0.join("assets/test.bin"), [0, 1, 255]).unwrap();
        let manager = VfsManager::new(&dir.0);

        assert_eq!(manager.read_file("assets/test.bin").unwrap(), [0, 1, 255]);
    }

    #[test]
    fn read_mmap_returns_a_snapshot_independent_of_later_file_changes() {
        let dir = TestDir::new();
        let file = dir.0.join("asset.bin");
        std::fs::write(&file, b"before").unwrap();
        let manager = VfsManager::new(&dir.0);

        let snapshot = manager.read_mmap(&file).unwrap();
        std::fs::write(&file, b"after!").unwrap();
        assert_eq!(&snapshot[..], b"before");
    }

    #[test]
    fn read_mmap_rejects_files_outside_the_project() {
        let project = TestDir::new();
        let outside = TestDir::new();
        let file = outside.0.join("secret.bin");
        std::fs::write(&file, b"secret").unwrap();
        let manager = VfsManager::new(&project.0);

        assert!(manager.read_mmap(&file).is_err());
    }

    #[test]
    fn read_mmap_supports_empty_files() {
        let dir = TestDir::new();
        let file = dir.0.join("empty.bin");
        std::fs::write(&file, b"").unwrap();
        let manager = VfsManager::new(&dir.0);

        let snapshot = manager.read_mmap(&file).unwrap();
        assert!(snapshot.is_empty());
    }

    #[test]
    fn scan_directory_rejects_roots_outside_the_project_and_skips_symlinks() {
        let project = TestDir::new();
        let outside = TestDir::new();
        std::fs::write(outside.0.join("secret.txt"), b"secret").unwrap();
        std::fs::write(project.0.join("inside.txt"), b"inside").unwrap();
        let link = project.0.join("outside-link");

        #[cfg(unix)]
        std::os::unix::fs::symlink(&outside.0, &link).unwrap();
        #[cfg(windows)]
        if std::os::windows::fs::symlink_dir(&outside.0, &link).is_err() {
            // Creating symlinks can require Developer Mode or elevated privileges.
            return;
        }

        let manager = VfsManager::new(&project.0);
        assert!(manager.scan_directory(&outside.0).is_empty());
        let entries = manager.scan_directory(&project.0);
        assert!(entries.iter().any(|entry| entry.name == "inside.txt"));
        assert!(entries.iter().all(|entry| entry.name != "outside-link"));
    }

    #[test]
    fn scan_directory_caps_large_fanout() {
        let dir = TestDir::new();
        for index in 0..(MAX_DIRECTORY_ENTRIES + 5) {
            std::fs::write(dir.0.join(format!("file-{index}")), b"").unwrap();
        }
        let manager = VfsManager::new(&dir.0);
        assert!(manager.scan_directory(&dir.0).len() <= MAX_DIRECTORY_ENTRIES);
    }
}
