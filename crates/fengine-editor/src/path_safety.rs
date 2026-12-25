use std::path::{Component, Path, PathBuf};

const MAX_HOT_RELOAD_SOURCE_BYTES: u64 = 1024 * 1024;

/// Parses a project-relative path while rejecting platform-specific absolute
/// paths, alternate data streams, and traversal components.
pub fn relative_path(rel: &str) -> Option<PathBuf> {
    let normalized = rel.replace('\\', "/");
    if normalized.is_empty()
        || normalized.starts_with('/')
        || normalized.contains(':')
        || normalized.contains('\0')
    {
        return None;
    }

    let path = Path::new(&normalized);
    if path
        .components()
        .all(|component| matches!(component, Component::Normal(_)))
    {
        Some(path.to_path_buf())
    } else {
        None
    }
}

/// Resolves a relative path under `base`, refusing existing symlink
/// components so later reads, writes, or removals cannot escape the tree.
pub fn safe_join(base: &Path, rel: &str) -> Option<PathBuf> {
    safe_join_path(base, &relative_path(rel)?)
}

/// Resolves a pre-parsed path beneath a project root, preserving non-UTF-8
/// names while rejecting absolute paths, traversal, and symlink components.
pub fn safe_join_path(base: &Path, rel_path: &Path) -> Option<PathBuf> {
    if rel_path.as_os_str().is_empty()
        || !rel_path
            .components()
            .all(|component| matches!(component, Component::Normal(_)))
    {
        return None;
    }

    let base_metadata = std::fs::symlink_metadata(base).ok()?;
    if base_metadata.file_type().is_symlink() || !base_metadata.is_dir() {
        return None;
    }
    let canonical_base = std::fs::canonicalize(base).ok()?;
    let mut path = canonical_base.clone();
    for component in rel_path.components() {
        let Component::Normal(name) = component else {
            return None;
        };
        path.push(name);
        match std::fs::symlink_metadata(&path) {
            Ok(metadata) if metadata.file_type().is_symlink() => return None,
            Ok(_) => {}
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
            Err(_) => return None,
        }
    }
    if path.exists() {
        let canonical_path = std::fs::canonicalize(&path).ok()?;
        if !canonical_path.starts_with(&canonical_base) {
            return None;
        }
    }
    Some(path)
}

/// Resolves an editor-selected child under the canonical project root.
/// The empty path is rejected so this cannot designate the root itself.
pub fn safe_project_path(root: &Path, rel_path: &Path) -> Option<PathBuf> {
    let canonical_root = canonical_project_root(root)?;
    safe_join_path(&canonical_root, rel_path)
}

pub fn canonical_project_root(root: &Path) -> Option<PathBuf> {
    let metadata = std::fs::symlink_metadata(root).ok()?;
    if metadata.file_type().is_symlink() || !metadata.is_dir() {
        return None;
    }
    let canonical_root = std::fs::canonicalize(root).ok()?;
    let canonical_metadata = std::fs::metadata(&canonical_root).ok()?;
    canonical_metadata.is_dir().then_some(canonical_root)
}

/// Revalidates a path retained from an asset scan. It must still be a
/// lexical child of the project root and every existing component must
/// remain free of symlinks.
pub fn safe_project_abs_path(root: &Path, candidate: &Path) -> Option<PathBuf> {
    let canonical_root = canonical_project_root(root)?;
    let rel_path = candidate
        .strip_prefix(root)
        .or_else(|_| candidate.strip_prefix(&canonical_root))
        .ok()?;
    if rel_path.as_os_str().is_empty() {
        return Some(canonical_root);
    }
    safe_join_path(&canonical_root, rel_path)
}

/// Resolves an existing project file immediately before use, requiring a
/// regular non-symlink file whose canonical location is still under root.
pub fn safe_project_regular_file(root: &Path, candidate: &Path) -> Option<PathBuf> {
    let path = safe_project_abs_path(root, candidate)?;
    let metadata = std::fs::symlink_metadata(&path).ok()?;
    if metadata.file_type().is_symlink() || !metadata.is_file() {
        return None;
    }
    let canonical_root = canonical_project_root(root)?;
    let canonical_path = std::fs::canonicalize(&path).ok()?;
    (canonical_path.starts_with(canonical_root) && canonical_path.is_file())
        .then_some(canonical_path)
}

/// Opens and reads a project file without following a replacement symlink at
/// the final path component. This closes the check-then-open gap for common
/// file-replacement attacks such as script hot reload.
pub fn read_project_regular_file(
    root: &Path,
    candidate: &Path,
) -> std::io::Result<(PathBuf, String)> {
    let path = safe_project_regular_file(root, candidate).ok_or_else(|| {
        std::io::Error::new(std::io::ErrorKind::PermissionDenied, "unsafe project file")
    })?;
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
    let mut file = options.open(&path)?;
    let metadata = file.metadata()?;
    if metadata.file_type().is_symlink() || !metadata.is_file() {
        return Err(std::io::Error::new(
            std::io::ErrorKind::PermissionDenied,
            "project file was replaced with a symlink or non-regular file",
        ));
    }
    if metadata.len() > MAX_HOT_RELOAD_SOURCE_BYTES {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "project file exceeds the 1 MiB size limit",
        ));
    }
    use std::io::Read;
    let mut contents = String::new();
    file.take(MAX_HOT_RELOAD_SOURCE_BYTES + 1)
        .read_to_string(&mut contents)?;
    if contents.len() as u64 > MAX_HOT_RELOAD_SOURCE_BYTES {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "project file exceeded the 1 MiB size limit while reading",
        ));
    }
    Ok((path, contents))
}

pub fn write_project_regular_file(
    root: &Path,
    candidate: &Path,
    contents: &[u8],
) -> std::io::Result<PathBuf> {
    let path = safe_project_abs_path(root, candidate).ok_or_else(|| {
        std::io::Error::new(std::io::ErrorKind::PermissionDenied, "unsafe project file")
    })?;
    let metadata = std::fs::symlink_metadata(&path)?;
    if metadata.file_type().is_symlink() || !metadata.is_file() {
        return Err(std::io::Error::new(
            std::io::ErrorKind::PermissionDenied,
            "project file is a symlink or non-regular file",
        ));
    }
    let mut options = std::fs::OpenOptions::new();
    options.write(true).create(true).truncate(true);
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
    let mut file = options.open(&path)?;
    if file.metadata()?.file_type().is_symlink() {
        return Err(std::io::Error::new(
            std::io::ErrorKind::PermissionDenied,
            "project file changed to a symlink",
        ));
    }
    use std::io::Write;
    file.write_all(contents)?;
    Ok(path)
}

pub fn create_project_directory(
    root: &Path,
    current_dir: &Path,
    name: &str,
) -> std::io::Result<PathBuf> {
    if !safe_file_name_component(name) {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "unsafe file name",
        ));
    }
    let current = safe_project_abs_path(root, current_dir).ok_or_else(|| {
        std::io::Error::new(
            std::io::ErrorKind::PermissionDenied,
            "unsafe project directory",
        )
    })?;
    if !std::fs::metadata(&current)?.is_dir() {
        return Err(std::io::Error::new(
            std::io::ErrorKind::NotADirectory,
            "project directory no longer exists",
        ));
    }
    let target = current.join(name);
    if safe_project_abs_path(root, &target).is_none() {
        return Err(std::io::Error::new(
            std::io::ErrorKind::PermissionDenied,
            "unsafe project path",
        ));
    }
    std::fs::create_dir(&target)?;
    Ok(target)
}

pub fn create_project_file(
    root: &Path,
    current_dir: &Path,
    name: &str,
    content: &[u8],
) -> std::io::Result<PathBuf> {
    if !safe_file_name_component(name) {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "unsafe file name",
        ));
    }
    let current = safe_project_abs_path(root, current_dir).ok_or_else(|| {
        std::io::Error::new(
            std::io::ErrorKind::PermissionDenied,
            "unsafe project directory",
        )
    })?;
    if !std::fs::metadata(&current)?.is_dir() {
        return Err(std::io::Error::new(
            std::io::ErrorKind::NotADirectory,
            "project directory no longer exists",
        ));
    }
    let target = current.join(name);
    if safe_project_abs_path(root, &target).is_none() {
        return Err(std::io::Error::new(
            std::io::ErrorKind::PermissionDenied,
            "unsafe project path",
        ));
    }
    use std::io::Write;
    let mut file = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&target)?;
    file.write_all(content)?;
    Ok(target)
}

pub fn delete_project_entry(
    root: &Path,
    candidate: &Path,
    expected_dir: bool,
) -> std::io::Result<()> {
    let target = safe_project_abs_path(root, candidate).ok_or_else(|| {
        std::io::Error::new(std::io::ErrorKind::PermissionDenied, "unsafe project path")
    })?;
    let canonical_root = canonical_project_root(root).ok_or_else(|| {
        std::io::Error::new(std::io::ErrorKind::PermissionDenied, "unsafe project root")
    })?;
    if target == canonical_root {
        return Err(std::io::Error::new(
            std::io::ErrorKind::PermissionDenied,
            "refusing to delete project root",
        ));
    }
    let metadata = std::fs::symlink_metadata(&target)?;
    if metadata.file_type().is_symlink() || metadata.is_dir() != expected_dir {
        return Err(std::io::Error::new(
            std::io::ErrorKind::PermissionDenied,
            "asset type changed since scan",
        ));
    }
    if expected_dir {
        std::fs::remove_dir_all(target)
    } else if metadata.is_file() {
        std::fs::remove_file(target)
    } else {
        Err(std::io::Error::new(
            std::io::ErrorKind::PermissionDenied,
            "refusing to delete special file",
        ))
    }
}

/// Checks a user-provided single path component for safe use as a project,
/// folder, or file name on Windows and Unix.
pub fn safe_file_name_component(name: &str) -> bool {
    if name.is_empty()
        || name.trim() != name
        || name == "."
        || name == ".."
        || name.ends_with('.')
        || name.ends_with(' ')
        || name
            .chars()
            .any(|c| c.is_control() || !(c.is_alphanumeric() || matches!(c, ' ' | '-' | '_' | '.')))
    {
        return false;
    }

    // Windows reserves these device names even when followed by an
    // extension (for example, `NUL.luau`).
    let stem = name.split('.').next().unwrap_or("").to_ascii_uppercase();
    if matches!(stem.as_str(), "CON" | "PRN" | "AUX" | "NUL")
        || ["COM", "LPT"].iter().any(|prefix| {
            stem.strip_prefix(prefix).is_some_and(|suffix| {
                matches!(
                    suffix,
                    "1" | "2" | "3" | "4" | "5" | "6" | "7" | "8" | "9" | "¹" | "²" | "³"
                )
            })
        })
    {
        return false;
    }

    // Require exactly one ordinary path component on the current platform.
    let mut components = Path::new(name).components();
    matches!(components.next(), Some(Component::Normal(_))) && components.next().is_none()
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
                "fengine-editor-path-safety-{}-{id}",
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
    fn relative_paths_reject_traversal_and_windows_streams() {
        assert!(relative_path("scenes/main.json").is_some());
        assert!(relative_path(r"scenes\main.json").is_some());
        for unsafe_path in [
            "",
            "../outside",
            r"scenes\..\outside",
            "/outside",
            "C:/outside",
            "asset.json:stream",
        ] {
            assert!(
                relative_path(unsafe_path).is_none(),
                "accepted {unsafe_path:?}"
            );
        }
    }

    #[test]
    fn safe_join_rejects_symlink_components_when_supported() {
        let dir = TestDir::new();
        let outside = dir.0.join("outside");
        let link = dir.0.join("link");
        let base = dir.0.join("base");
        std::fs::create_dir(&base).unwrap();
        std::fs::create_dir(&outside).unwrap();
        let target = outside.join("secret.txt");
        std::fs::write(&target, "secret").unwrap();

        #[cfg(unix)]
        let created = std::os::unix::fs::symlink(&outside, &link).is_ok();
        #[cfg(windows)]
        let created = std::os::windows::fs::symlink_dir(&outside, &link).is_ok();
        #[cfg(not(any(unix, windows)))]
        let created = false;

        if created {
            assert!(safe_join(&dir.0, "link/secret.txt").is_none());
        }
        assert!(safe_join(&base, "nested/file.txt").is_some());
    }

    #[test]
    fn safe_project_path_rechecks_replaced_directories() {
        let dir = TestDir::new();
        let root = dir.0.join("project");
        let outside = dir.0.join("outside");
        let stale_dir = root.join("assets");
        std::fs::create_dir_all(&stale_dir).unwrap();
        std::fs::create_dir_all(&outside).unwrap();

        #[cfg(unix)]
        let linked = {
            std::fs::remove_dir(&stale_dir).unwrap();
            std::os::unix::fs::symlink(&outside, &stale_dir).is_ok()
        };
        #[cfg(windows)]
        let linked = {
            std::fs::remove_dir(&stale_dir).unwrap();
            std::os::windows::fs::symlink_dir(&outside, &stale_dir).is_ok()
        };
        #[cfg(not(any(unix, windows)))]
        let linked = false;

        if linked {
            assert!(safe_project_path(&root, Path::new("assets/new.luau")).is_none());
        }
    }

    #[test]
    fn safe_project_abs_path_rejects_paths_outside_root_and_stale_symlinks() {
        let dir = TestDir::new();
        let root = dir.0.join("project");
        let outside = dir.0.join("outside");
        std::fs::create_dir_all(root.join("assets")).unwrap();
        std::fs::create_dir_all(&outside).unwrap();
        let inside_file = root.join("assets/file.luau");
        let outside_file = outside.join("file.luau");
        std::fs::write(&inside_file, "inside").unwrap();
        std::fs::write(&outside_file, "outside").unwrap();

        assert!(safe_project_abs_path(&root, &inside_file).is_some());
        assert!(safe_project_abs_path(&root, &outside_file).is_none());

        #[cfg(unix)]
        let linked = {
            std::fs::remove_dir_all(root.join("assets")).unwrap();
            std::os::unix::fs::symlink(&outside, root.join("assets")).is_ok()
        };
        #[cfg(windows)]
        let linked = {
            std::fs::remove_dir_all(root.join("assets")).unwrap();
            std::os::windows::fs::symlink_dir(&outside, root.join("assets")).is_ok()
        };
        #[cfg(not(any(unix, windows)))]
        let linked = false;
        if linked {
            assert!(safe_project_abs_path(&root, &inside_file).is_none());
        }
    }

    #[test]
    fn safe_project_path_rejects_a_replaced_project_root() {
        let dir = TestDir::new();
        let root = dir.0.join("project");
        let outside = dir.0.join("outside");
        std::fs::create_dir(&root).unwrap();
        std::fs::create_dir(&outside).unwrap();

        #[cfg(unix)]
        let linked = {
            std::fs::remove_dir(&root).unwrap();
            std::os::unix::fs::symlink(&outside, &root).is_ok()
        };
        #[cfg(windows)]
        let linked = {
            std::fs::remove_dir(&root).unwrap();
            std::os::windows::fs::symlink_dir(&outside, &root).is_ok()
        };
        #[cfg(not(any(unix, windows)))]
        let linked = false;

        if linked {
            assert!(safe_project_path(&root, Path::new("new.luau")).is_none());
            assert!(safe_project_abs_path(&root, &root.join("new.luau")).is_none());
        }
    }

    #[test]
    fn asset_creation_and_delete_revalidate_stale_directories() {
        let dir = TestDir::new();
        let root = dir.0.join("project");
        let outside = dir.0.join("outside");
        let current = root.join("assets");
        std::fs::create_dir_all(&current).unwrap();
        std::fs::create_dir_all(&outside).unwrap();
        let outside_file = outside.join("keep.txt");
        std::fs::write(&outside_file, "keep").unwrap();

        #[cfg(unix)]
        let linked = {
            std::fs::remove_dir(&current).unwrap();
            std::os::unix::fs::symlink(&outside, &current).is_ok()
        };
        #[cfg(windows)]
        let linked = {
            std::fs::remove_dir(&current).unwrap();
            std::os::windows::fs::symlink_dir(&outside, &current).is_ok()
        };
        #[cfg(not(any(unix, windows)))]
        let linked = false;

        if linked {
            assert!(create_project_directory(&root, &current, "new-folder").is_err());
            assert!(create_project_file(&root, &current, "new.luau", b"code").is_err());
            assert!(delete_project_entry(&root, &current.join("keep.txt"), false).is_err());
            assert!(outside_file.exists());
        }
    }

    #[test]
    fn asset_delete_rejects_entries_replaced_with_symlinks_or_files() {
        let dir = TestDir::new();
        let root = dir.0.join("project");
        let assets = root.join("assets");
        let outside = dir.0.join("outside");
        std::fs::create_dir_all(&assets).unwrap();
        std::fs::create_dir_all(&outside).unwrap();
        let stale_dir = assets.join("folder");
        std::fs::create_dir(&stale_dir).unwrap();
        std::fs::remove_dir(&stale_dir).unwrap();
        std::fs::write(&stale_dir, "replacement file").unwrap();
        assert!(delete_project_entry(&root, &stale_dir, true).is_err());

        let outside_file = outside.join("keep.txt");
        std::fs::write(&outside_file, "keep").unwrap();
        let stale_file = assets.join("stale.txt");
        #[cfg(unix)]
        let linked = std::os::unix::fs::symlink(&outside_file, &stale_file).is_ok();
        #[cfg(windows)]
        let linked = std::os::windows::fs::symlink_file(&outside_file, &stale_file).is_ok();
        #[cfg(not(any(unix, windows)))]
        let linked = false;
        if linked {
            assert!(delete_project_entry(&root, &stale_file, false).is_err());
            assert!(outside_file.exists());
        }
    }

    #[test]
    fn regular_file_revalidation_rejects_replaced_script_symlink() {
        let dir = TestDir::new();
        let root = dir.0.join("project");
        let outside = dir.0.join("outside.luau");
        let script = root.join("scripts/main.luau");
        std::fs::create_dir_all(script.parent().unwrap()).unwrap();
        std::fs::write(&script, "inside").unwrap();
        std::fs::write(&outside, "outside").unwrap();
        assert!(safe_project_regular_file(&root, &script).is_some());
        std::fs::remove_file(&script).unwrap();

        #[cfg(unix)]
        let linked = std::os::unix::fs::symlink(&outside, &script).is_ok();
        #[cfg(windows)]
        let linked = std::os::windows::fs::symlink_file(&outside, &script).is_ok();
        #[cfg(not(any(unix, windows)))]
        let linked = false;

        if linked {
            assert!(safe_project_regular_file(&root, &script).is_none());
            assert!(read_project_regular_file(&root, &script).is_err());
            assert_eq!(std::fs::read_to_string(&outside).unwrap(), "outside");
        }
    }

    #[test]
    fn project_file_reader_accepts_regular_files() {
        let dir = TestDir::new();
        let root = dir.0.join("project");
        let script = root.join("scripts/main.luau");
        std::fs::create_dir_all(script.parent().unwrap()).unwrap();
        std::fs::write(&script, "return 42").unwrap();
        let (resolved, contents) = read_project_regular_file(&root, &script).unwrap();
        assert!(resolved.starts_with(std::fs::canonicalize(&root).unwrap()));
        assert_eq!(contents, "return 42");
    }

    #[test]
    fn project_file_writer_rejects_replaced_symlink() {
        let dir = TestDir::new();
        let root = dir.0.join("project");
        let file = root.join("project.fproj");
        let outside = dir.0.join("outside.fproj");
        std::fs::create_dir_all(&root).unwrap();
        std::fs::write(&file, "inside").unwrap();
        std::fs::write(&outside, "outside").unwrap();
        std::fs::remove_file(&file).unwrap();
        #[cfg(unix)]
        let linked = std::os::unix::fs::symlink(&outside, &file).is_ok();
        #[cfg(windows)]
        let linked = std::os::windows::fs::symlink_file(&outside, &file).is_ok();
        #[cfg(not(any(unix, windows)))]
        let linked = false;
        if linked {
            assert!(write_project_regular_file(&root, &file, b"changed").is_err());
            assert_eq!(std::fs::read_to_string(outside).unwrap(), "outside");
        }
    }

    #[test]
    fn file_name_components_reject_traversal_and_code_injection_characters() {
        for safe in ["My Game", "scene_01.fscene.json", "Игра-2"] {
            assert!(safe_file_name_component(safe), "rejected {safe:?}");
        }
        for unsafe_name in [
            "",
            ".",
            "..",
            "../outside",
            "name\\other",
            "x\"; code",
            "NUL.luau",
            "name.",
            " name",
        ] {
            assert!(
                !safe_file_name_component(unsafe_name),
                "accepted {unsafe_name:?}"
            );
        }
    }
}
