use std::path::PathBuf;

fn main() {
    let exe_dir = std::env::current_exe()
        .ok()
        .and_then(|p| p.parent().map(PathBuf::from))
        .unwrap_or_else(|| PathBuf::from("."));

    let root = if exe_dir.join("project.fproj").exists() {
        exe_dir
    } else {
        std::env::current_dir().unwrap_or(exe_dir)
    };

    fengine_player::run_player(root);
}
