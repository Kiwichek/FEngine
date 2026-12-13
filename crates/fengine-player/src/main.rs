// Desktop binary entry point. On Android this binary is never used:
// the APK loads the cdylib (`libfengine_player.so`) whose entry point is
// `android_main()` in lib.rs.
#[cfg(not(target_os = "android"))]
fn main() {
    let root = fengine_player::resolve_project_root();
    fengine_player::run_player(root);
}

#[cfg(target_os = "android")]
fn main() {}
