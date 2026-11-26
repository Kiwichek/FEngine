# FEngine

Mobile & Desktop 3D Game Engine in Rust with a built-in Scene Editor.

## Stack
- **Windowing / Input:** `winit`
- **Graphics (RHI):** `ash` (Vulkan for Windows/Android), `objc2-metal` (Metal for iOS/macOS), `naga` (WGSL -> SPIR-V / MSL)
- **Math:** `glam`
- **Physics:** `rapier3d`
- **Audio:** `kira`
- **Scripting:** Luau (`mlua`)
- **3D Assets:** `gltf`
- **Editor UI:** `egui`, `egui_dock`, `transform-gizmo-egui`, `egui-snarl`, `rfd`
- **VFS & Hot-Reload:** `vfs`, `walkdir`, `notify`, `directories`, `memmap2`, `ndk`

All crates are vendored offline in `libs/`.

## Run
```powershell
cargo run -p fengine-editor --offline
```
