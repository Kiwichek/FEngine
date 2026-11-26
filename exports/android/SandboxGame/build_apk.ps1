$ErrorActionPreference = "Stop"
cargo ndk -t arm64-v8a -o "C:\Users\Sasha\Desktop\FEngine\exports\android\SandboxGame\app\src/main\jniLibs" build --manifest-path "C:\Users\Sasha\Desktop\FEngine\Cargo.toml" -p fengine-player --lib --release --offline
Write-Host "Native .so built! Run 'gradle assembleRelease' in C:\Users\Sasha\Desktop\FEngine\exports\android\SandboxGame to package APK."
