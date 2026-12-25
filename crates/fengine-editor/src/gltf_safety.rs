use std::path::{Path, PathBuf};

use gltf::{buffer, image, Gltf};

const MAX_GLTF_FILE_BYTES: u64 = 64 * 1024 * 1024;
const MAX_GLTF_RESOURCE_BYTES: u64 = 64 * 1024 * 1024;
const MAX_GLTF_TOTAL_RESOURCE_BYTES: u64 = 128 * 1024 * 1024;
const MAX_IMAGE_PIXELS: u64 = 16 * 1024 * 1024;
const MAX_TOTAL_IMAGE_PIXELS: u64 = 32 * 1024 * 1024;
const MAX_IMAGE_DIMENSION: u32 = 16_384;
const MAX_GLTF_OBJECTS: usize = 100_000;
const MAX_GLTF_PRIMITIVES: usize = 65_536;

/// Checks the model and every URI-backed buffer/image before handing it to
/// glTF import code that reads and allocates the resource contents.
pub fn preflight_gltf_resources(model_path: &Path, project_root: &Path) -> Result<(), String> {
    let (model, allowed_root) = resolve_project_model_path(model_path, project_root)?;
    let model_bytes = read_regular_file_bounded(&model, MAX_GLTF_FILE_BYTES)
        .map_err(|error| format!("read model {}: {error}", model.display()))?;
    let gltf = Gltf::from_slice(&model_bytes)
        .map_err(|error| format!("parse glTF {}: {error}", model.display()))?;
    if gltf.document.buffers().take(MAX_GLTF_OBJECTS + 1).count() > MAX_GLTF_OBJECTS
        || gltf.document.images().take(MAX_GLTF_OBJECTS + 1).count() > MAX_GLTF_OBJECTS
        || gltf.document.nodes().take(MAX_GLTF_OBJECTS + 1).count() > MAX_GLTF_OBJECTS
        || gltf.document.meshes().take(MAX_GLTF_OBJECTS + 1).count() > MAX_GLTF_OBJECTS
        || gltf.document.accessors().take(MAX_GLTF_OBJECTS + 1).count() > MAX_GLTF_OBJECTS
    {
        return Err("glTF document exceeds an object-count limit".into());
    }
    let mut primitive_count = 0usize;
    for mesh in gltf.document.meshes() {
        primitive_count = primitive_count
            .checked_add(mesh.primitives().take(MAX_GLTF_PRIMITIVES + 1).count())
            .ok_or_else(|| "glTF primitive count overflow".to_string())?;
        if primitive_count > MAX_GLTF_PRIMITIVES {
            return Err("glTF document exceeds the primitive-count limit".into());
        }
    }
    let mut total = 0u64;
    let mut total_image_pixels = 0u64;

    for item in gltf.document.buffers() {
        if let buffer::Source::Uri(uri) = item.source() {
            add_uri_size(
                &model,
                &allowed_root,
                uri,
                "buffer",
                &mut total,
                &mut total_image_pixels,
            )?;
        }
    }
    for item in gltf.document.images() {
        match item.source() {
            image::Source::Uri { uri, .. } => {
                add_uri_size(
                    &model,
                    &allowed_root,
                    uri,
                    "image",
                    &mut total,
                    &mut total_image_pixels,
                )?;
            }
            image::Source::View { view, .. } => {
                let pixels = inspect_image_view(&gltf, &model, &allowed_root, &view)?;
                add_image_pixels(&mut total_image_pixels, pixels)?;
            }
            image::Source::Invalid => {
                return Err("glTF image has no usable URI or buffer view".into());
            }
        }
    }

    Ok(())
}

/// Resolves an explicit file-picker selection. Relative paths are still
/// constrained to the project; absolute selections are allowed and then
/// canonicalized so callers can grant access to that exact selected model.
pub fn resolve_editor_model_path(
    model_path: &Path,
    project_root: &Path,
) -> Result<PathBuf, String> {
    let root = crate::path_safety::canonical_project_root(project_root)
        .ok_or_else(|| format!("unsafe or missing project root {}", project_root.display()))?;
    let candidate = if model_path.is_absolute() {
        model_path.to_path_buf()
    } else {
        let rel = model_path
            .to_str()
            .and_then(crate::path_safety::relative_path)
            .ok_or_else(|| format!("unsafe relative glTF path: {}", model_path.display()))?;
        root.join(rel)
    };
    let resolved = std::fs::canonicalize(&candidate)
        .map_err(|error| format!("resolve model {}: {error}", candidate.display()))?;
    if !std::fs::metadata(&resolved).is_ok_and(|metadata| metadata.is_file()) {
        return Err(format!(
            "glTF model is not a regular file: {}",
            resolved.display()
        ));
    }
    Ok(resolved)
}

/// Preflight for an explicit selection. The referenced buffers and images
/// remain confined to the project root, or to the selected external model's
/// directory when the model itself is outside the project.
pub fn preflight_gltf_editor_model(model_path: &Path, project_root: &Path) -> Result<(), String> {
    let root = crate::path_safety::canonical_project_root(project_root)
        .ok_or_else(|| format!("unsafe or missing project root {}", project_root.display()))?;
    let model = resolve_editor_model_path(model_path, &root)?;
    let allowed_root = if model.starts_with(&root) {
        root
    } else {
        model
            .parent()
            .ok_or_else(|| "external glTF model has no parent directory".to_string())?
            .to_path_buf()
    };
    preflight_gltf_resources(&model, &allowed_root)
}

fn inspect_image_view(
    gltf: &Gltf,
    model: &Path,
    allowed_root: &Path,
    view: &gltf::buffer::View<'_>,
) -> Result<u64, String> {
    let buffer = view.buffer();
    match buffer.source() {
        buffer::Source::Bin => {
            let data = gltf
                .blob
                .as_deref()
                .ok_or_else(|| "glTF image buffer view has no GLB binary payload".to_string())?;
            image_view_pixels(data, view)
        }
        buffer::Source::Uri(uri) if uri.starts_with("data:") => {
            let size = data_uri_decoded_size(uri)?;
            if size > MAX_GLTF_RESOURCE_BYTES {
                return Err(format!(
                    "glTF image buffer exceeds the {} MiB size limit",
                    MAX_GLTF_RESOURCE_BYTES / (1024 * 1024)
                ));
            }
            let bytes = decode_data_uri(uri)?;
            image_view_pixels(&bytes, view)
        }
        buffer::Source::Uri(uri) => {
            let path = resolve_resource_path(model, allowed_root, uri, "buffer")?;
            let bytes = read_regular_file_bounded(&path, MAX_GLTF_RESOURCE_BYTES)
                .map_err(|error| format!("read glTF image buffer {}: {error}", path.display()))?;
            image_view_pixels(&bytes, view)
        }
    }
}

fn image_view_pixels(data: &[u8], view: &gltf::buffer::View<'_>) -> Result<u64, String> {
    let start = view.offset();
    let end = start
        .checked_add(view.length())
        .ok_or_else(|| "glTF image view range overflow".to_string())?;
    let image = data
        .get(start..end)
        .ok_or_else(|| "glTF image view is outside its buffer".to_string())?;
    validate_image_dimensions(image)
}

/// Resolves scene references to a canonical regular model under the active
/// project root. Absolute scene paths are allowed only when they canonicalize
/// inside that root; portable relative forward-slash paths work on Windows.
pub fn resolve_project_model_path(
    model_path: &Path,
    project_root: &Path,
) -> Result<(PathBuf, PathBuf), String> {
    let allowed_root = crate::path_safety::canonical_project_root(project_root)
        .ok_or_else(|| format!("unsafe or missing project root {}", project_root.display()))?;
    let candidate = if model_path.is_absolute() {
        model_path.to_path_buf()
    } else {
        let raw = model_path
            .to_str()
            .ok_or_else(|| "glTF model path is not valid Unicode".to_string())?;
        let relative = crate::path_safety::relative_path(raw)
            .ok_or_else(|| format!("unsafe relative glTF model path: {}", model_path.display()))?;
        allowed_root.join(relative)
    };
    let model = std::fs::canonicalize(&candidate)
        .map_err(|error| format!("resolve model {}: {error}", candidate.display()))?;
    let metadata = std::fs::metadata(&model)
        .map_err(|error| format!("inspect model {}: {error}", model.display()))?;
    if !model.starts_with(&allowed_root) || !metadata.is_file() {
        return Err(format!(
            "glTF model is outside the project or not a regular file: {}",
            model.display()
        ));
    }
    Ok((model, allowed_root))
}

fn add_uri_size(
    model: &Path,
    allowed_root: &Path,
    uri: &str,
    kind: &str,
    total: &mut u64,
    total_image_pixels: &mut u64,
) -> Result<(), String> {
    let size = if uri.starts_with("data:") {
        let size = data_uri_decoded_size(uri)?;
        if size > MAX_GLTF_RESOURCE_BYTES {
            return Err(format!(
                "glTF {kind} exceeds the {} MiB size limit ({size} bytes)",
                MAX_GLTF_RESOURCE_BYTES / (1024 * 1024)
            ));
        }
        if kind == "image" {
            let bytes = decode_data_uri(uri)?;
            add_image_pixels(total_image_pixels, validate_image_dimensions(&bytes)?)?;
        }
        size
    } else if uri.contains(':') && !uri.starts_with("file:") {
        // Keep parity with the importer, which leaves unsupported URI schemes
        // to gltf-rs (they do not cause local filesystem reads).
        0
    } else {
        let path = resolve_resource_path(model, allowed_root, uri, kind)?;
        let metadata = std::fs::metadata(&path)
            .map_err(|error| format!("inspect glTF {kind} {}: {error}", path.display()))?;
        if !metadata.is_file() {
            return Err(format!(
                "glTF {kind} is not a regular file: {}",
                path.display()
            ));
        }
        let resource_size = metadata.len();
        if kind == "image" {
            if resource_size > MAX_GLTF_RESOURCE_BYTES {
                return Err(format!(
                    "glTF image exceeds the {} MiB size limit",
                    MAX_GLTF_RESOURCE_BYTES / (1024 * 1024)
                ));
            }
            let bytes = read_regular_file_bounded(&path, MAX_GLTF_RESOURCE_BYTES)
                .map_err(|error| format!("read glTF image {}: {error}", path.display()))?;
            add_image_pixels(total_image_pixels, validate_image_dimensions(&bytes)?)?;
        }
        resource_size
    };

    if size > MAX_GLTF_RESOURCE_BYTES {
        return Err(format!(
            "glTF {kind} exceeds the {} MiB size limit ({size} bytes)",
            MAX_GLTF_RESOURCE_BYTES / (1024 * 1024)
        ));
    }
    *total = total
        .checked_add(size)
        .ok_or_else(|| "glTF resource size overflow".to_string())?;
    if *total > MAX_GLTF_TOTAL_RESOURCE_BYTES {
        return Err(format!(
            "glTF external resources exceed the {} MiB total size limit",
            MAX_GLTF_TOTAL_RESOURCE_BYTES / (1024 * 1024)
        ));
    }
    Ok(())
}

fn resolve_resource_path(
    model: &Path,
    allowed_root: &Path,
    uri: &str,
    kind: &str,
) -> Result<PathBuf, String> {
    let model_dir = model
        .parent()
        .ok_or_else(|| "glTF model has no parent directory".to_string())?;
    let file_uri_path = uri
        .strip_prefix("file://")
        .or_else(|| uri.strip_prefix("file:"));
    let decoded;
    let raw_path = if let Some(path) = file_uri_path {
        decoded = percent_decode(path)
            .map_err(|error| format!("invalid encoded glTF {kind} file URI {uri:?}: {error}"))?;
        decoded.as_str()
    } else {
        decoded = percent_decode(uri)
            .map_err(|error| format!("invalid encoded glTF {kind} URI {uri:?}: {error}"))?;
        decoded.as_str()
    };
    let requested = Path::new(raw_path);
    let candidate = if requested.is_absolute() {
        requested.to_path_buf()
    } else {
        model_dir.join(requested)
    };
    let path = std::fs::canonicalize(&candidate)
        .map_err(|error| format!("resolve glTF {kind} {}: {error}", candidate.display()))?;
    if !path.starts_with(allowed_root) {
        return Err(format!(
            "glTF {kind} escapes its project root: {}",
            path.display()
        ));
    }
    Ok(path)
}

fn read_regular_file_bounded(path: &Path, max_bytes: u64) -> std::io::Result<Vec<u8>> {
    use std::io::Read;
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
    let mut file = options.open(path)?;
    let metadata = file.metadata()?;
    if metadata.file_type().is_symlink() || !metadata.is_file() {
        return Err(std::io::Error::new(
            std::io::ErrorKind::PermissionDenied,
            "resource is a symlink or non-regular file",
        ));
    }
    if metadata.len() > max_bytes {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!("resource exceeds {max_bytes} bytes"),
        ));
    }
    let capacity = usize::try_from(metadata.len()).unwrap_or(0);
    let mut bytes = Vec::with_capacity(capacity);
    file.take(max_bytes + 1).read_to_end(&mut bytes)?;
    if bytes.len() as u64 > max_bytes {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!("resource grew beyond {max_bytes} bytes while reading"),
        ));
    }
    Ok(bytes)
}

fn decode_data_uri(uri: &str) -> Result<Vec<u8>, String> {
    let (metadata, payload) = uri
        .split_once(',')
        .ok_or_else(|| "malformed glTF data URI".to_string())?;
    if metadata.ends_with(";base64") {
        decode_base64(payload)
    } else {
        percent_decode_bytes(payload.as_bytes())
    }
}

fn percent_decode(value: &str) -> Result<String, String> {
    String::from_utf8(percent_decode_bytes(value.as_bytes())?)
        .map_err(|error| format!("decoded URI is not UTF-8: {error}"))
}

fn percent_decode_bytes(value: &[u8]) -> Result<Vec<u8>, String> {
    let mut decoded = Vec::with_capacity(value.len());
    let mut i = 0;
    while i < value.len() {
        if value[i] == b'%' {
            let high = *value
                .get(i + 1)
                .ok_or_else(|| "truncated percent escape".to_string())?;
            let low = *value
                .get(i + 2)
                .ok_or_else(|| "truncated percent escape".to_string())?;
            decoded.push((hex_digit(high)? << 4) | hex_digit(low)?);
            i += 3;
        } else {
            decoded.push(value[i]);
            i += 1;
        }
    }
    Ok(decoded)
}

fn hex_digit(byte: u8) -> Result<u8, String> {
    match byte {
        b'0'..=b'9' => Ok(byte - b'0'),
        b'a'..=b'f' => Ok(byte - b'a' + 10),
        b'A'..=b'F' => Ok(byte - b'A' + 10),
        _ => Err("invalid percent escape".to_string()),
    }
}

fn decode_base64(payload: &str) -> Result<Vec<u8>, String> {
    let mut out = Vec::with_capacity(payload.len().saturating_mul(3) / 4);
    let mut accumulator = 0u32;
    let mut bits = 0u8;
    let mut saw_padding = false;
    let mut padding = 0usize;
    for byte in payload.bytes() {
        if byte == b'=' {
            saw_padding = true;
            padding += 1;
            continue;
        }
        if saw_padding {
            return Err("base64 data appears after padding".to_string());
        }
        let value = match byte {
            b'A'..=b'Z' => byte - b'A',
            b'a'..=b'z' => byte - b'a' + 26,
            b'0'..=b'9' => byte - b'0' + 52,
            b'+' => 62,
            b'/' => 63,
            _ => return Err("invalid base64 character".to_string()),
        };
        accumulator = (accumulator << 6) | u32::from(value);
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push(((accumulator >> bits) & 0xff) as u8);
            // Keep only the not-yet-emitted low bits to avoid stale high
            // bits affecting the next decoded byte.
            accumulator &= (1u32 << bits) - 1;
        }
    }
    if payload.len() % 4 != 0
        || padding > 2
        || (padding == 0 && bits != 0)
        || (padding == 1 && bits != 2)
        || (padding == 2 && bits != 4)
        || (bits > 0 && accumulator & ((1u32 << bits) - 1) != 0)
    {
        return Err("invalid base64 padding or trailing bits".to_string());
    }
    Ok(out)
}

fn validate_image_dimensions(bytes: &[u8]) -> Result<u64, String> {
    let (width, height) = image_header_dimensions(bytes)
        .ok_or_else(|| "unsupported or malformed glTF image header".to_string())?;
    let pixels = u64::from(width)
        .checked_mul(u64::from(height))
        .ok_or_else(|| "glTF image dimensions overflow".to_string())?;
    if width > MAX_IMAGE_DIMENSION || height > MAX_IMAGE_DIMENSION || pixels > MAX_IMAGE_PIXELS {
        return Err(format!(
            "glTF image dimensions {width}x{height} exceed the editor limit (max {MAX_IMAGE_DIMENSION} per side and {MAX_IMAGE_PIXELS} pixels)"
        ));
    }
    Ok(pixels)
}

fn add_image_pixels(total: &mut u64, pixels: u64) -> Result<(), String> {
    *total = total
        .checked_add(pixels)
        .ok_or_else(|| "glTF image pixel count overflow".to_string())?;
    if *total > MAX_TOTAL_IMAGE_PIXELS {
        return Err(format!(
            "glTF images exceed the total decoded pixel limit of {MAX_TOTAL_IMAGE_PIXELS}"
        ));
    }
    Ok(())
}

fn image_header_dimensions(bytes: &[u8]) -> Option<(u32, u32)> {
    const PNG_SIGNATURE: &[u8; 8] = b"\x89PNG\r\n\x1a\n";
    if bytes.starts_with(PNG_SIGNATURE) {
        if bytes.len() < 24 || &bytes[12..16] != b"IHDR" {
            return None;
        }
        return Some((
            u32::from_be_bytes(bytes[16..20].try_into().ok()?),
            u32::from_be_bytes(bytes[20..24].try_into().ok()?),
        ));
    }

    if !bytes.starts_with(&[0xff, 0xd8]) {
        return None;
    }
    let mut i = 2usize;
    while i < bytes.len() {
        if bytes[i] != 0xff {
            i += 1;
            continue;
        }
        while i < bytes.len() && bytes[i] == 0xff {
            i += 1;
        }
        let marker = *bytes.get(i)?;
        i += 1;
        if marker == 0xd9 || marker == 0xda {
            break;
        }
        if marker == 0x01 || (0xd0..=0xd7).contains(&marker) {
            continue;
        }
        let length = usize::from(u16::from_be_bytes(bytes.get(i..i + 2)?.try_into().ok()?));
        if length < 2 {
            return None;
        }
        let segment_end = i.checked_add(length)?;
        if segment_end > bytes.len() {
            return None;
        }
        if matches!(
            marker,
            0xc0 | 0xc1
                | 0xc2
                | 0xc3
                | 0xc5
                | 0xc6
                | 0xc7
                | 0xc9
                | 0xca
                | 0xcb
                | 0xcd
                | 0xce
                | 0xcf
        ) {
            if length < 7 {
                return None;
            }
            let height = u32::from(u16::from_be_bytes(
                bytes.get(i + 3..i + 5)?.try_into().ok()?,
            ));
            let width = u32::from(u16::from_be_bytes(
                bytes.get(i + 5..i + 7)?.try_into().ok()?,
            ));
            return Some((width, height));
        }
        i = segment_end;
    }
    None
}

fn data_uri_decoded_size(uri: &str) -> Result<u64, String> {
    let (metadata, payload) = uri
        .split_once(',')
        .ok_or_else(|| "malformed glTF data URI".to_string())?;
    let payload_len = payload.len() as u64;
    if metadata.ends_with(";base64") {
        // Upper bound without decoding or allocating. The padding characters
        // only make this estimate more conservative.
        payload_len
            .checked_mul(3)
            .and_then(|value| value.checked_add(3))
            .map(|value| value / 4)
            .ok_or_else(|| "glTF data URI size overflow".to_string())
    } else {
        // Percent escapes expand the text representation, so encoded byte
        // length is an upper bound on the decoded payload.
        Ok(payload_len)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicUsize, Ordering};

    static NEXT_TEST_DIR: AtomicUsize = AtomicUsize::new(0);

    struct TestDir(PathBuf);

    impl TestDir {
        fn new() -> Self {
            let id = NEXT_TEST_DIR.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!(
                "fengine-editor-gltf-safety-{}-{id}",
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
    fn rejects_oversized_external_resource_before_import() {
        let dir = TestDir::new();
        let model = dir.0.join("oversized.gltf");
        let resource = dir.0.join("large.bin");
        std::fs::File::create(&resource)
            .unwrap()
            .set_len(MAX_GLTF_RESOURCE_BYTES + 1)
            .unwrap();
        std::fs::write(
            &model,
            r#"{"asset":{"version":"2.0"},"buffers":[{"uri":"large.bin","byteLength":1}]}"#,
        )
        .unwrap();

        let error = preflight_gltf_resources(&model, &dir.0).unwrap_err();
        assert!(error.contains("buffer exceeds"), "{error}");
    }

    #[test]
    fn rejects_oversized_external_image_before_import() {
        let dir = TestDir::new();
        let model = dir.0.join("oversized-image.gltf");
        std::fs::File::create(dir.0.join("large.png"))
            .unwrap()
            .set_len(MAX_GLTF_RESOURCE_BYTES + 1)
            .unwrap();
        std::fs::write(
            &model,
            r#"{"asset":{"version":"2.0"},"images":[{"uri":"large.png","mimeType":"image/png"}]}"#,
        )
        .unwrap();

        let error = preflight_gltf_resources(&model, &dir.0).unwrap_err();
        assert!(error.contains("image exceeds"), "{error}");
    }

    #[test]
    fn rejects_total_external_resource_size_over_limit() {
        let dir = TestDir::new();
        let model = dir.0.join("total.gltf");
        for name in ["one.bin", "two.bin", "three.bin"] {
            std::fs::File::create(dir.0.join(name))
                .unwrap()
                .set_len(48 * 1024 * 1024)
                .unwrap();
        }
        std::fs::write(
            &model,
            r#"{"asset":{"version":"2.0"},"buffers":[{"uri":"one.bin","byteLength":1},{"uri":"two.bin","byteLength":1},{"uri":"three.bin","byteLength":1}]}"#,
        )
        .unwrap();

        let error = preflight_gltf_resources(&model, &dir.0).unwrap_err();
        assert!(error.contains("total size limit"), "{error}");
    }

    #[test]
    fn enforces_decoded_base64_data_uri_size_bound() {
        let below = format!("data:application/octet-stream;base64,{}", "A".repeat(100));
        let above = format!(
            "data:application/octet-stream;base64,{}",
            "A".repeat((MAX_GLTF_RESOURCE_BYTES as usize / 3 * 4) + 16)
        );
        assert!(data_uri_decoded_size(&below).unwrap() <= MAX_GLTF_RESOURCE_BYTES);
        assert!(data_uri_decoded_size(&above).unwrap() > MAX_GLTF_RESOURCE_BYTES);
        assert_eq!(decode_base64("aGVsbG8=").unwrap(), b"hello");
        assert_eq!(decode_base64("YWJjZGVmZ2g=").unwrap(), b"abcdefgh");
        assert!(decode_base64("ab==").is_err());
        assert_eq!(
            percent_decode("assets/my%20model.gltf").unwrap(),
            "assets/my model.gltf"
        );
    }

    #[test]
    fn rejects_oversized_image_dimensions_without_decoding_pixels() {
        let mut png = vec![0u8; 24];
        png[..8].copy_from_slice(b"\x89PNG\r\n\x1a\n");
        png[8..12].copy_from_slice(&13u32.to_be_bytes());
        png[12..16].copy_from_slice(b"IHDR");
        png[16..20].copy_from_slice(&100_000u32.to_be_bytes());
        png[20..24].copy_from_slice(&100_000u32.to_be_bytes());
        let error = validate_image_dimensions(&png).unwrap_err();
        assert!(error.contains("dimensions"), "{error}");
    }

    #[test]
    fn preflight_rejects_oversized_glb_image_view_dimensions() {
        let dir = TestDir::new();
        let model = dir.0.join("large-image.glb");
        let mut json = serde_json::json!({
            "asset": {"version": "2.0"},
            "buffers": [{"byteLength": 24}],
            "bufferViews": [{"buffer": 0, "byteOffset": 0, "byteLength": 24}],
            "images": [{"bufferView": 0, "mimeType": "image/png"}]
        })
        .to_string()
        .into_bytes();
        while json.len() % 4 != 0 {
            json.push(b' ');
        }
        let mut png = vec![0u8; 24];
        png[..8].copy_from_slice(b"\x89PNG\r\n\x1a\n");
        png[8..12].copy_from_slice(&13u32.to_be_bytes());
        png[12..16].copy_from_slice(b"IHDR");
        png[16..20].copy_from_slice(&100_000u32.to_be_bytes());
        png[20..24].copy_from_slice(&100_000u32.to_be_bytes());

        let total_len = 12 + 8 + json.len() + 8 + png.len();
        let mut glb = Vec::with_capacity(total_len);
        glb.extend_from_slice(b"glTF");
        glb.extend_from_slice(&2u32.to_le_bytes());
        glb.extend_from_slice(&(total_len as u32).to_le_bytes());
        glb.extend_from_slice(&(json.len() as u32).to_le_bytes());
        glb.extend_from_slice(&0x4e4f_534au32.to_le_bytes());
        glb.extend_from_slice(&json);
        glb.extend_from_slice(&(png.len() as u32).to_le_bytes());
        glb.extend_from_slice(&0x004e_4942u32.to_le_bytes());
        glb.extend_from_slice(&png);
        std::fs::write(&model, glb).unwrap();

        let error = preflight_gltf_resources(&model, &dir.0).unwrap_err();
        assert!(error.contains("dimensions"), "{error}");
    }

    #[test]
    fn reads_normal_png_and_jpeg_dimensions_from_headers() {
        let mut png = vec![0u8; 24];
        png[..8].copy_from_slice(b"\x89PNG\r\n\x1a\n");
        png[8..12].copy_from_slice(&13u32.to_be_bytes());
        png[12..16].copy_from_slice(b"IHDR");
        png[16..20].copy_from_slice(&1024u32.to_be_bytes());
        png[20..24].copy_from_slice(&768u32.to_be_bytes());
        assert_eq!(image_header_dimensions(&png), Some((1024, 768)));

        // SOI, baseline SOF0 marker, segment length, precision, height, width.
        let jpeg = [
            0xff, 0xd8, 0xff, 0xc0, 0x00, 0x11, 0x08, 0x00, 0x03, 0x00, 0x04, 0x03, 0x01, 0x11,
            0x00, 0x02, 0x11, 0x01, 0x03, 0x11, 0x01,
        ];
        assert_eq!(image_header_dimensions(&jpeg), Some((4, 3)));
    }

    #[test]
    fn ordinary_small_external_buffer_passes_preflight() {
        let dir = TestDir::new();
        let model = dir.0.join("small.gltf");
        std::fs::write(dir.0.join("small.bin"), [0u8; 16]).unwrap();
        std::fs::write(
            &model,
            r#"{"asset":{"version":"2.0"},"buffers":[{"uri":"small.bin","byteLength":16}]}"#,
        )
        .unwrap();
        assert!(preflight_gltf_resources(&model, &dir.0).is_ok());
    }

    #[test]
    fn rejects_model_outside_active_project_root() {
        let dir = TestDir::new();
        let project = dir.0.join("project");
        let outside = dir.0.join("outside");
        std::fs::create_dir(&project).unwrap();
        std::fs::create_dir(&outside).unwrap();
        let model = outside.join("outside.gltf");
        std::fs::write(&model, r#"{"asset":{"version":"2.0"}}"#).unwrap();

        let error = preflight_gltf_resources(&model, &project).unwrap_err();
        assert!(error.contains("outside the project"), "{error}");
    }

    #[test]
    fn resolves_forward_slash_project_relative_model_paths_on_windows_style_projects() {
        let dir = TestDir::new();
        let project = dir.0.join("project");
        let model = project.join("assets").join("models").join("ship.gltf");
        std::fs::create_dir_all(model.parent().unwrap()).unwrap();
        std::fs::write(&model, r#"{"asset":{"version":"2.0"}}"#).unwrap();

        let (resolved, root) =
            resolve_project_model_path(Path::new("assets/models/ship.gltf"), &project).unwrap();
        assert_eq!(resolved, std::fs::canonicalize(model).unwrap());
        assert!(resolved.starts_with(root));
        assert!(preflight_gltf_resources(Path::new("assets/models/ship.gltf"), &project).is_ok());
    }

    #[test]
    fn explicit_external_model_selection_is_preflighted_without_broadening_scene_paths() {
        let dir = TestDir::new();
        let project = dir.0.join("project");
        let outside = dir.0.join("outside");
        std::fs::create_dir(&project).unwrap();
        std::fs::create_dir(&outside).unwrap();
        let model = outside.join("selected.gltf");
        std::fs::write(&model, r#"{"asset":{"version":"2.0"}}"#).unwrap();

        assert!(preflight_gltf_editor_model(&model, &project).is_ok());
        assert!(resolve_project_model_path(&model, &project).is_err());
    }
}
