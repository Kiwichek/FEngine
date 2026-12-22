use std::io::Cursor;

fn glb_header(length: u32) -> Vec<u8> {
    let mut bytes = b"glTF".to_vec();
    bytes.extend_from_slice(&2u32.to_le_bytes());
    bytes.extend_from_slice(&length.to_le_bytes());
    bytes
}

#[test]
fn rejects_glb_header_lengths_smaller_than_the_header() {
    assert!(gltf::binary::Glb::from_slice(&glb_header(11)).is_err());
    assert!(gltf::binary::Glb::from_reader(Cursor::new(glb_header(0))).is_err());
}

#[test]
fn rejects_huge_glb_reader_allocation_before_reading_payload() {
    assert!(gltf::binary::Glb::from_reader(Cursor::new(glb_header(u32::MAX))).is_err());
}

#[test]
fn rejects_image_without_source_without_panicking() {
    let input = br#"{"asset":{"version":"2.0"},"images":[{}]}"#;
    assert!(gltf::Gltf::from_slice(input).is_err());
}

#[test]
fn rejects_buffer_view_image_without_mime_type_without_panicking() {
    let input = br#"{"asset":{"version":"2.0"},"buffers":[{"uri":"data:application/octet-stream;base64,AAAA","byteLength":4}],"bufferViews":[{"buffer":0,"byteLength":4}],"images":[{"bufferView":0}]}"#;
    assert!(gltf::Gltf::from_slice(input).is_err());
}
