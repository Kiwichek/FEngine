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
