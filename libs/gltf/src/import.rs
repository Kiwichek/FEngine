use crate::buffer;
use crate::image;
use std::borrow::Cow;
use std::{fs, io};

use crate::{Document, Error, Gltf, Result};
use image_crate::ImageFormat::{Jpeg, Png};
use std::path::Path;

/// Return type of `import`.
type Import = (Document, Vec<buffer::Data>, Vec<image::Data>);

const MAX_IMPORT_RESOURCE_BYTES: u64 = 512 * 1024 * 1024;
const MAX_IMPORT_TOTAL_BYTES: u64 = 512 * 1024 * 1024;

/// Represents the set of URI schemes the importer supports.
#[derive(Clone, Debug, Eq, Hash, PartialEq)]
enum Scheme<'a> {
    /// `data:[<media type>];base64,<data>`.
    Data(Option<&'a str>, &'a str, bool),

    /// `file:[//]<absolute file path>`.
    ///
    /// Note: The file scheme does not implement authority.
    File(&'a str),

    /// `../foo`, etc.
    Relative(Cow<'a, str>),

    /// Placeholder for an unsupported URI scheme identifier.
    Unsupported,

    /// URI percent encoding was malformed.
    Invalid,
}

impl<'a> Scheme<'a> {
    fn parse(uri: &str) -> Scheme<'_> {
        if let Some(rest) = uri.strip_prefix("data:") {
            let Some((metadata, payload)) = rest.split_once(',') else {
                return Scheme::Invalid;
            };
            let is_base64 = metadata.ends_with(";base64");
            let mime = metadata.strip_suffix(";base64").unwrap_or(metadata);
            return Scheme::Data((!mime.is_empty()).then_some(mime), payload, is_base64);
        }
        if uri.contains(':') {
            if let Some(rest) = uri.strip_prefix("file://") {
                Scheme::File(rest)
            } else if let Some(rest) = uri.strip_prefix("file:") {
                Scheme::File(rest)
            } else {
                Scheme::Unsupported
            }
        } else {
            match urlencoding::decode(uri) {
                Ok(path) => Scheme::Relative(path),
                Err(_) => Scheme::Invalid,
            }
        }
    }

    fn read(base: Option<&Path>, uri: &str) -> Result<Vec<u8>> {
        match Scheme::parse(uri) {
            // The path may be unused in the Scheme::Data case
            // Example: "uri" : "data:application/octet-stream;base64,wsVHPgA...."
            Scheme::Data(_, payload, is_base64) => decode_data_payload(payload, is_base64),
            Scheme::File(path) if base.is_some() => read_to_end(path),
            Scheme::Relative(path) if base.is_some() => read_to_end(base.unwrap().join(&*path)),
            Scheme::Unsupported => Err(Error::UnsupportedScheme),
            Scheme::Invalid => Err(Error::UnsupportedScheme),
            _ => Err(Error::ExternalReferenceInSliceImport),
        }
    }
}

fn decode_bounded_base64(payload: &str) -> Result<Vec<u8>> {
    let max_encoded = ((MAX_IMPORT_RESOURCE_BYTES + 2) / 3) * 4;
    if payload.len() as u64 > max_encoded {
        return Err(Error::Io(io::Error::new(
            io::ErrorKind::InvalidData,
            "inline glTF resource exceeds the 512 MiB size limit",
        )));
    }
    let decoded = base64::decode(payload).map_err(Error::Base64)?;
    if decoded.len() as u64 > MAX_IMPORT_RESOURCE_BYTES {
        return Err(Error::Io(io::Error::new(
            io::ErrorKind::InvalidData,
            "inline glTF resource exceeds the 512 MiB size limit",
        )));
    }
    Ok(decoded)
}

fn decode_data_payload(payload: &str, is_base64: bool) -> Result<Vec<u8>> {
    if is_base64 {
        return decode_bounded_base64(payload);
    }
    if payload.len() as u64 > MAX_IMPORT_RESOURCE_BYTES {
        return Err(Error::Io(io::Error::new(
            io::ErrorKind::InvalidData,
            "inline glTF resource exceeds the 512 MiB size limit",
        )));
    }
    let mut decoded = Vec::with_capacity(payload.len());
    let bytes = payload.as_bytes();
    let mut index = 0;
    while index < bytes.len() {
        if bytes[index] == b'%' {
            let high = *bytes.get(index + 1).ok_or_else(|| {
                Error::Io(io::Error::new(io::ErrorKind::InvalidData, "truncated data URI escape"))
            })?;
            let low = *bytes.get(index + 2).ok_or_else(|| {
                Error::Io(io::Error::new(io::ErrorKind::InvalidData, "truncated data URI escape"))
            })?;
            decoded.push((hex_value(high)? << 4) | hex_value(low)?);
            index += 3;
        } else {
            decoded.push(bytes[index]);
            index += 1;
        }
    }
    Ok(decoded)
}

fn hex_value(byte: u8) -> Result<u8> {
    match byte {
        b'0'..=b'9' => Ok(byte - b'0'),
        b'a'..=b'f' => Ok(byte - b'a' + 10),
        b'A'..=b'F' => Ok(byte - b'A' + 10),
        _ => Err(Error::Io(io::Error::new(io::ErrorKind::InvalidData, "invalid data URI escape"))),
    }
}

fn read_to_end<P>(path: P) -> Result<Vec<u8>>
where
    P: AsRef<Path>,
{
    use io::Read;
    let mut file = crate::open_file_read_no_follow(path.as_ref()).map_err(Error::Io)?;
    let metadata = file.metadata().map_err(Error::Io)?;
    if !metadata.is_file() || metadata.len() > MAX_IMPORT_RESOURCE_BYTES {
        return Err(Error::Io(io::Error::new(
            io::ErrorKind::InvalidData,
            "glTF resource is not a regular file or exceeds the 512 MiB size limit",
        )));
    }
    let capacity = usize::try_from(metadata.len()).map_err(|_| {
        Error::Io(io::Error::new(io::ErrorKind::InvalidData, "glTF resource is too large for this platform"))
    })?;
    let mut data = Vec::with_capacity(capacity);
    file.take(MAX_IMPORT_RESOURCE_BYTES + 1)
        .read_to_end(&mut data)
        .map_err(Error::Io)?;
    if data.len() as u64 > MAX_IMPORT_RESOURCE_BYTES {
        return Err(Error::Io(io::Error::new(
            io::ErrorKind::InvalidData,
            "glTF resource exceeded the 512 MiB size limit while reading",
        )));
    }
    Ok(data)
}

impl buffer::Data {
    /// Construct a buffer data object by reading the given source.
    /// If `base` is provided, then external filesystem references will
    /// be resolved from this directory.
    pub fn from_source(source: buffer::Source<'_>, base: Option<&Path>) -> Result<Self> {
        Self::from_source_and_blob(source, base, &mut None)
    }

    /// Construct a buffer data object by reading the given source.
    /// If `base` is provided, then external filesystem references will
    /// be resolved from this directory.
    /// `blob` represents the `BIN` section of a binary glTF file,
    /// and it will be taken to fill the buffer if the `source` refers to it.
    pub fn from_source_and_blob(
        source: buffer::Source<'_>,
        base: Option<&Path>,
        blob: &mut Option<Vec<u8>>,
    ) -> Result<Self> {
        let mut data = match source {
            buffer::Source::Uri(uri) => Scheme::read(base, uri),
            buffer::Source::Bin => blob.take().ok_or(Error::MissingBlob),
        }?;
        while data.len() % 4 != 0 {
            data.push(0);
        }
        Ok(buffer::Data(data))
    }
}

/// Import buffer data referenced by a glTF document.
///
/// ### Note
///
/// This function is intended for advanced users who wish to forego loading image data.
/// A typical user should call [`import`] instead.
pub fn import_buffers(
    document: &Document,
    base: Option<&Path>,
    mut blob: Option<Vec<u8>>,
) -> Result<Vec<buffer::Data>> {
    let mut buffers = Vec::new();
    let mut total_bytes = 0u64;
    for buffer in document.buffers() {
        if buffer.length() as u64 > MAX_IMPORT_RESOURCE_BYTES {
            return Err(Error::Io(io::Error::new(
                io::ErrorKind::InvalidData,
                "glTF buffer exceeds the 512 MiB size limit",
            )));
        }
        let data = buffer::Data::from_source_and_blob(buffer.source(), base, &mut blob)?;
        total_bytes = total_bytes
            .checked_add(data.len() as u64)
            .filter(|total| *total <= MAX_IMPORT_TOTAL_BYTES)
            .ok_or_else(|| {
                Error::Io(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "glTF buffers exceed the 512 MiB total size limit",
                ))
            })?;
        if data.len() < buffer.length() {
            return Err(Error::BufferLength {
                buffer: buffer.index(),
                expected: buffer.length(),
                actual: data.len(),
            });
        }
        buffers.push(data);
    }
    Ok(buffers)
}

impl image::Data {
    /// Construct an image data object by reading the given source.
    /// If `base` is provided, then external filesystem references will
    /// be resolved from this directory.
    pub fn from_source(
        source: image::Source<'_>,
        base: Option<&Path>,
        buffer_data: &[buffer::Data],
    ) -> Result<Self> {
        #[cfg(feature = "guess_mime_type")]
        let guess_format = |encoded_image: &[u8]| match image_crate::guess_format(encoded_image) {
            Ok(image_crate::ImageFormat::Png) => Some(Png),
            Ok(image_crate::ImageFormat::Jpeg) => Some(Jpeg),
            _ => None,
        };
        #[cfg(not(feature = "guess_mime_type"))]
        let guess_format = |_encoded_image: &[u8]| None;
        let decoded_image = match source {
            image::Source::Uri { uri, mime_type } if base.is_some() => match Scheme::parse(uri) {
                Scheme::Data(Some(annoying_case), payload, is_base64) => {
                    let encoded_image = decode_data_payload(payload, is_base64)?;
                    let encoded_format = match annoying_case {
                        "image/png" => Png,
                        "image/jpeg" => Jpeg,
                        _ => match guess_format(&encoded_image) {
                            Some(format) => format,
                            None => return Err(Error::UnsupportedImageEncoding),
                        },
                    };

                    decode_limited_image(&encoded_image, encoded_format)?
                }
                Scheme::Unsupported => return Err(Error::UnsupportedScheme),
                Scheme::Invalid => return Err(Error::UnsupportedScheme),
                _ => {
                    let encoded_image = Scheme::read(base, uri)?;
                    let encoded_format = match mime_type {
                        Some("image/png") => Png,
                        Some("image/jpeg") => Jpeg,
                        Some(_) => match guess_format(&encoded_image) {
                            Some(format) => format,
                            None => return Err(Error::UnsupportedImageEncoding),
                        },
                        None => match uri.rsplit('.').next() {
                            Some("png") => Png,
                            Some("jpg") | Some("jpeg") => Jpeg,
                            _ => match guess_format(&encoded_image) {
                                Some(format) => format,
                                None => return Err(Error::UnsupportedImageEncoding),
                            },
                        },
                    };
                    decode_limited_image(&encoded_image, encoded_format)?
                }
            },
            image::Source::View { view, mime_type } => {
                let Some(parent_buffer) = buffer_data.get(view.buffer().index()) else {
                    return Err(Error::InvalidImageSource);
                };
                let parent_buffer_data = &parent_buffer.0;
                let begin = view.offset();
                let end = begin
                    .checked_add(view.length())
                    .ok_or(Error::InvalidImageSource)?;
                let encoded_image = parent_buffer_data
                    .get(begin..end)
                    .ok_or(Error::InvalidImageSource)?;
                let encoded_format = match mime_type {
                    "image/png" => Png,
                    "image/jpeg" => Jpeg,
                    _ => match guess_format(encoded_image) {
                        Some(format) => format,
                        None => return Err(Error::UnsupportedImageEncoding),
                    },
                };
                decode_limited_image(encoded_image, encoded_format)?
            }
            image::Source::Invalid => return Err(Error::InvalidImageSource),
            image::Source::Uri { .. } => return Err(Error::ExternalReferenceInSliceImport),
        };

        image::Data::new(decoded_image)
    }
}

fn decode_limited_image(
    bytes: &[u8],
    format: image_crate::ImageFormat,
) -> Result<image_crate::DynamicImage> {
    let mut reader = image_crate::ImageReader::new(io::Cursor::new(bytes));
    reader.set_format(format);
    let mut limits = image_crate::Limits::default();
    limits.max_image_width = Some(16_384);
    limits.max_image_height = Some(16_384);
    limits.max_alloc = Some(256 * 1024 * 1024);
    reader.limits(limits);
    reader.decode().map_err(Error::Image)
}

/// Import image data referenced by a glTF document.
///
/// ### Note
///
/// This function is intended for advanced users who wish to forego loading buffer data.
/// A typical user should call [`import`] instead.
pub fn import_images(
    document: &Document,
    base: Option<&Path>,
    buffer_data: &[buffer::Data],
) -> Result<Vec<image::Data>> {
    let mut images = Vec::new();
    let mut total_decoded_bytes = 0u64;
    for image in document.images() {
        let data = image::Data::from_source(image.source(), base, buffer_data)?;
        total_decoded_bytes = total_decoded_bytes
            .checked_add(data.pixels.len() as u64)
            .filter(|total| *total <= MAX_IMPORT_TOTAL_BYTES)
            .ok_or_else(|| {
                Error::Io(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "decoded glTF images exceed the 512 MiB total size limit",
                ))
            })?;
        images.push(data);
    }
    Ok(images)
}

fn import_impl(Gltf { document, blob }: Gltf, base: Option<&Path>) -> Result<Import> {
    let buffer_data = import_buffers(&document, base, blob)?;
    let image_data = import_images(&document, base, &buffer_data)?;
    let import = (document, buffer_data, image_data);
    Ok(import)
}

fn import_path(path: &Path) -> Result<Import> {
    let base = path.parent().unwrap_or_else(|| Path::new("./"));
    import_impl(Gltf::open(path)?, Some(base))
}

/// Import glTF 2.0 from the file system.
///
/// ```
/// # fn run() -> Result<(), gltf::Error> {
/// # let path = "examples/Box.gltf";
/// # #[allow(unused)]
/// let (document, buffers, images) = gltf::import(path)?;
/// # Ok(())
/// # }
/// # fn main() {
/// #     run().expect("test failure");
/// # }
/// ```
///
/// ### Note
///
/// This function is provided as a convenience for loading glTF and associated
/// resources from the file system. It is suitable for real world use but may
/// not be suitable for all real world use cases. More complex import scenarios
/// such downloading from web URLs are not handled by this function. These
/// scenarios are delegated to the user.
///
/// You can read glTF without loading resources by constructing the [`Gltf`]
/// (standard glTF) or [`Glb`] (binary glTF) data structures explicitly.
///
/// [`Gltf`]: struct.Gltf.html
/// [`Glb`]: struct.Glb.html
pub fn import<P>(path: P) -> Result<Import>
where
    P: AsRef<Path>,
{
    import_path(path.as_ref())
}

fn import_slice_impl(slice: &[u8]) -> Result<Import> {
    import_impl(Gltf::from_slice(slice)?, None)
}

#[cfg(test)]
mod bounded_uri_tests {
    use super::{decode_data_payload, Scheme};

    #[test]
    fn parses_data_uri_payload_and_mime_type() {
        assert!(matches!(
            Scheme::parse("data:image/png;base64,aGVsbG8="),
            Scheme::Data(Some("image/png"), "aGVsbG8=", true)
        ));
        assert_eq!(decode_data_payload("hello%20world", false).unwrap(), b"hello world");
    }

    #[test]
    fn rejects_invalid_percent_encoding_in_data_uri() {
        assert!(decode_data_payload("bad%2", false).is_err());
    }
}

/// Import glTF 2.0 from a slice.
///
/// File paths in the document are assumed to be relative to the current working
/// directory.
///
/// ### Note
///
/// This function is intended for advanced users.
/// A typical user should call [`import`] instead.
///
/// ```
/// # extern crate gltf;
/// # use std::fs;
/// # use std::io::Read;
/// # fn run() -> Result<(), gltf::Error> {
/// # let path = "examples/Box.glb";
/// # let mut file = fs::File::open(path).map_err(gltf::Error::Io)?;
/// # let mut bytes = Vec::new();
/// # file.read_to_end(&mut bytes).map_err(gltf::Error::Io)?;
/// # #[allow(unused)]
/// let (document, buffers, images) = gltf::import_slice(bytes.as_slice())?;
/// # Ok(())
/// # }
/// # fn main() {
/// #     run().expect("test failure");
/// # }
/// ```
pub fn import_slice<S>(slice: S) -> Result<Import>
where
    S: AsRef<[u8]>,
{
    import_slice_impl(slice.as_ref())
}
