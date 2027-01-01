use crate::RhiError;

/// Compiles WGSL source into SPIR-V words for Vulkan (`ash`).
pub fn compile_wgsl_to_spirv(wgsl: &str, label: &str) -> Result<Vec<u32>, RhiError> {
    let module = naga::front::wgsl::parse_str(wgsl).map_err(|e| {
        RhiError::Shader(format!(
            "{label} WGSL parse error: {}",
            e.emit_to_string(wgsl)
        ))
    })?;

    let mut validator = naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::all(),
    );
    let info = validator
        .validate(&module)
        .map_err(|e| RhiError::Shader(format!("{label} WGSL validation error: {e}")))?;

    let options = naga::back::spv::Options {
        lang_version: (1, 0),
        flags: naga::back::spv::WriterFlags::empty(),
        ..Default::default()
    };

    naga::back::spv::write_vec(&module, &info, &options, None)
        .map_err(|e| RhiError::Shader(format!("{label} SPIR-V codegen error: {e}")))
}

/// Compiles WGSL source into Metal Shading Language (MSL) for iOS/macOS (`objc2-metal`).
pub fn compile_wgsl_to_msl(wgsl: &str, label: &str) -> Result<String, RhiError> {
    let module = naga::front::wgsl::parse_str(wgsl).map_err(|e| {
        RhiError::Shader(format!(
            "{label} WGSL parse error: {}",
            e.emit_to_string(wgsl)
        ))
    })?;

    let mut validator = naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::all(),
    );
    let info = validator
        .validate(&module)
        .map_err(|e| RhiError::Shader(format!("{label} WGSL validation error: {e}")))?;

    let options = naga::back::msl::Options::default();
    let pipeline_options = naga::back::msl::PipelineOptions::default();

    let (msl, _) = naga::back::msl::write_string(&module, &info, &options, &pipeline_options)
        .map_err(|e| RhiError::Shader(format!("{label} MSL codegen error: {e}")))?;

    Ok(msl)
}
