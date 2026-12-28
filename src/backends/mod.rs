pub mod artcraft;
pub mod native;

use crate::solver::LensBlurParams;
use anyhow::Result;
use serde_json::Value;
use std::path::Path;

pub trait RenderBackend {
    fn name(&self) -> &str;
    /// Checks CLI presence and logs version warnings if older than minimum.
    fn check_versions(&self) -> Result<Vec<String>>;
    /// Renders a full-resolution lossless 16-bit PNG master using `lightcraft_settings`.
    fn render_grade(
        &self,
        source_path: &Path,
        out_png_16bit: &Path,
        lightcraft_settings: &Value,
    ) -> Result<()>;
    /// Applies optical aperture lens blur to a PNG plate using `params` at the given radius.
    fn render_lens_blur(
        &self,
        input_png: &Path,
        out_png: &Path,
        params: &LensBlurParams,
        radius_override: f32,
    ) -> Result<()>;
}
