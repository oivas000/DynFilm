use crate::backends::RenderBackend;
use crate::config::{MIN_LIGHTCRAFT_VERSION, MIN_PHOTOCRAFT_VERSION};
use crate::solver::LensBlurParams;
use anyhow::{Context, Result, bail};
use serde_json::{Value, json};
use std::fs;
use std::path::Path;
use std::process::Command;

pub struct ArtCraftBackend {
    lightcraft_bin: String,
    photocraft_bin: String,
}

impl Default for ArtCraftBackend {
    fn default() -> Self {
        Self {
            lightcraft_bin: "lightcraft-cli".to_string(),
            photocraft_bin: "photocraft-cli".to_string(),
        }
    }
}

impl ArtCraftBackend {
    pub fn new(lightcraft_bin: impl Into<String>, photocraft_bin: impl Into<String>) -> Self {
        Self {
            lightcraft_bin: lightcraft_bin.into(),
            photocraft_bin: photocraft_bin.into(),
        }
    }

    pub fn lightcraft_version(&self) -> Result<(u32, u32, u32)> {
        query_version(&self.lightcraft_bin)
    }

    pub fn photocraft_version(&self) -> Result<(u32, u32, u32)> {
        query_version(&self.photocraft_bin)
    }
}

impl RenderBackend for ArtCraftBackend {
    fn name(&self) -> &str {
        "artcraft"
    }

    fn check_versions(&self) -> Result<Vec<String>> {
        let mut warnings = Vec::new();
        let lc_ver = self.lightcraft_version().with_context(|| {
            format!("{} is required for color grading", self.lightcraft_bin)
        })?;
        if lc_ver < MIN_LIGHTCRAFT_VERSION {
            warnings.push(format!(
                "{} {}.{}.{} is older than recommended {}.{}.{}",
                self.lightcraft_bin,
                lc_ver.0,
                lc_ver.1,
                lc_ver.2,
                MIN_LIGHTCRAFT_VERSION.0,
                MIN_LIGHTCRAFT_VERSION.1,
                MIN_LIGHTCRAFT_VERSION.2
            ));
        }
        match self.photocraft_version() {
            Ok(pc_ver) if pc_ver < MIN_PHOTOCRAFT_VERSION => {
                warnings.push(format!(
                    "{} {}.{}.{} is older than recommended {}.{}.{}",
                    self.photocraft_bin,
                    pc_ver.0,
                    pc_ver.1,
                    pc_ver.2,
                    MIN_PHOTOCRAFT_VERSION.0,
                    MIN_PHOTOCRAFT_VERSION.1,
                    MIN_PHOTOCRAFT_VERSION.2
                ));
            }
            Ok(_) => {}
            Err(err) => {
                warnings.push(format!(
                    "{} unavailable ({err}); optical lens blur will be skipped",
                    self.photocraft_bin
                ));
            }
        }
        Ok(warnings)
    }

    fn render_grade(
        &self,
        source_path: &Path,
        out_png_16bit: &Path,
        lightcraft_settings: &Value,
    ) -> Result<()> {
        let tmp = tempfile::Builder::new()
            .prefix("dynfilm-lc-")
            .suffix(".json")
            .tempfile()
            .context("failed to create temp file for LightCraft settings")?;
        fs::write(tmp.path(), serde_json::to_vec_pretty(lightcraft_settings)?)
            .context("failed to write LightCraft settings JSON")?;

        let output = Command::new(&self.lightcraft_bin)
            .arg("render")
            .arg(source_path)
            .arg("-o")
            .arg(out_png_16bit)
            .arg("--settings")
            .arg(tmp.path())
            .arg("--opt")
            .arg("bitDepth=16")
            .arg("--opt")
            .arg("pngCompression=fast")
            .output()
            .with_context(|| format!("failed to execute {}", self.lightcraft_bin))?;

        if !output.status.success() {
            let stderr = String::from_utf8_lossy(&output.stderr);
            let stdout = String::from_utf8_lossy(&output.stdout);
            bail!(
                "{} render failed (status {}): {}\n{}",
                self.lightcraft_bin,
                output.status,
                stderr.trim(),
                stdout.trim()
            );
        }
        Ok(())
    }

    fn render_lens_blur(
        &self,
        input_png: &Path,
        out_png: &Path,
        params: &LensBlurParams,
        radius_override: f32,
    ) -> Result<()> {
        let radius = radius_override.clamp(0.0, 100.0);
        let cmd_params = json!({
            "radius": (radius * 10.0).round() / 10.0,
            "shape": params.shape,
            "bladeCurvature": (params.blade_curvature.clamp(0.0, 100.0) * 10.0).round() / 10.0,
            "rotation": 0,
            "depthMap": "none",
            "focalDistance": 0,
            "invert": false,
            "brightness": (params.brightness.clamp(0.0, 100.0) * 10.0).round() / 10.0,
            "threshold": params.threshold,
            "noise": 0,
            "distribution": "gaussian",
            "monochromatic": true,
            "seed": 0,
        });

        let output = Command::new(&self.photocraft_bin)
            .arg("run")
            .arg(input_png)
            .arg("--cmd")
            .arg("filter.blur.lensBlur")
            .arg("--params")
            .arg(cmd_params.to_string())
            .arg("--out")
            .arg(out_png)
            .output()
            .with_context(|| format!("failed to execute {}", self.photocraft_bin))?;

        if !output.status.success() {
            let stderr = String::from_utf8_lossy(&output.stderr);
            let stdout = String::from_utf8_lossy(&output.stdout);
            bail!(
                "{} lensBlur failed (status {}): {}\n{}",
                self.photocraft_bin,
                output.status,
                stderr.trim(),
                stdout.trim()
            );
        }
        Ok(())
    }
}

fn query_version(bin: &str) -> Result<(u32, u32, u32)> {
    let out = Command::new(bin)
        .arg("--version")
        .output()
        .with_context(|| format!("failed to run `{bin} --version`"))?;
    let text = format!(
        "{} {}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    parse_semver(&text).with_context(|| format!("could not parse version from `{text}`"))
}

pub fn parse_semver(text: &str) -> Option<(u32, u32, u32)> {
    for token in text.split_whitespace() {
        let trimmed = token.trim_start_matches('v').trim_matches(|c: char| !c.is_ascii_digit() && c != '.');
        let mut parts = trimmed.split('.');
        if let (Some(a), Some(b), Some(c)) = (parts.next(), parts.next(), parts.next())
            && let (Ok(maj), Ok(min), Ok(pat)) = (a.parse(), b.parse(), c.parse())
        {
            return Some((maj, min, pat));
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_real_cli_version_strings() {
        assert_eq!(parse_semver("lightcraft-cli 0.24.0"), Some((0, 24, 0)));
        assert_eq!(
            parse_semver("photocraft-cli 0.23.1 (45066c482, 2026-11-12)"),
            Some((0, 23, 1))
        );
    }
}
