use crate::analyze::{linear_to_srgb, rgb_luma, srgb_to_linear};
use crate::matte::GrayMap;
use crate::solver::SeparationParams;
use anyhow::{Context, Result, bail};
use image::{DynamicImage, RgbImage};
use jpeg_encoder::{ColorType as JpegColorType, Encoder as JpegEncoder, SamplingFactor};
use std::fs::{self, File};
use std::io::BufWriter;
use std::path::Path;

/// Float32 linear-light RGB buffer (`[r, g, b]` in `0.0..=1.0`).
#[derive(Debug, Clone)]
pub struct F32Image {
    pub width: u32,
    pub height: u32,
    pub data: Vec<[f32; 3]>,
}

impl F32Image {
    pub fn from_rgb8_linear(img: &RgbImage) -> Self {
        let (width, height) = img.dimensions();
        let data = img
            .pixels()
            .map(|p| {
                [
                    srgb_to_linear(p[0] as f32 / 255.0),
                    srgb_to_linear(p[1] as f32 / 255.0),
                    srgb_to_linear(p[2] as f32 / 255.0),
                ]
            })
            .collect();
        Self {
            width,
            height,
            data,
        }
    }

    pub fn load_linear(path: &Path) -> Result<Self> {
        let dyn_img = image::open(path)
            .with_context(|| format!("failed to open rendered image {}", path.display()))?;
        let (w, h) = (dyn_img.width(), dyn_img.height());
        let data = match dyn_img {
            DynamicImage::ImageRgb16(img) => img
                .pixels()
                .map(|p| {
                    [
                        srgb_to_linear(p[0] as f32 / 65535.0),
                        srgb_to_linear(p[1] as f32 / 65535.0),
                        srgb_to_linear(p[2] as f32 / 65535.0),
                    ]
                })
                .collect(),
            DynamicImage::ImageRgba16(img) => img
                .pixels()
                .map(|p| {
                    [
                        srgb_to_linear(p[0] as f32 / 65535.0),
                        srgb_to_linear(p[1] as f32 / 65535.0),
                        srgb_to_linear(p[2] as f32 / 65535.0),
                    ]
                })
                .collect(),
            other => other
                .to_rgb8()
                .pixels()
                .map(|p| {
                    [
                        srgb_to_linear(p[0] as f32 / 255.0),
                        srgb_to_linear(p[1] as f32 / 255.0),
                        srgb_to_linear(p[2] as f32 / 255.0),
                    ]
                })
                .collect(),
        };
        Ok(Self {
            width: w,
            height: h,
            data,
        })
    }

    pub fn to_rgb8(&self) -> RgbImage {
        let mut out = RgbImage::new(self.width, self.height);
        for (i, px) in out.pixels_mut().enumerate() {
            let c = self.data[i];
            px[0] = (linear_to_srgb(c[0]) * 255.0).round().clamp(0.0, 255.0) as u8;
            px[1] = (linear_to_srgb(c[1]) * 255.0).round().clamp(0.0, 255.0) as u8;
            px[2] = (linear_to_srgb(c[2]) * 255.0).round().clamp(0.0, 255.0) as u8;
        }
        out
    }

    pub fn save_with_format(&self, out_path: &Path, jpeg_quality: u8) -> Result<()> {
        if let Some(parent) = out_path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent)
                .with_context(|| format!("failed to create output dir {}", parent.display()))?;
        }
        let ext = out_path
            .extension()
            .and_then(|e| e.to_str())
            .map(|s| s.to_ascii_lowercase())
            .unwrap_or_else(|| "jpg".to_string());
        match ext.as_str() {
            "jpg" | "jpeg" => {
                let rgb8 = self.to_rgb8();
                let file = File::create(out_path)
                    .with_context(|| format!("failed to create {}", out_path.display()))?;
                let writer = BufWriter::new(file);
                let mut enc = JpegEncoder::new(writer, jpeg_quality.clamp(1, 100));
                enc.set_sampling_factor(SamplingFactor::F_1_1);
                enc.encode(
                    rgb8.as_raw(),
                    self.width as u16,
                    self.height as u16,
                    JpegColorType::Rgb,
                )
                .with_context(|| format!("failed to encode 4:4:4 JPEG {}", out_path.display()))?;
            }
            "png" => {
                // Save true 16-bit PNG for lossless archival output.
                let mut buf = vec![0u16; self.width as usize * self.height as usize * 3];
                for (i, c) in self.data.iter().enumerate() {
                    buf[i * 3] = (linear_to_srgb(c[0]) * 65535.0).round().clamp(0.0, 65535.0) as u16;
                    buf[i * 3 + 1] =
                        (linear_to_srgb(c[1]) * 65535.0).round().clamp(0.0, 65535.0) as u16;
                    buf[i * 3 + 2] =
                        (linear_to_srgb(c[2]) * 65535.0).round().clamp(0.0, 65535.0) as u16;
                }
                let png16: image::ImageBuffer<image::Rgb<u16>, Vec<u16>> =
                    image::ImageBuffer::from_raw(self.width, self.height, buf)
                        .context("failed to build 16-bit PNG buffer")?;
                png16
                    .save(out_path)
                    .with_context(|| format!("failed to save PNG {}", out_path.display()))?;
            }
            "tif" | "tiff" => {
                let mut buf = vec![0u16; self.width as usize * self.height as usize * 3];
                for (i, c) in self.data.iter().enumerate() {
                    buf[i * 3] = (linear_to_srgb(c[0]) * 65535.0).round().clamp(0.0, 65535.0) as u16;
                    buf[i * 3 + 1] =
                        (linear_to_srgb(c[1]) * 65535.0).round().clamp(0.0, 65535.0) as u16;
                    buf[i * 3 + 2] =
                        (linear_to_srgb(c[2]) * 65535.0).round().clamp(0.0, 65535.0) as u16;
                }
                let tiff16: image::ImageBuffer<image::Rgb<u16>, Vec<u16>> =
                    image::ImageBuffer::from_raw(self.width, self.height, buf)
                        .context("failed to build 16-bit TIFF buffer")?;
                tiff16
                    .save(out_path)
                    .with_context(|| format!("failed to save TIFF {}", out_path.display()))?;
            }
            other => bail!("unsupported output format `.{other}` (use .jpg, .png, or .tif)"),
        }
        Ok(())
    }
}

/// Streams blurred depth bands one at a time directly into `fg` in place so we never
/// hold `bg_near`, `bg_mid`, and `bg_far` simultaneously in RAM.
/// `band_idx`: `0 = near`, `1 = mid`, `2 = far`.
pub fn accumulate_depth_band(
    fg: &mut F32Image,
    band: &F32Image,
    band_idx: usize,
    matte: &GrayMap,
    depth: &GrayMap,
    sep: &SeparationParams,
) {
    let w = fg.width as usize;
    let inv_w = if fg.width > 1 { 1.0 / (fg.width - 1) as f32 } else { 0.0 };
    let inv_h = if fg.height > 1 { 1.0 / (fg.height - 1) as f32 } else { 0.0 };
    let exp_mult_full = 2.0f32.powf(sep.bg_exposure_ev);
    let temp_norm = (sep.bg_temp_shift_k / 2000.0).clamp(-1.0, 1.0);
    let r_gain_full = (1.0 + temp_norm * 0.14).clamp(0.75, 1.30);
    let b_gain_full = (1.0 - temp_norm * 0.16).clamp(0.75, 1.30);

    for i in 0..fg.data.len() {
        let u = (i % w) as f32 * inv_w;
        let v = (i / w) as f32 * inv_h;
        let alpha = matte.sample_bilinear(u, v).clamp(0.0, 1.0);
        let bg_alpha = 1.0 - alpha;
        if bg_alpha < 1e-4 {
            continue;
        }
        let d = depth.sample_bilinear(u, v).clamp(0.0, 1.0);
        let band_w = match band_idx {
            0 => if d < 0.5 { 1.0 - d * 2.0 } else { 0.0 },
            1 => if d < 0.5 { d * 2.0 } else { 1.0 - (d - 0.5) * 2.0 },
            _ => if d >= 0.5 { (d - 0.5) * 2.0 } else { 0.0 },
        };
        if band_w < 1e-4 {
            continue;
        }
        let sw = (0.35 + 0.65 * d).clamp(0.0, 1.0);
        let mut r = band.data[i][0]
            * (1.0 + (exp_mult_full - 1.0) * sw)
            * (1.0 + (r_gain_full - 1.0) * sw);
        let mut g = band.data[i][1] * (1.0 + (exp_mult_full - 1.0) * sw);
        let mut b = band.data[i][2]
            * (1.0 + (exp_mult_full - 1.0) * sw)
            * (1.0 + (b_gain_full - 1.0) * sw);
        if sep.bg_sat_shift.abs() > 1e-3 {
            let luma = rgb_luma(r, g, b);
            let sat_mult = (1.0 + sep.bg_sat_shift * sw).clamp(0.0, 2.0);
            r = luma + (r - luma) * sat_mult;
            g = luma + (g - luma) * sat_mult;
            b = luma + (b - luma) * sat_mult;
        }
        // On the first contributing band, scale fg by alpha first.
        // We compute fg * alpha once before calling accumulate_depth_band via `premultiply_fg`.
        let wt = bg_alpha * band_w;
        fg.data[i][0] = (fg.data[i][0] + r.clamp(0.0, 1.0) * wt).clamp(0.0, 1.0);
        fg.data[i][1] = (fg.data[i][1] + g.clamp(0.0, 1.0) * wt).clamp(0.0, 1.0);
        fg.data[i][2] = (fg.data[i][2] + b.clamp(0.0, 1.0) * wt).clamp(0.0, 1.0);
    }
}

/// Premultiplies foreground pixels by `matte` in place before streaming background bands.
pub fn premultiply_fg(fg: &mut F32Image, matte: &GrayMap) {
    let w = fg.width as usize;
    let inv_w = if fg.width > 1 { 1.0 / (fg.width - 1) as f32 } else { 0.0 };
    let inv_h = if fg.height > 1 { 1.0 / (fg.height - 1) as f32 } else { 0.0 };
    for i in 0..fg.data.len() {
        let u = (i % w) as f32 * inv_w;
        let v = (i / w) as f32 * inv_h;
        let alpha = matte.sample_bilinear(u, v).clamp(0.0, 1.0);
        fg.data[i][0] *= alpha;
        fg.data[i][1] *= alpha;
        fg.data[i][2] *= alpha;
    }
}

/// Blends sharp foreground over either a single blurred background or 3-band depth bokeh
/// (`0.35x`, `0.70x`, `1.00x`), applying optional depth-weighted background separation grading.
pub fn composite_subject_over_bg(
    fg: &F32Image,
    bg_near: &F32Image,
    bg_mid: Option<&F32Image>,
    bg_far: Option<&F32Image>,
    matte: &GrayMap,
    depth: Option<&GrayMap>,
    sep: &SeparationParams,
) -> F32Image {
    let n = fg.data.len();
    let exp_mult_full = 2.0f32.powf(sep.bg_exposure_ev);
    let temp_norm = (sep.bg_temp_shift_k / 2000.0).clamp(-1.0, 1.0);
    // Warm increases R and slightly trims B; cool does the inverse.
    let r_gain_full = (1.0 + temp_norm * 0.14).clamp(0.75, 1.30);
    let b_gain_full = (1.0 - temp_norm * 0.16).clamp(0.75, 1.30);

    let w = fg.width as usize;
    let inv_w = if fg.width > 1 { 1.0 / (fg.width - 1) as f32 } else { 0.0 };
    let inv_h = if fg.height > 1 { 1.0 / (fg.height - 1) as f32 } else { 0.0 };

    let mut out = vec![[0.0f32; 3]; n];
    for i in 0..n {
        let u = (i % w) as f32 * inv_w;
        let v = (i / w) as f32 * inv_h;
        let alpha = matte.sample_bilinear(u, v).clamp(0.0, 1.0);
        // Depth convention: 0.0 = near, 1.0 = far
        let d = depth
            .map(|dm| dm.sample_bilinear(u, v).clamp(0.0, 1.0))
            .unwrap_or(1.0);

        let bg_px = match (bg_mid, bg_far) {
            (Some(mid), Some(far)) => {
                if d < 0.5 {
                    let t = d * 2.0;
                    lerp_rgb(bg_near.data[i], mid.data[i], t)
                } else {
                    let t = (d - 0.5) * 2.0;
                    lerp_rgb(mid.data[i], far.data[i], t)
                }
            }
            _ => bg_near.data[i],
        };

        // Depth-weighted background separation grading
        let sw = (0.35 + 0.65 * d).clamp(0.0, 1.0);
        let mut r = bg_px[0] * (1.0 + (exp_mult_full - 1.0) * sw) * (1.0 + (r_gain_full - 1.0) * sw);
        let mut g = bg_px[1] * (1.0 + (exp_mult_full - 1.0) * sw);
        let mut b = bg_px[2] * (1.0 + (exp_mult_full - 1.0) * sw) * (1.0 + (b_gain_full - 1.0) * sw);

        if sep.bg_sat_shift.abs() > 1e-3 {
            let luma = rgb_luma(r, g, b);
            let sat_mult = (1.0 + sep.bg_sat_shift * sw).clamp(0.0, 2.0);
            r = luma + (r - luma) * sat_mult;
            g = luma + (g - luma) * sat_mult;
            b = luma + (b - luma) * sat_mult;
        }

        let fpx = fg.data[i];
        out[i] = [
            (fpx[0] * alpha + r * (1.0 - alpha)).clamp(0.0, 1.0),
            (fpx[1] * alpha + g * (1.0 - alpha)).clamp(0.0, 1.0),
            (fpx[2] * alpha + b * (1.0 - alpha)).clamp(0.0, 1.0),
        ];
    }

    F32Image {
        width: fg.width,
        height: fg.height,
        data: out,
    }
}

fn lerp_rgb(a: [f32; 3], b: [f32; 3], t: f32) -> [f32; 3] {
    let it = 1.0 - t;
    [a[0] * it + b[0] * t, a[1] * it + b[1] * t, a[2] * it + b[2] * t]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn composite_preserves_subject_and_darkens_far_background() {
        let fg = F32Image {
            width: 2,
            height: 1,
            data: vec![[0.8, 0.2, 0.2], [0.5, 0.5, 0.5]],
        };
        let bg = F32Image {
            width: 2,
            height: 1,
            data: vec![[0.4, 0.4, 0.4], [0.4, 0.4, 0.4]],
        };
        let matte = GrayMap::new(2, 1, vec![1.0, 0.0]);
        let depth = GrayMap::new(2, 1, vec![0.0, 1.0]);
        let sep = SeparationParams {
            bg_exposure_ev: -1.0,
            bg_temp_shift_k: 0.0,
            bg_sat_shift: 0.0,
        };
        let out = composite_subject_over_bg(&fg, &bg, None, None, &matte, Some(&depth), &sep);
        assert!((out.data[0][0] - 0.8).abs() < 1e-4);
        assert!((out.data[1][0] - 0.2).abs() < 1e-4);
    }

    #[test]
    fn streaming_depth_bands_match_batch_composite() {
        let fg_orig = F32Image {
            width: 4,
            height: 1,
            data: vec![[0.9, 0.2, 0.1]; 4],
        };
        let b_near = F32Image {
            width: 4,
            height: 1,
            data: vec![[0.1, 0.2, 0.8]; 4],
        };
        let b_mid = F32Image {
            width: 4,
            height: 1,
            data: vec![[0.2, 0.7, 0.3]; 4],
        };
        let b_far = F32Image {
            width: 4,
            height: 1,
            data: vec![[0.8, 0.7, 0.2]; 4],
        };
        let matte = GrayMap::new(4, 1, vec![1.0, 0.5, 0.0, 0.2]);
        let depth = GrayMap::new(4, 1, vec![0.0, 0.25, 0.75, 1.0]);
        let sep = SeparationParams {
            bg_exposure_ev: -0.3,
            bg_temp_shift_k: -200.0,
            bg_sat_shift: -0.1,
        };
        let ref_out = composite_subject_over_bg(
            &fg_orig,
            &b_near,
            Some(&b_mid),
            Some(&b_far),
            &matte,
            Some(&depth),
            &sep,
        );
        let mut streamed = fg_orig.clone();
        premultiply_fg(&mut streamed, &matte);
        accumulate_depth_band(&mut streamed, &b_near, 0, &matte, &depth, &sep);
        accumulate_depth_band(&mut streamed, &b_mid, 1, &matte, &depth, &sep);
        accumulate_depth_band(&mut streamed, &b_far, 2, &matte, &depth, &sep);

        for i in 0..4 {
            for ch in 0..3 {
                assert!(
                    (streamed.data[i][ch] - ref_out.data[i][ch]).abs() < 1e-4,
                    "pixel {i} ch {ch}: streamed={} ref={}",
                    streamed.data[i][ch],
                    ref_out.data[i][ch]
                );
            }
        }
    }

    #[test]
    fn exports_valid_444_jpeg_and_16bit_png() {
        let dir = tempfile::tempdir().unwrap();
        let img = F32Image {
            width: 16,
            height: 16,
            data: vec![[0.2, 0.4, 0.6]; 256],
        };
        let jpg = dir.path().join("out.jpg");
        let png = dir.path().join("out.png");
        img.save_with_format(&jpg, 95).unwrap();
        img.save_with_format(&png, 95).unwrap();
        assert!(jpg.is_file() && jpg.metadata().unwrap().len() > 100);
        assert!(png.is_file() && png.metadata().unwrap().len() > 100);
    }
}
