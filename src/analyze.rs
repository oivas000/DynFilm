use anyhow::{Context, Result};
use fast_image_resize::{PixelType, Resizer, images::Image as FirImage};
use image::{DynamicImage, RgbImage};
use serde::{Deserialize, Serialize};
use std::fs::File;
use std::io::BufReader;
use std::path::Path;

pub const ANALYSIS_MAX_DIM: u32 = 768;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Percentiles {
    pub p005: f32,
    pub p05: f32,
    pub p50: f32,
    pub p95: f32,
    pub p995: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ColorCast {
    /// Positive = warm (yellow/red cast), negative = cool (blue cast).
    pub r_over_g: f32,
    /// Positive = blue cast, negative = warm/yellow cast.
    pub b_over_g: f32,
    /// Estimated Kelvin correction needed to neutralize the cast (negative cools, positive warms).
    pub suggested_shift_k: f32,
    /// Estimated tint correction needed to neutralize green/magenta cast.
    pub suggested_tint: f32,
    /// Ratio of near-neutral pixels used in white-patch/gray-world estimate.
    pub neutral_fraction: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HotspotRegion {
    pub x: u32,
    pub y: u32,
    pub peak_luma: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SceneStats {
    pub width: u32,
    pub height: u32,
    pub analysis_width: u32,
    pub analysis_height: u32,
    pub luma: Percentiles,
    pub lifted_shadow_haze: f32,
    pub highlight_clip_ratio: f32,
    pub mean_saturation: f32,
    pub color_cast: ColorCast,
    pub skin_fraction: f32,
    pub yellow_white_fraction: f32,
    pub hotspot_count: usize,
    pub hotspot_fraction: f32,
    pub is_low_key: bool,
}

/// Loads an image from disk and applies EXIF orientation tags when present.
pub fn load_oriented_rgb(path: &Path) -> Result<RgbImage> {
    let img = image::open(path)
        .with_context(|| format!("failed to decode image {}", path.display()))?;
    let orientation = read_exif_orientation(path).unwrap_or(1);
    let oriented = apply_exif_orientation(img, orientation);
    Ok(oriented.to_rgb8())
}

fn read_exif_orientation(path: &Path) -> Option<u32> {
    let file = File::open(path).ok()?;
    let mut reader = BufReader::new(file);
    let exif = exif::Reader::new().read_from_container(&mut reader).ok()?;
    exif.get_field(exif::Tag::Orientation, exif::In::PRIMARY)?
        .value
        .get_uint(0)
}

fn apply_exif_orientation(img: DynamicImage, orientation: u32) -> DynamicImage {
    match orientation {
        2 => img.fliph(),
        3 => img.rotate180(),
        4 => img.flipv(),
        5 => img.rotate90().fliph(),
        6 => img.rotate90(),
        7 => img.rotate270().fliph(),
        8 => img.rotate270(),
        _ => img,
    }
}

/// Fast SIMD downscale preserving aspect ratio so long edge <= `max_dim`.
pub fn downscale_rgb(src: &RgbImage, max_dim: u32) -> RgbImage {
    let (w, h) = src.dimensions();
    let long_edge = w.max(h);
    if long_edge <= max_dim || max_dim == 0 {
        return src.clone();
    }
    let scale = max_dim as f64 / long_edge as f64;
    let dst_w = ((w as f64 * scale).round() as u32).max(1);
    let dst_h = ((h as f64 * scale).round() as u32).max(1);

    let Ok(src_img) = FirImage::from_vec_u8(w, h, src.as_raw().clone(), PixelType::U8x3) else {
        return image::imageops::resize(src, dst_w, dst_h, image::imageops::FilterType::Triangle);
    };
    let mut dst_img = FirImage::new(dst_w, dst_h, PixelType::U8x3);
    let mut resizer = Resizer::new();
    if resizer.resize(&src_img, &mut dst_img, None).is_ok()
        && let Some(rgb) = RgbImage::from_raw(dst_w, dst_h, dst_img.into_vec())
    {
        return rgb;
    }
    image::imageops::resize(src, dst_w, dst_h, image::imageops::FilterType::Triangle)
}

pub fn srgb_to_linear(v: f32) -> f32 {
    if v <= 0.04045 {
        v / 12.92
    } else {
        ((v + 0.055) / 1.055).powf(2.4)
    }
}

pub fn linear_to_srgb(v: f32) -> f32 {
    let c = v.clamp(0.0, 1.0);
    if c <= 0.0031308 {
        c * 12.92
    } else {
        1.055 * c.powf(1.0 / 2.4) - 0.055
    }
}

pub fn rgb_luma(r: f32, g: f32, b: f32) -> f32 {
    0.2126 * r + 0.7152 * g + 0.0722 * b
}

/// Analyzes a full-resolution RGB image using a downscaled working buffer.
pub fn analyze_image(src: &RgbImage) -> SceneStats {
    let (width, height) = src.dimensions();
    let small = downscale_rgb(src, ANALYSIS_MAX_DIM);
    let mut stats = analyze_buffer(&small);
    stats.width = width;
    stats.height = height;
    stats
}

/// Analyzes an RGB buffer directly (deterministic math, no I/O).
pub fn analyze_buffer(img: &RgbImage) -> SceneStats {
    let (w, h) = img.dimensions();
    let total = (w as usize * h as usize).max(1);
    let mut hist = [0u32; 4096];
    let mut sat_sum = 0.0f64;
    let mut clip_count = 0usize;
    let mut sum_r = 0.0f64;
    let mut sum_g = 0.0f64;
    let mut sum_b = 0.0f64;

    let mut near_neutral_r = 0.0f64;
    let mut near_neutral_g = 0.0f64;
    let mut near_neutral_b = 0.0f64;
    let mut near_neutral_count = 0usize;

    let mut skin_count = 0usize;
    let mut yellow_white_count = 0usize;

    let mut luma_buf = vec![0.0f32; w as usize * h as usize];
    let mut grad_r = 0.0f64;
    let mut grad_g = 0.0f64;
    let mut grad_b = 0.0f64;

    let mut hotspot_count = 0usize;

    for y in 0..h {
        for x in 0..w {
            let p = img.get_pixel(x, y);
            let r = p[0] as f32 / 255.0;
            let g = p[1] as f32 / 255.0;
            let b = p[2] as f32 / 255.0;
            let y_val = rgb_luma(r, g, b).clamp(0.0, 1.0);
            let idx = y as usize * w as usize + x as usize;
            luma_buf[idx] = y_val;
            sum_r += r as f64;
            sum_g += g as f64;
            sum_b += b as f64;

            let bin = ((y_val * 4095.0).round() as usize).min(4095);
            hist[bin] += 1;

            if r >= 0.96 || g >= 0.96 || b >= 0.96 {
                clip_count += 1;
            }
            if y_val >= 0.92 {
                hotspot_count += 1;
            }

            let max_c = r.max(g).max(b);
            let min_c = r.min(g).min(b);
            let sat = if max_c > 1e-4 {
                (max_c - min_c) / max_c
            } else {
                0.0
            };
            sat_sum += sat as f64;

            // Near-neutral mid-to-bright pixels for white-patch / gray balance
            if (0.12..=0.92).contains(&y_val) && sat < 0.22 {
                near_neutral_r += r as f64;
                near_neutral_g += g as f64;
                near_neutral_b += b as f64;
                near_neutral_count += 1;
            }

            // Probable yellow-tinted white/cream area
            if y_val > 0.62 && r > 0.60 && g > 0.56 && b < g * 0.93 && r >= g && (r - b) > 0.05 {
                yellow_white_count += 1;
            }

            // YCbCr skin-tone band (robust and fast across illumination levels)
            let cb = 128.0 - 0.168736 * p[0] as f32 - 0.331264 * p[1] as f32 + 0.5 * p[2] as f32;
            let cr = 128.0 + 0.5 * p[0] as f32 - 0.418688 * p[1] as f32 - 0.081312 * p[2] as f32;
            if y_val > 0.14 && (77.0..=127.0).contains(&cb) && (133.0..=173.0).contains(&cr) {
                skin_count += 1;
            }

            // 1st-order gray-edge accumulator (ignore clipped pixels)
            if x + 1 < w && y + 1 < h && max_c < 0.95 {
                let px = img.get_pixel(x + 1, y);
                let py = img.get_pixel(x, y + 1);
                let dr = ((px[0] as f32 - p[0] as f32).abs()
                    + (py[0] as f32 - p[0] as f32).abs())
                    / 255.0;
                let dg = ((px[1] as f32 - p[1] as f32).abs()
                    + (py[1] as f32 - p[1] as f32).abs())
                    / 255.0;
                let db = ((px[2] as f32 - p[2] as f32).abs()
                    + (py[2] as f32 - p[2] as f32).abs())
                    / 255.0;
                grad_r += dr as f64;
                grad_g += dg as f64;
                grad_b += db as f64;
            }
        }
    }

    let p005 = percentile_from_hist(&hist, total, 0.005);
    let p05 = percentile_from_hist(&hist, total, 0.05);
    let p50 = percentile_from_hist(&hist, total, 0.50);
    let p95 = percentile_from_hist(&hist, total, 0.95);
    let p995 = percentile_from_hist(&hist, total, 0.995);

    let lifted_shadow_haze = (p05 - p005).max(0.0).min(0.35) + (p005 * 1.4).min(0.45);
    let lifted_shadow_haze = lifted_shadow_haze.clamp(0.0, 1.0);

    // Combine gray-edge, near-neutral white-patch, and gray-world fallback cast estimates
    let gw_g = sum_g.max(1e-4);
    let gw_rg = (sum_r / gw_g) as f32;
    let gw_bg = (sum_b / gw_g) as f32;

    let (nn_rg, nn_bg) = if near_neutral_count > (total / 200).max(8) {
        let g = (near_neutral_g / near_neutral_count as f64).max(1e-4);
        (
            (near_neutral_r / near_neutral_count as f64 / g) as f32,
            (near_neutral_b / near_neutral_count as f64 / g) as f32,
        )
    } else {
        (gw_rg, gw_bg)
    };
    let (ge_rg, ge_bg) = if grad_g > 1e-3 {
        ((grad_r / grad_g) as f32, (grad_b / grad_g) as f32)
    } else {
        (gw_rg, gw_bg)
    };

    let neutral_fraction = near_neutral_count as f32 / total as f32;
    let nn_weight = (neutral_fraction * 4.0).clamp(0.25, 0.75);
    let r_over_g = (nn_rg * nn_weight + ge_rg * (1.0 - nn_weight)).clamp(0.5, 2.0);
    let b_over_g = (nn_bg * nn_weight + ge_bg * (1.0 - nn_weight)).clamp(0.5, 2.0);

    // Positive warmth_index means image looks too warm -> negative Kelvin shift cools it.
    let warmth_index = (r_over_g - b_over_g).clamp(-0.6, 0.6);
    let suggested_shift_k = -warmth_index * 3600.0;
    // Green cast: g higher than average of r and b -> positive magenta tint.
    let green_excess = (1.0 - 0.5 * (r_over_g + b_over_g)).clamp(-0.35, 0.35);
    let suggested_tint = green_excess * 95.0;

    let hotspot_components = count_hotspot_regions(&luma_buf, w, h, 0.90);

    SceneStats {
        width: w,
        height: h,
        analysis_width: w,
        analysis_height: h,
        luma: Percentiles {
            p005,
            p05,
            p50,
            p95,
            p995,
        },
        lifted_shadow_haze,
        highlight_clip_ratio: clip_count as f32 / total as f32,
        mean_saturation: (sat_sum / total as f64) as f32,
        color_cast: ColorCast {
            r_over_g,
            b_over_g,
            suggested_shift_k,
            suggested_tint,
            neutral_fraction,
        },
        skin_fraction: skin_count as f32 / total as f32,
        yellow_white_fraction: yellow_white_count as f32 / total as f32,
        hotspot_count: hotspot_components,
        hotspot_fraction: hotspot_count as f32 / total as f32,
        is_low_key: p50 < 0.30,
    }
}

fn percentile_from_hist(hist: &[u32; 4096], total: usize, q: f32) -> f32 {
    let target = (total as f32 * q.clamp(0.0, 1.0)).ceil() as u64;
    let mut cum = 0u64;
    for (i, &count) in hist.iter().enumerate() {
        cum += count as u64;
        if cum >= target {
            return i as f32 / 4095.0;
        }
    }
    1.0
}

fn count_hotspot_regions(luma: &[f32], w: u32, h: u32, threshold: f32) -> usize {
    let (wu, hu) = (w as usize, h as usize);
    let mut visited = vec![false; wu * hu];
    let mut regions = 0usize;
    let mut stack = Vec::new();

    for y in 0..hu {
        for x in 0..wu {
            let idx = y * wu + x;
            if visited[idx] || luma[idx] < threshold {
                continue;
            }
            visited[idx] = true;
            stack.push((x, y));
            let mut area = 0usize;
            while let Some((cx, cy)) = stack.pop() {
                area += 1;
                for (nx, ny) in [
                    (cx.wrapping_sub(1), cy),
                    (cx + 1, cy),
                    (cx, cy.wrapping_sub(1)),
                    (cx, cy + 1),
                ] {
                    if nx < wu && ny < hu {
                        let nidx = ny * wu + nx;
                        if !visited[nidx] && luma[nidx] >= threshold {
                            visited[nidx] = true;
                            stack.push((nx, ny));
                        }
                    }
                }
            }
            if area >= 2 {
                regions += 1;
            }
        }
    }
    regions
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::Rgb;

    #[test]
    fn percentiles_match_uniform_ramp() {
        let mut img = RgbImage::new(256, 4);
        for y in 0..4 {
            for x in 0..256 {
                img.put_pixel(x, y, Rgb([x as u8, x as u8, x as u8]));
            }
        }
        let s = analyze_buffer(&img);
        assert!((s.luma.p05 - 0.05).abs() < 0.02);
        assert!((s.luma.p50 - 0.50).abs() < 0.02);
        assert!((s.luma.p95 - 0.95).abs() < 0.02);
        assert!((s.color_cast.r_over_g - 1.0).abs() < 0.02);
    }

    #[test]
    fn detects_warm_cast_and_suggests_cooling() {
        let img = RgbImage::from_pixel(64, 64, Rgb([210, 175, 115]));
        let s = analyze_buffer(&img);
        assert!(s.color_cast.r_over_g > s.color_cast.b_over_g);
        assert!(s.color_cast.suggested_shift_k < 0.0);
        assert!(s.yellow_white_fraction > 0.5);
    }

    #[test]
    fn detects_hotspots() {
        let mut img = RgbImage::from_pixel(64, 64, Rgb([20, 20, 25]));
        for dy in 0..3 {
            for dx in 0..3 {
                img.put_pixel(10 + dx, 10 + dy, Rgb([255, 250, 240]));
                img.put_pixel(40 + dx, 30 + dy, Rgb([250, 250, 250]));
            }
        }
        let s = analyze_buffer(&img);
        assert_eq!(s.hotspot_count, 2);
    }
}
