//! Scene/environment masks (`sky`, `night_sky`, `clouds`, `foliage`, `water`, ...) and tonal masks.

use crate::analyze::rgb_luma;
use crate::matte::GrayMap;
use crate::regions::common::{rgb_to_hsv, smoothstep};
use image::RgbImage;
use std::collections::BTreeMap;

pub(crate) fn resolve_scene_mask(
    key: &str,
    src_rgb: &RgbImage,
    matte: Option<&GrayMap>,
    depth: Option<&GrayMap>,
    raw: &BTreeMap<String, GrayMap>,
) -> Option<GrayMap> {
    let (w, h) = src_rgb.dimensions();
    let n = w as usize * h as usize;

    match key {
        "subject" => matte.cloned(),
        "background" => matte.map(|m| {
            GrayMap::new(
                m.width,
                m.height,
                m.data.iter().map(|&v| (1.0 - v).clamp(0.0, 1.0)).collect(),
            )
        }),
        "far_bg" => Some(depth_band_mask(matte, depth, w, h, true)),
        "near_bg" => Some(depth_band_mask(matte, depth, w, h, false)),
        "sky" => raw
            .get("sky")
            .cloned()
            .or_else(|| Some(heuristic_sky_mask(src_rgb, matte, depth))),
        "night_sky" => {
            let sky = raw
                .get("sky")
                .cloned()
                .unwrap_or_else(|| heuristic_sky_mask(src_rgb, matte, depth));
            let mut data = vec![0.0f32; n];
            for (i, px) in src_rgb.pixels().enumerate() {
                let luma = rgb_luma(px[0] as f32 / 255.0, px[1] as f32 / 255.0, px[2] as f32 / 255.0);
                let darkness = 1.0 - smoothstep(0.16, 0.42, luma);
                data[i] = (sky.data[i] * darkness).clamp(0.0, 1.0);
            }
            Some(GrayMap::new(w, h, data))
        }
        "clouds" => {
            let sky = raw
                .get("sky")
                .cloned()
                .unwrap_or_else(|| heuristic_sky_mask(src_rgb, matte, depth));
            let mut data = vec![0.0f32; n];
            for (i, px) in src_rgb.pixels().enumerate() {
                let (r, g, b) = (px[0] as f32 / 255.0, px[1] as f32 / 255.0, px[2] as f32 / 255.0);
                let luma = rgb_luma(r, g, b);
                let max_c = r.max(g).max(b);
                let sat = if max_c > 1e-4 { (max_c - r.min(g).min(b)) / max_c } else { 0.0 };
                let cloud = smoothstep(0.58, 0.85, luma) * (1.0 - smoothstep(0.10, 0.34, sat));
                data[i] = (sky.data[i] * cloud).clamp(0.0, 1.0);
            }
            Some(GrayMap::new(w, h, data))
        }
        "foliage" | "greenery" | "trees" | "plants" | "grass" => {
            let mask = raw
                .get("foliage")
                .cloned()
                .unwrap_or_else(|| heuristic_foliage_mask(src_rgb));
            // Guard semantic foliage against false positives on warm/yellow objects (e.g. teeth, skin, tan walls).
            let mut data = mask.data;
            for (i, px) in src_rgb.pixels().enumerate() {
                if data[i] < 0.02 {
                    continue;
                }
                let (hue, _sat, _val) = rgb_to_hsv(
                    px[0] as f32 / 255.0,
                    px[1] as f32 / 255.0,
                    px[2] as f32 / 255.0,
                );
                let green_guard = smoothstep(50.0, 68.0, hue) * (1.0 - smoothstep(160.0, 182.0, hue));
                data[i] = (data[i] * green_guard).clamp(0.0, 1.0);
            }
            Some(GrayMap::new(w, h, data))
        }
        "water" => raw
            .get("water")
            .cloned()
            .or_else(|| Some(heuristic_water_mask(src_rgb))),
        "mountain" | "sand" | "ground" | "buildings" | "vehicles" | "animals" | "food" => {
            raw.get(key).cloned()
        }
        "lights" => raw
            .get("lights")
            .cloned()
            .or_else(|| Some(luma_mask(src_rgb, 0.84, 0.96, false))),
        "hotspots" => Some(luma_mask(src_rgb, 0.86, 0.96, false)),
        "highlights" => Some(luma_mask(src_rgb, 0.62, 0.90, false)),
        "shadows" => Some(luma_mask(src_rgb, 0.08, 0.38, true)),
        "midtones" => {
            let mut data = vec![0.0f32; n];
            for (i, px) in src_rgb.pixels().enumerate() {
                let l = rgb_luma(px[0] as f32 / 255.0, px[1] as f32 / 255.0, px[2] as f32 / 255.0);
                data[i] = (1.0 - ((l - 0.5) / 0.35).abs()).clamp(0.0, 1.0);
            }
            Some(GrayMap::new(w, h, data))
        }
        "whites" => {
            let mut data = vec![0.0f32; n];
            for (i, px) in src_rgb.pixels().enumerate() {
                let (r, g, b) = (px[0] as f32 / 255.0, px[1] as f32 / 255.0, px[2] as f32 / 255.0);
                let l = rgb_luma(r, g, b);
                let max_c = r.max(g).max(b);
                let sat = if max_c > 1e-4 { (max_c - r.min(g).min(b)) / max_c } else { 0.0 };
                data[i] = (smoothstep(0.58, 0.82, l) * (1.0 - smoothstep(0.14, 0.34, sat)))
                    .clamp(0.0, 1.0);
            }
            Some(GrayMap::new(w, h, data))
        }
        _ => None,
    }
}

fn depth_band_mask(
    matte: Option<&GrayMap>,
    depth: Option<&GrayMap>,
    w: u32,
    h: u32,
    far: bool,
) -> GrayMap {
    let mut data = vec![0.0f32; w as usize * h as usize];
    for i in 0..data.len() {
        let bg = matte.map(|m| 1.0 - m.data[i].clamp(0.0, 1.0)).unwrap_or(1.0);
        let d = depth.map(|dm| dm.data[i].clamp(0.0, 1.0)).unwrap_or(if far { 1.0 } else { 0.0 });
        let w_d = if far {
            smoothstep(0.45, 0.85, d)
        } else {
            1.0 - smoothstep(0.15, 0.55, d)
        };
        data[i] = (bg * w_d).clamp(0.0, 1.0);
    }
    GrayMap::new(w, h, data)
}

fn luma_mask(src_rgb: &RgbImage, lo: f32, hi: f32, invert: bool) -> GrayMap {
    let (w, h) = src_rgb.dimensions();
    let data = src_rgb
        .pixels()
        .map(|px| {
            let l = rgb_luma(px[0] as f32 / 255.0, px[1] as f32 / 255.0, px[2] as f32 / 255.0);
            let t = smoothstep(lo, hi, l);
            if invert { 1.0 - t } else { t }
        })
        .collect();
    GrayMap::new(w, h, data)
}

fn heuristic_foliage_mask(src_rgb: &RgbImage) -> GrayMap {
    let (w, h) = src_rgb.dimensions();
    let data = src_rgb
        .pixels()
        .map(|px| {
            let (hue, sat, val) = rgb_to_hsv(px[0] as f32 / 255.0, px[1] as f32 / 255.0, px[2] as f32 / 255.0);
            let in_green = (1.0 - ((hue - 110.0).abs() / 46.0)).clamp(0.0, 1.0);
            (in_green * smoothstep(0.14, 0.32, sat) * smoothstep(0.08, 0.20, val)).clamp(0.0, 1.0)
        })
        .collect();
    GrayMap::new(w, h, data)
}

fn heuristic_sky_mask(
    src_rgb: &RgbImage,
    matte: Option<&GrayMap>,
    depth: Option<&GrayMap>,
) -> GrayMap {
    let (w, h) = src_rgb.dimensions();
    let mut data = vec![0.0f32; w as usize * h as usize];
    for y in 0..h {
        let y_norm = y as f32 / h.max(1) as f32;
        let top_w = 1.0 - smoothstep(0.45, 0.72, y_norm);
        for x in 0..w {
            let i = y as usize * w as usize + x as usize;
            let px = src_rgb.get_pixel(x, y);
            let (r, g, b) = (px[0] as f32 / 255.0, px[1] as f32 / 255.0, px[2] as f32 / 255.0);
            let bg = matte.map(|m| 1.0 - m.data[i].clamp(0.0, 1.0)).unwrap_or(1.0);
            let far = depth.map(|d| smoothstep(0.55, 0.85, d.data[i])).unwrap_or(1.0);
            let blue_or_dark = if b >= r * 0.92 || rgb_luma(r, g, b) < 0.22 { 1.0 } else { 0.3 };
            data[i] = (top_w * bg * far * blue_or_dark).clamp(0.0, 1.0);
        }
    }
    GrayMap::new(w, h, data)
}

fn heuristic_water_mask(src_rgb: &RgbImage) -> GrayMap {
    let (w, h) = src_rgb.dimensions();
    let mut data = vec![0.0f32; w as usize * h as usize];
    for y in 0..h {
        let y_norm = y as f32 / h.max(1) as f32;
        let low_w = smoothstep(0.28, 0.55, y_norm);
        for x in 0..w {
            let i = y as usize * w as usize + x as usize;
            let px = src_rgb.get_pixel(x, y);
            let (hue, sat, val) = rgb_to_hsv(px[0] as f32 / 255.0, px[1] as f32 / 255.0, px[2] as f32 / 255.0);
            let in_aqua = (1.0 - ((hue - 198.0).abs() / 36.0)).clamp(0.0, 1.0);
            data[i] = (low_w * in_aqua * smoothstep(0.10, 0.28, sat) * smoothstep(0.12, 0.28, val))
                .clamp(0.0, 1.0);
        }
    }
    GrayMap::new(w, h, data)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::regions::resolve_single_mask;
    use image::Rgb;

    #[test]
    fn night_sky_mask_selects_dark_sky_only() {
        let mut img = RgbImage::new(2, 1);
        img.put_pixel(0, 0, Rgb([15, 22, 42])); // night sky
        img.put_pixel(1, 0, Rgb([120, 175, 240])); // bright day sky
        let mut raw = BTreeMap::new();
        raw.insert("sky".to_string(), GrayMap::new(2, 1, vec![1.0, 1.0]));
        let m = resolve_single_mask("night_sky", &img, None, None, &raw).unwrap();
        assert!(m.data[0] > 0.9);
        assert!(m.data[1] < 0.05);
    }

    #[test]
    fn foliage_guard_rejects_yellow_teeth_and_keeps_green_leaves() {
        let mut img = RgbImage::new(2, 1);
        img.put_pixel(0, 0, Rgb([215, 178, 100])); // yellow tooth
        img.put_pixel(1, 0, Rgb([65, 140, 48]));   // green leaf
        let mut raw = BTreeMap::new();
        raw.insert("foliage".to_string(), GrayMap::new(2, 1, vec![0.95, 0.95]));
        let m = resolve_single_mask("foliage", &img, None, None, &raw).unwrap();
        assert!(m.data[0] < 0.05, "yellow tooth must not be foliage, got {}", m.data[0]);
        assert!(m.data[1] > 0.9, "green leaf must stay foliage, got {}", m.data[1]);
    }
}
