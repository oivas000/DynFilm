//! Shared math, color-space blending, and mask utilities for region modules.

use crate::analyze::{linear_to_srgb, rgb_luma, srgb_to_linear};
use crate::composite::F32Image;
use crate::matte::GrayMap;

pub(crate) fn combine_max_opt(a: Option<&GrayMap>, b: Option<&GrayMap>) -> Option<GrayMap> {
    match (a, b) {
        (Some(ma), Some(mb)) => {
            let data = ma
                .data
                .iter()
                .zip(mb.data.iter())
                .map(|(&x, &y)| x.max(y).clamp(0.0, 1.0))
                .collect();
            Some(GrayMap::new(ma.width, ma.height, data))
        }
        (Some(m), None) | (None, Some(m)) => Some(m.clone()),
        (None, None) => None,
    }
}

pub(crate) fn blur_luma(img: &F32Image, radius: usize) -> Vec<f32> {
    let luma: Vec<f32> = img
        .data
        .iter()
        .map(|c| rgb_luma(linear_to_srgb(c[0]), linear_to_srgb(c[1]), linear_to_srgb(c[2])))
        .collect();
    let blurred_srgb = box_blur_f32(&luma, img.width as usize, img.height as usize, radius);
    blurred_srgb.into_iter().map(srgb_to_linear).collect()
}

pub(crate) fn box_blur_f32(src: &[f32], w: usize, h: usize, radius: usize) -> Vec<f32> {
    if radius == 0 || w == 0 || h == 0 {
        return src.to_vec();
    }
    let mut tmp = vec![0.0f32; w * h];
    for y in 0..h {
        let row = y * w;
        for x in 0..w {
            let x0 = x.saturating_sub(radius);
            let x1 = (x + radius + 1).min(w);
            let mut sum = 0.0f32;
            for sx in x0..x1 {
                sum += src[row + sx];
            }
            tmp[row + x] = sum / (x1 - x0) as f32;
        }
    }
    let mut out = vec![0.0f32; w * h];
    for y in 0..h {
        let y0 = y.saturating_sub(radius);
        let y1 = (y + radius + 1).min(h);
        let cnt = (y1 - y0) as f32;
        for x in 0..w {
            let mut sum = 0.0f32;
            for sy in y0..y1 {
                sum += tmp[sy * w + x];
            }
            out[y * w + x] = sum / cnt;
        }
    }
    out
}

/// Photoshop-style luminance-preserving Color blend in sRGB: applies the hue and chroma of
/// `target` while keeping the exact luminance of `base` (gamut-clipped smoothly to `[0, 1]`).
pub(crate) fn blend_color_preserve_luma(base: [f32; 3], target: [f32; 3]) -> [f32; 3] {
    let base_l = rgb_luma(base[0], base[1], base[2]);
    let tgt_l = rgb_luma(target[0], target[1], target[2]);
    let mut r = target[0] + (base_l - tgt_l);
    let mut g = target[1] + (base_l - tgt_l);
    let mut b = target[2] + (base_l - tgt_l);

    let min_c = r.min(g).min(b);
    let max_c = r.max(g).max(b);
    if min_c < 0.0 && (base_l - min_c) > 1e-6 {
        let s = base_l / (base_l - min_c);
        r = base_l + (r - base_l) * s;
        g = base_l + (g - base_l) * s;
        b = base_l + (b - base_l) * s;
    }
    if max_c > 1.0 && (max_c - base_l) > 1e-6 {
        let s = (1.0 - base_l) / (max_c - base_l);
        r = base_l + (r - base_l) * s;
        g = base_l + (g - base_l) * s;
        b = base_l + (b - base_l) * s;
    }
    [r.clamp(0.0, 1.0), g.clamp(0.0, 1.0), b.clamp(0.0, 1.0)]
}

#[inline]
pub(crate) fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    let t = ((x - edge0) / (edge1 - edge0).max(1e-6)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

pub(crate) fn rgb_to_hsv(r: f32, g: f32, b: f32) -> (f32, f32, f32) {
    let max_c = r.max(g).max(b);
    let min_c = r.min(g).min(b);
    let d = max_c - min_c;
    let h = if d < 1e-6 {
        0.0
    } else if (max_c - r).abs() < 1e-6 {
        60.0 * (((g - b) / d).rem_euclid(6.0))
    } else if (max_c - g).abs() < 1e-6 {
        60.0 * ((b - r) / d + 2.0)
    } else {
        60.0 * ((r - g) / d + 4.0)
    };
    let s = if max_c > 1e-6 { d / max_c } else { 0.0 };
    (h, s, max_c)
}

pub(crate) fn hsv_to_rgb(h: f32, s: f32, v: f32) -> (f32, f32, f32) {
    let c = v * s;
    let x = c * (1.0 - (((h / 60.0) % 2.0) - 1.0).abs());
    let m = v - c;
    let (r, g, b) = if h < 60.0 {
        (c, x, 0.0)
    } else if h < 120.0 {
        (x, c, 0.0)
    } else if h < 180.0 {
        (0.0, c, x)
    } else if h < 240.0 {
        (0.0, x, c)
    } else if h < 300.0 {
        (x, 0.0, c)
    } else {
        (c, 0.0, x)
    };
    (r + m, g + m, b + m)
}
