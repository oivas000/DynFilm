//! Skin, face, eyebrows, and lips masks.

use crate::analyze::{linear_to_srgb, srgb_to_linear};
use crate::composite::F32Image;
use crate::matte::GrayMap;
use crate::regions::common::smoothstep;
use image::RgbImage;
use rayon::prelude::*;
use std::collections::BTreeMap;

/// Prefers semantic full-body skin (`segformer-b2-clothes` face + arms + legs) combined with
/// `face-parsing-b5` face/ears/neck, cleanly excluding clothes, hair, lips, eyes, eyebrows, and hat.
pub(crate) fn skin_mask(
    src_rgb: &RgbImage,
    matte: Option<&GrayMap>,
    raw: &BTreeMap<String, GrayMap>,
) -> Option<GrayMap> {
    let (w, h) = src_rgb.dimensions();
    let n = w as usize * h as usize;
    let body_skin = raw.get("body_body_skin");
    let face_skin = raw.get("skin_face");
    if body_skin.is_some() || face_skin.is_some() {
        let mut data = vec![0.0f32; n];
        if let Some(bs) = body_skin {
            for (d, &v) in data.iter_mut().zip(bs.data.iter()) {
                *d = (*d).max(v);
            }
        }
        if let Some(sf) = face_skin {
            for (d, &v) in data.iter_mut().zip(sf.data.iter()) {
                *d = (*d).max(v);
            }
        }
        if let Some(nk) = raw.get("neck") {
            for (d, &nv) in data.iter_mut().zip(nk.data.iter()) {
                *d = (*d).max(nv);
            }
        }
        if body_skin.is_none()
            && let Some(m) = matte
        {
            let extra_skin = heuristic_skin_mask(src_rgb, Some(m));
            for i in 0..n {
                data[i] = data[i].max(extra_skin.data[i]);
            }
        }
        // Prefer full-body `body_clothing` over `face_clothing` (`face-parsing-b5`
        // falsely labels forearms/hands inside its crop box as clothing).
        let cloth_map = raw.get("body_clothing").or_else(|| raw.get("clothing"));
        let use_margin_cloth = raw.get("body_clothing").is_some();
        for i in 0..n {
            let s_prob = data[i];
            let part_excl = [
                raw.get("body_hair"),
                raw.get("hair"),
                raw.get("lips"),
                raw.get("mouth"),
                raw.get("eyebrows"),
                raw.get("eyes"),
                raw.get("body_hat"),
                raw.get("hat"),
            ]
            .into_iter()
            .flatten()
            .fold(0.0f32, |acc, pm| acc.max(pm.data[i]));

            let cloth_keep = if let Some(cm) = cloth_map {
                let cp = cm.data[i];
                if use_margin_cloth {
                    smoothstep(-0.10, 0.10, s_prob - cp)
                } else {
                    1.0 - smoothstep(0.30, 0.65, cp)
                }
            } else {
                1.0
            };
            let part_keep = 1.0 - smoothstep(0.55, 0.80, part_excl);
            let sharp_skin = smoothstep(0.14, 0.40, s_prob);
            data[i] = (sharp_skin * cloth_keep * part_keep).clamp(0.0, 1.0);
        }
        Some(GrayMap::new(w, h, data))
    } else {
        Some(heuristic_skin_mask(src_rgb, matte))
    }
}

pub(crate) fn face_mask(raw: &BTreeMap<String, GrayMap>) -> Option<GrayMap> {
    let parts = ["skin_face", "eyebrows", "eyes", "lips", "mouth"];
    let first = parts.iter().find_map(|p| raw.get(*p))?;
    let mut data = vec![0.0f32; first.data.len()];
    for p in parts {
        if let Some(m) = raw.get(p) {
            for (d, &v) in data.iter_mut().zip(m.data.iter()) {
                *d = (*d + v).clamp(0.0, 1.0);
            }
        }
    }
    Some(GrayMap::new(first.width, first.height, data))
}

/// Tightens the soft softmax tail so lip color stays strictly inside the vermilion border
/// and pairs cleanly with `skin_mask`'s exclusion ramp without leaving a dead-zone halo.
pub(crate) fn lips_mask(raw: &BTreeMap<String, GrayMap>) -> Option<GrayMap> {
    let raw_lips = raw.get("lips")?;
    let mouth = raw.get("mouth");
    let mut data = vec![0.0f32; raw_lips.data.len()];
    for i in 0..data.len() {
        let sharp = smoothstep(0.46, 0.78, raw_lips.data[i]);
        let mouth_cut = mouth
            .map(|mm| 1.0 - smoothstep(0.25, 0.55, mm.data[i]))
            .unwrap_or(1.0);
        data[i] = (sharp * mouth_cut).clamp(0.0, 1.0);
    }
    Some(GrayMap::new(raw_lips.width, raw_lips.height, data))
}

pub(crate) fn eyebrows_mask(raw: &BTreeMap<String, GrayMap>) -> Option<GrayMap> {
    raw.get("eyebrows").map(|m| {
        let data = m.data.iter().map(|&v| smoothstep(0.28, 0.65, v)).collect();
        GrayMap::new(m.width, m.height, data)
    })
}

fn heuristic_skin_mask(src_rgb: &RgbImage, matte: Option<&GrayMap>) -> GrayMap {
    let (w, h) = src_rgb.dimensions();
    let data = src_rgb
        .pixels()
        .enumerate()
        .map(|(i, px)| {
            let cb = 128.0 - 0.168736 * px[0] as f32 - 0.331264 * px[1] as f32 + 0.5 * px[2] as f32;
            let cr = 128.0 + 0.5 * px[0] as f32 - 0.418688 * px[1] as f32 - 0.081312 * px[2] as f32;
            let y = 0.299 * px[0] as f32 + 0.587 * px[1] as f32 + 0.114 * px[2] as f32;
            let dc = ((cb - 105.0) / 22.0).powi(2) + ((cr - 150.0) / 20.0).powi(2);
            let prob = if y > 40.0 { (-0.5 * dc).exp() } else { 0.0 };
            let sharp_prob = smoothstep(0.18, 0.55, prob);
            let m = matte.map(|mm| mm.data[i].clamp(0.0, 1.0)).unwrap_or(1.0);
            (sharp_prob * m).clamp(0.0, 1.0)
        })
        .collect();
    GrayMap::new(w, h, data)
}

/// Fast separable edge-preserving bilateral smoothing operating strictly inside the active mask
/// bounding box in perceptual sRGB space. Preserves crisp edges (eyes, brows, lips, jawline, hair)
/// and retains subtle natural skin micro-texture even at high `strength`.
pub(crate) fn apply_region_smooth(
    img: &mut F32Image,
    mask: &GrayMap,
    strength: f32,
    opacity: f32,
) {
    let s = strength.clamp(0.0, 1.0);
    let op = opacity.clamp(0.0, 1.0);
    if s < 1e-4 || op < 1e-4 {
        return;
    }
    let (w, h) = (img.width as usize, img.height as usize);
    let (mw, mh) = (mask.width as usize, mask.height as usize);
    if w == 0 || h == 0 || mw == 0 || mh == 0 {
        return;
    }

    // Find tight active ROI on the mask so we never allocate or blur untouched areas.
    let (mut mmin_x, mut mmax_x, mut mmin_y, mut mmax_y) = (mw, 0usize, mh, 0usize);
    let mut found = false;
    for my in 0..mh {
        let row = my * mw;
        for mx in 0..mw {
            if mask.data[row + mx] > 0.02 {
                found = true;
                mmin_x = mmin_x.min(mx);
                mmax_x = mmax_x.max(mx);
                mmin_y = mmin_y.min(my);
                mmax_y = mmax_y.max(my);
            }
        }
    }
    if !found {
        return;
    }

    let rad = ((w.min(h) as f32 * (0.004 + 0.006 * s)).round() as usize).clamp(3, 14);
    let step = (rad / 5).max(1);
    let sigma_s = (rad as f32 * 0.65).max(1.5);
    let inv_2ss2 = 0.5 / (sigma_s * sigma_s);
    // Tight range sigma softens uneven skin tone/blemishes while keeping real edges sharp.
    let sigma_r = 0.060 + 0.050 * s;
    let inv_2sr2 = 0.5 / (sigma_r * sigma_r);
    // Keep ~20% natural micro-texture even at strength=1.0 to avoid plastic skin.
    let blend_scale = s * op * 0.80;

    let pad = rad + 2;
    let x0 = ((mmin_x as f32 / mw.max(1) as f32) * w as f32).floor() as usize;
    let x1 = ((((mmax_x + 1) as f32 / mw.max(1) as f32) * w as f32).ceil() as usize).min(w);
    let y0 = ((mmin_y as f32 / mh.max(1) as f32) * h as f32).floor() as usize;
    let y1 = ((((mmax_y + 1) as f32 / mh.max(1) as f32) * h as f32).ceil() as usize).min(h);
    let rx0 = x0.saturating_sub(pad);
    let rx1 = (x1 + pad).min(w);
    let ry0 = y0.saturating_sub(pad);
    let ry1 = (y1 + pad).min(h);
    let rw = rx1.saturating_sub(rx0);
    let rh = ry1.saturating_sub(ry0);
    if rw == 0 || rh == 0 {
        return;
    }

    // Copy ROI to perceptual sRGB for visually uniform range weights.
    let mut roi = vec![[0.0f32; 3]; rw * rh];
    roi.par_chunks_mut(rw).enumerate().for_each(|(ly, row)| {
        let sy = ry0 + ly;
        for (lx, px) in row.iter_mut().enumerate() {
            let c = img.data[sy * w + rx0 + lx];
            *px = [
                linear_to_srgb(c[0]),
                linear_to_srgb(c[1]),
                linear_to_srgb(c[2]),
            ];
        }
    });

    // Pass 1: horizontal 1D bilateral filter
    let mut horiz = vec![[0.0f32; 3]; rw * rh];
    horiz.par_chunks_mut(rw).enumerate().for_each(|(ly, out_row)| {
        let in_row = &roi[ly * rw..(ly + 1) * rw];
        for lx in 0..rw {
            let c0 = in_row[lx];
            let mut sum = [0.0f32; 3];
            let mut wsum = 0.0f32;
            let mut dx = -(rad as isize);
            while dx <= rad as isize {
                let nx = (lx as isize + dx).clamp(0, rw as isize - 1) as usize;
                let cn = in_row[nx];
                let dr = cn[0] - c0[0];
                let dg = cn[1] - c0[1];
                let db = cn[2] - c0[2];
                let dist_r2 = dr * dr + dg * dg + db * db;
                let wt = (-(dx * dx) as f32 * inv_2ss2 - dist_r2 * inv_2sr2).exp();
                sum[0] += cn[0] * wt;
                sum[1] += cn[1] * wt;
                sum[2] += cn[2] * wt;
                wsum += wt;
                dx += step as isize;
            }
            let inv = 1.0 / wsum.max(1e-6);
            out_row[lx] = [sum[0] * inv, sum[1] * inv, sum[2] * inv];
        }
    });

    // Pass 2: vertical 1D bilateral filter + masked blend back to linear RGB
    let inv_w = if w > 1 { 1.0 / (w - 1) as f32 } else { 0.0 };
    let inv_h = if h > 1 { 1.0 / (h - 1) as f32 } else { 0.0 };
    let mut blended = vec![[0.0f32; 3]; rw * rh];
    blended.par_chunks_mut(rw).enumerate().for_each(|(ly, out_row)| {
        let sy = ry0 + ly;
        let v = sy as f32 * inv_h;
        for lx in 0..rw {
            let sx = rx0 + lx;
            let u = sx as f32 * inv_w;
            let alpha = mask.sample_bilinear(u, v).clamp(0.0, 1.0);
            let src_c = roi[ly * rw + lx];
            if alpha < 1e-4 {
                out_row[lx] = src_c;
                continue;
            }
            let c0 = horiz[ly * rw + lx];
            let mut sum = [0.0f32; 3];
            let mut wsum = 0.0f32;
            let mut dy = -(rad as isize);
            while dy <= rad as isize {
                let ny = (ly as isize + dy).clamp(0, rh as isize - 1) as usize;
                let cn = horiz[ny * rw + lx];
                let dr = cn[0] - c0[0];
                let dg = cn[1] - c0[1];
                let db = cn[2] - c0[2];
                let dist_r2 = dr * dr + dg * dg + db * db;
                let wt = (-(dy * dy) as f32 * inv_2ss2 - dist_r2 * inv_2sr2).exp();
                sum[0] += cn[0] * wt;
                sum[1] += cn[1] * wt;
                sum[2] += cn[2] * wt;
                wsum += wt;
                dy += step as isize;
            }
            let inv = 1.0 / wsum.max(1e-6);
            let eff = (alpha * blend_scale).clamp(0.0, 1.0);
            out_row[lx] = [
                src_c[0] * (1.0 - eff) + (sum[0] * inv) * eff,
                src_c[1] * (1.0 - eff) + (sum[1] * inv) * eff,
                src_c[2] * (1.0 - eff) + (sum[2] * inv) * eff,
            ];
        }
    });

    for ly in 0..rh {
        let sy = ry0 + ly;
        for lx in 0..rw {
            let sx = rx0 + lx;
            let idx = sy * w + sx;
            let u = sx as f32 * inv_w;
            let v = sy as f32 * inv_h;
            if mask.sample_bilinear(u, v) >= 1e-4 {
                let c = blended[ly * rw + lx];
                img.data[idx] = [
                    srgb_to_linear(c[0]).clamp(0.0, 1.0),
                    srgb_to_linear(c[1]).clamp(0.0, 1.0),
                    srgb_to_linear(c[2]).clamp(0.0, 1.0),
                ];
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::analyze::rgb_luma;
    use crate::composite::F32Image;
    use crate::recipe::RegionRule;
    use crate::regions::{apply_region_adjustments, resolve_single_mask};

    #[test]
    fn lips_mask_trims_soft_tail_and_excludes_mouth_cavity() {
        let img = RgbImage::new(3, 1);
        let mut raw = BTreeMap::new();
        raw.insert("lips".to_string(), GrayMap::new(3, 1, vec![0.25, 0.85, 0.85]));
        raw.insert("mouth".to_string(), GrayMap::new(3, 1, vec![0.0, 0.0, 0.70]));
        let m = resolve_single_mask("lips", &img, None, None, &raw).unwrap();
        assert_eq!(m.data[0], 0.0, "soft logit tail should be trimmed");
        assert!(m.data[1] > 0.9, "confident lip center should stay strong");
        assert_eq!(m.data[2], 0.0, "inner mouth should be excluded from lips");
    }

    #[test]
    fn skin_ignores_face_clothing_when_body_clothing_exists() {
        let img = RgbImage::new(1, 1);
        let mut raw = BTreeMap::new();
        raw.insert("body_body_skin".to_string(), GrayMap::new(1, 1, vec![0.99]));
        raw.insert("body_clothing".to_string(), GrayMap::new(1, 1, vec![0.002]));
        raw.insert("clothing".to_string(), GrayMap::new(1, 1, vec![0.91]));
        let skin = resolve_single_mask("skin", &img, None, None, &raw).unwrap();
        assert!(
            skin.data[0] > 0.95,
            "forearm skin must not be wiped by face_clothing, got {}",
            skin.data[0]
        );
    }

    #[test]
    fn skin_and_lips_partition_border_without_dead_zone_gap() {
        let img = RgbImage::new(3, 1);
        let mut raw = BTreeMap::new();
        raw.insert("skin_face".to_string(), GrayMap::new(3, 1, vec![0.54, 0.38, 0.15]));
        raw.insert("lips".to_string(), GrayMap::new(3, 1, vec![0.46, 0.62, 0.85]));
        let skin = resolve_single_mask("skin", &img, None, None, &raw).unwrap();
        let lips = resolve_single_mask("lips", &img, None, None, &raw).unwrap();
        for i in 0..3 {
            let combined = 1.0 - (1.0 - skin.data[i]) * (1.0 - lips.data[i]);
            assert!(
                combined > 0.74,
                "border pixel {i} left a dead-zone gap: skin={:.2}, lips={:.2}, combined={:.2}",
                skin.data[i],
                lips.data[i],
                combined
            );
        }
    }

    #[test]
    fn target_color_converges_different_starting_hues_while_preserving_luma() {
        let mut img = F32Image {
            width: 2,
            height: 1,
            data: vec![[0.6, 0.1, 0.1], [0.1, 0.5, 0.15]],
        };
        let l0_before = rgb_luma(img.data[0][0], img.data[0][1], img.data[0][2]);
        let l1_before = rgb_luma(img.data[1][0], img.data[1][1], img.data[1][2]);
        let mut masks = BTreeMap::new();
        masks.insert("lips".to_string(), GrayMap::new(2, 1, vec![1.0, 1.0]));
        let mut rules = BTreeMap::new();
        rules.insert(
            "lips".to_string(),
            RegionRule {
                target_color: Some("#8f2cff".to_string()),
                color_blend: 1.0,
                ..Default::default()
            },
        );
        apply_region_adjustments(&mut img, &rules, &masks);
        for px in &img.data {
            assert!(px[2] > px[0] && px[0] > px[1], "expected purple pixel, got {px:?}");
        }
        let l0_after = rgb_luma(img.data[0][0], img.data[0][1], img.data[0][2]);
        let l1_after = rgb_luma(img.data[1][0], img.data[1][1], img.data[1][2]);
        assert!((l0_after - l0_before).abs() < 0.08);
        assert!((l1_after - l1_before).abs() < 0.08);
    }

    #[test]
    fn edge_preserving_smooth_softens_blotches_and_keeps_sharp_edges() {
        let w = 24u32;
        let h = 12u32;
        let mut data = vec![[srgb_to_linear(0.50); 3]; (w * h) as usize];
        // Left half: flat skin with a subtle small blotch at (5, 6)
        data[(6 * w + 5) as usize] = [srgb_to_linear(0.55); 3];
        // Right half (x >= 14): dark sharp edge (e.g. brow/jawline)
        for y in 0..h {
            for x in 14..w {
                data[(y * w + x) as usize] = [srgb_to_linear(0.12); 3];
            }
        }
        let mut img = F32Image { width: w, height: h, data };
        // Mask covers x < 20; x >= 20 must remain untouched.
        let mut mdata = vec![0.0f32; (w * h) as usize];
        for y in 0..h {
            for x in 0..20 {
                mdata[(y * w + x) as usize] = 1.0;
            }
        }
        let mask = GrayMap::new(w, h, mdata);
        let unmasked_before = img.data[(6 * w + 22) as usize][0];
        let edge_left_before = img.data[(6 * w + 13) as usize][0];
        let edge_right_before = img.data[(6 * w + 14) as usize][0];

        apply_region_smooth(&mut img, &mask, 0.8, 1.0);

        let blotch_after = linear_to_srgb(img.data[(6 * w + 5) as usize][0]);
        assert!(
            blotch_after < 0.535,
            "subtle skin blotch should soften toward 0.50, got {blotch_after:.3}"
        );
        let edge_left_after = img.data[(6 * w + 13) as usize][0];
        let edge_right_after = img.data[(6 * w + 14) as usize][0];
        assert!(
            (edge_left_after - edge_left_before).abs() < 0.02
                && (edge_right_after - edge_right_before).abs() < 0.02,
            "sharp edge must remain crisp: before=({edge_left_before:.3},{edge_right_before:.3}) after=({edge_left_after:.3},{edge_right_after:.3})"
        );
        assert!(
            (img.data[(6 * w + 22) as usize][0] - unmasked_before).abs() < 1e-6,
            "unmasked pixel must remain untouched"
        );
    }
}
