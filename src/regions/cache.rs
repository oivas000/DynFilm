//! Semantic, full-body, and tight-crop face parsing cache management.

use crate::cache::DiskCache;
use crate::matte::GrayMap;
use crate::perceive::ParseModel;
use anyhow::Result;
use image::RgbImage;
use std::collections::{BTreeMap, BTreeSet};
use std::sync::{Arc, Mutex};

/// ADE20K 150-class groupings for SegFormer-B5/B3.
pub(crate) const ADE_GROUPS: &[(&str, &[usize])] = &[
    ("sky", &[2]),
    ("water", &[21, 26, 60, 109, 113, 128]),
    ("foliage", &[4, 9, 17, 29, 66, 72]),
    ("mountain", &[16, 34, 68]),
    ("sand", &[46]),
    ("ground", &[6, 11, 13, 52, 91]),
    ("buildings", &[1, 25, 48, 61, 84]),
    ("vehicles", &[20, 76, 80, 83, 90, 102, 103, 116, 127]),
    ("animals", &[126]),
    ("food", &[120]),
    ("lights", &[36, 82, 87, 136]),
];

/// CelebAMask-HQ 19-class groupings for SegFormer-B5 face parsing.
pub(crate) const FACE_GROUPS: &[(&str, &[usize])] = &[
    ("skin_face", &[1, 2, 8, 9]),
    ("neck", &[17]),
    ("eyebrows", &[6, 7]),
    ("eyes", &[4, 5]),
    ("lips", &[11, 12]),
    ("mouth", &[10]),
    ("hair", &[13]),
    ("hat", &[14]),
    ("clothing", &[18]),
];

/// Full-body 18-class groupings for `segformer-b2-clothes` (Xenova/segformer_b2_clothes).
pub(crate) const BODY_GROUPS: &[(&str, &[usize])] = &[
    ("clothing", &[4, 5, 6, 7, 8, 17]), // Upper-clothes, Skirt, Pants, Dress, Belt, Scarf
    ("hat", &[1]),
    ("hair", &[2]),
    ("face_box", &[11]),                // Face (used to guide tight zoom crop for face-parsing-b5)
    ("body_skin", &[11, 12, 13, 14, 15]), // Face, Left-leg, Right-leg, Left-arm, Right-arm
];

const SCENE_NEEDS: &[&str] = &[
    "sky",
    "night_sky",
    "clouds",
    "water",
    "foliage",
    "greenery",
    "trees",
    "plants",
    "grass",
    "mountain",
    "sand",
    "ground",
    "buildings",
    "vehicles",
    "animals",
    "food",
    "lights",
];

const BODY_NEEDS: &[&str] = &[
    "clothing",
    "hat",
    "hair",
    "skin",
    "face",
    "eyebrows",
    "eyes",
    "lips",
    "mouth",
    "teeth",
];

const FACE_NEEDS: &[&str] = &[
    "face",
    "skin",
    "neck",
    "eyebrows",
    "eyes",
    "lips",
    "mouth",
    "teeth",
];

pub fn needs_scene_parse(needed: &BTreeSet<String>) -> bool {
    needed.iter().any(|k| SCENE_NEEDS.contains(&k.as_str()))
}

pub fn needs_body_parse(needed: &BTreeSet<String>) -> bool {
    needed.iter().any(|k| BODY_NEEDS.contains(&k.as_str()))
}

pub fn needs_face_parse(needed: &BTreeSet<String>) -> bool {
    needed.iter().any(|k| FACE_NEEDS.contains(&k.as_str()))
}

/// Precomputes and caches ADE20K scene-parse maps for one image (used in single-model batch pass).
pub fn ensure_scene_parse_cached(
    src_rgb: &RgbImage,
    src_hash: &str,
    needed: &BTreeSet<String>,
    cache: &DiskCache,
    parser: &mut dyn ParseModel,
    max_dim: u32,
) -> Result<()> {
    if !needs_scene_parse(needed) {
        return Ok(());
    }
    let model_id = parser.id().to_string();
    let wants_foliage = needed.contains("foliage")
        || needed.contains("greenery")
        || needed.contains("trees")
        || needed.contains("plants")
        || needed.contains("grass");
    let missing: Vec<(&str, &[usize])> = ADE_GROUPS
        .iter()
        .copied()
        .filter(|(k, _)| {
            let wanted = needed.contains(*k)
                || (*k == "sky" && (needed.contains("night_sky") || needed.contains("clouds")))
                || (*k == "foliage" && wants_foliage);
            wanted && cache.load_map(src_hash, &format!("seg_{k}"), &model_id).is_none()
        })
        .collect();
    if missing.is_empty() {
        return Ok(());
    }
    let seg_input = crate::analyze::downscale_rgb(src_rgb, max_dim.max(256));
    let predicted = parser.predict_groups(&seg_input, &missing)?;
    for (k, map) in predicted {
        let _ = cache.save_map(
            src_hash,
            &format!("seg_{k}"),
            &model_id,
            map.width,
            map.height,
            &map.data,
        );
    }
    Ok(())
}

/// Precomputes and caches full-body clothing/skin/face-box maps via `segformer-b2-clothes`.
pub fn ensure_body_parse_cached(
    src_rgb: &RgbImage,
    src_hash: &str,
    needed: &BTreeSet<String>,
    cache: &DiskCache,
    parser: &mut dyn ParseModel,
) -> Result<()> {
    if !needs_body_parse(needed) {
        return Ok(());
    }
    let model_id = parser.id().to_string();
    let missing: Vec<(&str, &[usize])> = BODY_GROUPS
        .iter()
        .copied()
        .filter(|(k, _)| cache.load_map(src_hash, &format!("body_{k}"), &model_id).is_none())
        .collect();
    if missing.is_empty() {
        return Ok(());
    }
    let work = crate::analyze::downscale_rgb(src_rgb, 1024);
    let predicted = parser.predict_groups(&work, &missing)?;
    for (k, map) in predicted {
        let _ = cache.save_map(
            src_hash,
            &format!("body_{k}"),
            &model_id,
            map.width,
            map.height,
            &map.data,
        );
    }
    Ok(())
}

/// Precomputes and caches head-crop face-parsing maps for one image (used in single-model batch pass).
/// When `body_face_box` (from `segformer-b2-clothes`) is available, crops tightly around the actual
/// face so lips, eyes, brows, and teeth get 4x-8x sharper segmentation.
pub fn ensure_face_parse_cached(
    src_rgb: &RgbImage,
    src_hash: &str,
    needed: &BTreeSet<String>,
    matte: Option<&GrayMap>,
    body_face_box: Option<&GrayMap>,
    cache: &DiskCache,
    parser: &mut dyn ParseModel,
) -> Result<()> {
    if !needs_face_parse(needed) {
        return Ok(());
    }
    let model_id = parser.id().to_string();
    let cache_key_suffix = if body_face_box.is_some() {
        format!("{model_id}_facebox")
    } else if matte.is_some() {
        format!("{model_id}_crop")
    } else {
        model_id.clone()
    };
    let missing: Vec<(&str, &[usize])> = FACE_GROUPS
        .iter()
        .copied()
        .filter(|(k, _)| {
            cache
                .load_map(src_hash, &format!("face_{k}"), &cache_key_suffix)
                .is_none()
        })
        .collect();
    if missing.is_empty() {
        return Ok(());
    }
    let (orig_w, orig_h) = src_rgb.dimensions();
    let work_scale = 1024.0 / orig_w.max(orig_h).max(1) as f32;
    let w = if work_scale < 1.0 {
        ((orig_w as f32 * work_scale).round() as u32).max(1)
    } else {
        orig_w
    };
    let h = if work_scale < 1.0 {
        ((orig_h as f32 * work_scale).round() as u32).max(1)
    } else {
        orig_h
    };
    let (x0, y0, cw, ch) = body_face_box
        .and_then(|fb| compute_tight_face_crop_box(orig_w, orig_h, fb))
        .unwrap_or_else(|| compute_head_crop_box(orig_w, orig_h, matte));
    let crop_rgb = image::imageops::crop_imm(src_rgb, x0, y0, cw, ch).to_image();
    let predicted = parser.predict_groups(&crop_rgb, &missing)?;
    let sx = w as f32 / orig_w.max(1) as f32;
    let sy = h as f32 / orig_h.max(1) as f32;
    let dx0 = (x0 as f32 * sx).floor() as u32;
    let dy0 = (y0 as f32 * sy).floor() as u32;
    let dcw = ((cw as f32 * sx).round() as u32).max(1).min(w.saturating_sub(dx0));
    let dch = ((ch as f32 * sy).round() as u32).max(1).min(h.saturating_sub(dy0));
    for (k, crop_map) in predicted {
        let mut proj = vec![0.0f32; w as usize * h as usize];
        let resized = crop_map.resize_bilinear(dcw, dch);
        let fade_bottom = dy0 + dch < h.saturating_sub(2);
        let fade_top = dy0 > 2;
        let fade_left = dx0 > 2;
        let fade_right = dx0 + dcw < w.saturating_sub(2);
        let fade_y = ((dch as f32 * 0.14).round() as u32).clamp(4, 48);
        let fade_x = ((dcw as f32 * 0.10).round() as u32).clamp(4, 32);
        for cy in 0..dch {
            let mut wy = 1.0f32;
            if fade_top && cy < fade_y {
                wy = wy.min(cy as f32 / fade_y as f32);
            }
            if fade_bottom && dch - 1 - cy < fade_y {
                wy = wy.min((dch - 1 - cy) as f32 / fade_y as f32);
            }
            let dy = (dy0 + cy) as usize;
            for cx in 0..dcw {
                let mut wx = 1.0f32;
                if fade_left && cx < fade_x {
                    wx = wx.min(cx as f32 / fade_x as f32);
                }
                if fade_right && dcw - 1 - cx < fade_x {
                    wx = wx.min((dcw - 1 - cx) as f32 / fade_x as f32);
                }
                let dx = (dx0 + cx) as usize;
                proj[dy * w as usize + dx] =
                    resized.data[cy as usize * dcw as usize + cx as usize] * wx * wy;
            }
        }
        let _ = cache.save_map(
            src_hash,
            &format!("face_{k}"),
            &cache_key_suffix,
            w,
            h,
            &proj,
        );
    }
    Ok(())
}

/// Loads cached raw parse maps (and runs live fallback parsers if supplied) onto the `work_rgb` grid.
#[allow(clippy::too_many_arguments)]
pub(crate) fn load_raw_parse_maps(
    src_rgb: &RgbImage,
    work_rgb: &RgbImage,
    src_hash: &str,
    needed: &BTreeSet<String>,
    matte: Option<&GrayMap>,
    work_matte: Option<&GrayMap>,
    cache: &DiskCache,
    scene_parse_id: Option<&str>,
    body_parse_id: Option<&str>,
    face_parse_id: Option<&str>,
    scene_parser: Option<&Arc<Mutex<Box<dyn ParseModel>>>>,
    face_parser: Option<&Arc<Mutex<Box<dyn ParseModel>>>>,
) -> Result<BTreeMap<String, GrayMap>> {
    let (w, h) = work_rgb.dimensions();
    let mut raw: BTreeMap<String, GrayMap> = BTreeMap::new();

    // 1. Scene parsing
    let resolved_scene_id = scene_parse_id
        .map(str::to_string)
        .or_else(|| scene_parser.map(|p| p.lock().unwrap().id().to_string()));
    if needs_scene_parse(needed)
        && let Some(model_id) = resolved_scene_id
    {
        let wants_foliage = needed.contains("foliage")
            || needed.contains("greenery")
            || needed.contains("trees")
            || needed.contains("plants")
            || needed.contains("grass");
        let active_groups: Vec<(&str, &[usize])> = ADE_GROUPS
            .iter()
            .copied()
            .filter(|(k, _)| {
                needed.contains(*k)
                    || (*k == "sky" && (needed.contains("night_sky") || needed.contains("clouds")))
                    || (*k == "foliage" && wants_foliage)
            })
            .collect();
        let mut missing = Vec::new();
        for &(k, ids) in &active_groups {
            let cache_kind = format!("seg_{k}");
            if let Some((cw, ch, data)) = cache.load_map(src_hash, &cache_kind, &model_id) {
                raw.insert(k.to_string(), GrayMap::new(cw, ch, data).resize_bilinear(w, h));
            } else {
                missing.push((k, ids));
            }
        }
        if !missing.is_empty()
            && let Some(parser_arc) = scene_parser
        {
            let seg_input = crate::analyze::downscale_rgb(work_rgb, 640);
            let predicted = parser_arc.lock().unwrap().predict_groups(&seg_input, &missing)?;
            for (k, map) in predicted {
                let cache_kind = format!("seg_{k}");
                let _ = cache.save_map(src_hash, &cache_kind, &model_id, map.width, map.height, &map.data);
                raw.insert(k, map.resize_bilinear(w, h));
            }
        }
    }

    // 1b. Cached full-body parse maps (clothing, dress, pants, arms, legs, face, hair, hat)
    let has_body_face_box = if let Some(model_id) = body_parse_id {
        let mut found_fb = false;
        for &(k, _) in BODY_GROUPS {
            let cache_kind = format!("body_{k}");
            if let Some((cw, ch, data)) = cache.load_map(src_hash, &cache_kind, model_id) {
                if k == "face_box" {
                    found_fb = true;
                }
                raw.insert(cache_kind, GrayMap::new(cw, ch, data).resize_bilinear(w, h));
            }
        }
        found_fb
    } else {
        false
    };

    // 2. Face / part parsing (prefer tight `_facebox` cache, then `_crop`, then full)
    let resolved_face_id = face_parse_id
        .map(str::to_string)
        .or_else(|| face_parser.map(|p| p.lock().unwrap().id().to_string()));
    if needs_face_parse(needed)
        && let Some(model_id) = resolved_face_id
    {
        let fb_suffix = format!("{model_id}_facebox");
        let crop_suffix = format!("{model_id}_crop");
        let cache_key_suffix = if has_body_face_box {
            fb_suffix.clone()
        } else if work_matte.is_some() {
            crop_suffix.clone()
        } else {
            model_id.clone()
        };
        let mut missing = Vec::new();
        for &(k, ids) in FACE_GROUPS {
            let cache_kind = format!("face_{k}");
            if let Some((cw, ch, data)) = cache.load_map(src_hash, &cache_kind, &fb_suffix) {
                raw.insert(k.to_string(), GrayMap::new(cw, ch, data).resize_bilinear(w, h));
            } else if let Some((cw, ch, data)) = cache.load_map(src_hash, &cache_kind, &crop_suffix) {
                raw.insert(k.to_string(), GrayMap::new(cw, ch, data).resize_bilinear(w, h));
            } else if let Some((cw, ch, data)) = cache.load_map(src_hash, &cache_kind, &model_id) {
                raw.insert(k.to_string(), GrayMap::new(cw, ch, data).resize_bilinear(w, h));
            } else {
                missing.push((k, ids));
            }
        }
        if !missing.is_empty()
            && let Some(parser_arc) = face_parser
        {
            let (orig_w, orig_h) = src_rgb.dimensions();
            let (x0, y0, cw, ch) = compute_head_crop_box(orig_w, orig_h, matte);
            let crop_rgb = image::imageops::crop_imm(src_rgb, x0, y0, cw, ch).to_image();
            let predicted = parser_arc.lock().unwrap().predict_groups(&crop_rgb, &missing)?;
            let sx = w as f32 / orig_w.max(1) as f32;
            let sy = h as f32 / orig_h.max(1) as f32;
            let dx0 = (x0 as f32 * sx).floor() as u32;
            let dy0 = (y0 as f32 * sy).floor() as u32;
            let dcw = ((cw as f32 * sx).round() as u32).max(1).min(w.saturating_sub(dx0));
            let dch = ((ch as f32 * sy).round() as u32).max(1).min(h.saturating_sub(dy0));
            for (k, crop_map) in predicted {
                let mut proj = vec![0.0f32; w as usize * h as usize];
                let resized = crop_map.resize_bilinear(dcw, dch);
                for cy in 0..dch {
                    let dy = (dy0 + cy) as usize;
                    for cx in 0..dcw {
                        let dx = (dx0 + cx) as usize;
                        proj[dy * w as usize + dx] = resized.data[cy as usize * dcw as usize + cx as usize];
                    }
                }
                let proj_map = GrayMap::new(w, h, proj);
                let cache_kind = format!("face_{k}");
                let _ = cache.save_map(
                    src_hash,
                    &cache_kind,
                    &cache_key_suffix,
                    proj_map.width,
                    proj_map.height,
                    &proj_map.data,
                );
                raw.insert(k, proj_map);
            }
        }
    }

    Ok(raw)
}

fn compute_tight_face_crop_box(w: u32, h: u32, face_map: &GrayMap) -> Option<(u32, u32, u32, u32)> {
    let (mut min_x, mut min_y, mut max_x, mut max_y) = (face_map.width, face_map.height, 0u32, 0u32);
    let mut hits = 0usize;
    for y in 0..face_map.height {
        let row = y as usize * face_map.width as usize;
        for x in 0..face_map.width {
            if face_map.data[row + x as usize] > 0.45 {
                min_x = min_x.min(x);
                min_y = min_y.min(y);
                max_x = max_x.max(x);
                max_y = max_y.max(y);
                hits += 1;
            }
        }
    }
    if hits < 12 || max_x <= min_x || max_y <= min_y {
        return None;
    }
    let sx = w as f32 / face_map.width.max(1) as f32;
    let sy = h as f32 / face_map.height.max(1) as f32;
    let fx0 = min_x as f32 * sx;
    let fy0 = min_y as f32 * sy;
    let fx1 = max_x as f32 * sx;
    let fy1 = max_y as f32 * sy;
    let fw = fx1 - fx0;
    let fh = fy1 - fy0;
    let pad = fw.max(fh) * 0.45;
    let x0 = (fx0 - pad).max(0.0) as u32;
    let y0 = (fy0 - pad * 1.1).max(0.0) as u32;
    let x1 = (fx1 + pad).min(w as f32) as u32;
    let y1 = (fy1 + pad * 0.85).min(h as f32) as u32;
    let cw = x1.saturating_sub(x0).max(64).min(w - x0);
    let ch = y1.saturating_sub(y0).max(64).min(h - y0);
    Some((x0, y0, cw, ch))
}

fn compute_head_crop_box(w: u32, h: u32, matte: Option<&GrayMap>) -> (u32, u32, u32, u32) {
    let Some(m) = matte else {
        return (0, 0, w, h);
    };
    let (mut min_x, mut min_y, mut max_x, mut max_y) = (w, h, 0u32, 0u32);
    for y in 0..m.height {
        let row = y as usize * m.width as usize;
        for x in 0..m.width {
            if m.data[row + x as usize] > 0.35 {
                min_x = min_x.min(x);
                min_y = min_y.min(y);
                max_x = max_x.max(x);
                max_y = max_y.max(y);
            }
        }
    }
    if max_x <= min_x || max_y <= min_y {
        return (0, 0, w, h);
    }
    let sx = w as f32 / m.width as f32;
    let sy = h as f32 / m.height as f32;
    let bx0 = min_x as f32 * sx;
    let by0 = min_y as f32 * sy;
    let bx1 = max_x as f32 * sx;
    let by1 = max_y as f32 * sy;
    let bw = bx1 - bx0;
    let bh = by1 - by0;
    let head_h = (bh * 0.52).max(bw * 0.65).min(h as f32);
    let pad_x = bw * 0.16;
    let pad_top = head_h * 0.16;
    let x0 = (bx0 - pad_x).max(0.0) as u32;
    let y0 = (by0 - pad_top).max(0.0) as u32;
    let x1 = (bx1 + pad_x).min(w as f32) as u32;
    let y1 = (by0 + head_h + pad_top).min(h as f32) as u32;
    let cw = (x1.saturating_sub(x0)).max(64).min(w - x0);
    let ch = (y1.saturating_sub(y0)).max(64).min(h - y0);
    if cw * ch > (w * h * 4) / 5 {
        return (0, 0, w, h);
    }
    (x0, y0, cw, ch)
}
