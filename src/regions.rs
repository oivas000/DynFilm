use crate::analyze::{linear_to_srgb, rgb_luma};
use crate::cache::DiskCache;
use crate::composite::F32Image;
use crate::matte::GrayMap;
use crate::perceive::ParseModel;
use crate::recipe::RegionRule;
use anyhow::Result;
use image::RgbImage;
use std::collections::{BTreeMap, BTreeSet};
use std::sync::{Arc, Mutex};

/// Deterministic priority order so overlapping regions compose predictably
/// (environment first, tonal masks next, subject/portrait details last).
pub const REGION_PRIORITY: &[(&str, &str)] = &[
    // Scene / environment
    ("background", "Everything outside the main subject matte"),
    ("far_bg", "Distant background weighted by depth map"),
    ("near_bg", "Closer background weighted by depth map"),
    ("sky", "Day, twilight, or night sky (ADE20K class 2 + fallback)"),
    ("night_sky", "Dark sky region (sky weighted by low luminance)"),
    ("clouds", "Bright low-saturation cloud areas inside the sky"),
    ("water", "Water, sea, river, lake, pool, waterfall"),
    ("foliage", "Trees, grass, plants, flowers, palms, fields"),
    ("mountain", "Mountains, hills, large rock formations"),
    ("sand", "Sand, beach, desert ground"),
    ("ground", "Roads, sidewalks, paths, earth, dirt tracks"),
    ("buildings", "Buildings, houses, skyscrapers, towers, bridges"),
    ("vehicles", "Cars, buses, trucks, vans, boats, ships, bikes, planes"),
    ("animals", "Animals and pets"),
    ("food", "Food items"),
    ("lights", "Lamps, streetlights, traffic lights, glowing fixtures"),
    // Tonal / color math masks
    ("shadows", "Low-luminance shadow tones"),
    ("midtones", "Mid-luminance tones"),
    ("highlights", "High-luminance highlight tones"),
    ("hotspots", "Very bright specular lamps, windows, or glares"),
    ("whites", "Near-neutral bright whites and yellow-tinted creams"),
    // Subject / portrait parts
    ("subject", "Main foreground subject matte"),
    ("clothing", "Apparel/clothing parsed on the subject"),
    ("hat", "Hats/headwear"),
    ("hair", "Hair strands"),
    ("neck", "Neck area"),
    ("face", "Head/face skin, nose, brows, eyes, lips, and mouth"),
    ("skin", "Exposed skin (face, nose, ears, neck, or YCbCr fallback)"),
    ("eyebrows", "Left and right eyebrows"),
    ("eyes", "Left and right eyes"),
    ("lips", "Upper and lower lips"),
    ("mouth", "Inner mouth opening"),
    ("teeth", "Bright low-saturation teeth pixels inside the inner mouth"),
];

/// ADE20K 150-class groupings for SegFormer-B5/B3.
const ADE_GROUPS: &[(&str, &[usize])] = &[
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
const FACE_GROUPS: &[(&str, &[usize])] = &[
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
const BODY_GROUPS: &[(&str, &[usize])] = &[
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

pub fn priority_index(key: &str) -> usize {
    REGION_PRIORITY
        .iter()
        .position(|(k, _)| *k == key)
        .unwrap_or(REGION_PRIORITY.len())
}

pub fn print_supported_regions() {
    println!("{:<14} {}", "REGION", "DESCRIPTION");
    for (k, desc) in REGION_PRIORITY {
        println!("{:<14} {}", k, desc);
    }
}

/// Collects every region key referenced directly or via `intersect`/`exclude`.
pub fn collect_needed_regions(rules: &BTreeMap<String, RegionRule>) -> BTreeSet<String> {
    let mut needed = BTreeSet::new();
    for (k, r) in rules {
        if r.is_noop() {
            continue;
        }
        needed.insert(k.clone());
        if let Some(ref inter) = r.intersect {
            needed.insert(inter.clone());
        }
        if let Some(ref excl) = r.exclude {
            needed.insert(excl.clone());
        }
    }
    needed
}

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

/// Computes a tight square-ish crop around the Face region detected by `segformer-b2-clothes`.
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

/// Builds all needed region masks at a compact working resolution (`<= 1024 px` long edge)
/// from cached semantic/face parse outputs (and/or live parsers if provided), with pure-Rust
/// fallbacks for missing models or derived regions (`night_sky`, `teeth`, `clouds`, etc.).
#[allow(clippy::too_many_arguments)]
pub fn build_region_masks(
    src_rgb: &RgbImage,
    src_hash: &str,
    needed: &BTreeSet<String>,
    matte: Option<&GrayMap>,
    depth: Option<&GrayMap>,
    cache: &DiskCache,
    scene_parse_id: Option<&str>,
    body_parse_id: Option<&str>,
    face_parse_id: Option<&str>,
    scene_parser: Option<&Arc<Mutex<Box<dyn ParseModel>>>>,
    face_parser: Option<&Arc<Mutex<Box<dyn ParseModel>>>>,
) -> Result<BTreeMap<String, GrayMap>> {
    // Work at compact resolution (<= 1024 px long edge) to prevent multi-GB RAM spikes on 24-50 MP photos.
    let work_rgb = crate::analyze::downscale_rgb(src_rgb, 1024);
    let (w, h) = work_rgb.dimensions();
    let work_matte = matte.map(|m| m.resize_bilinear(w, h));
    let work_depth = depth.map(|d| d.resize_bilinear(w, h));
    let mut raw: BTreeMap<String, GrayMap> = BTreeMap::new();

    // 1. Scene parsing (load from cache using model ID even when the live session is already dropped)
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
            let seg_input = crate::analyze::downscale_rgb(&work_rgb, 640);
            let predicted = parser_arc.lock().unwrap().predict_groups(&seg_input, &missing)?;
            for (k, map) in predicted {
                let cache_kind = format!("seg_{k}");
                let _ = cache.save_map(src_hash, &cache_kind, &model_id, map.width, map.height, &map.data);
                raw.insert(k, map.resize_bilinear(w, h));
            }
        }
    }

    // 1b. Load cached full-body parse maps (clothing, dress, pants, arms, legs, face, hair, hat)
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

    // 2. Face / human parsing (prefer tight `_facebox` cache when available, then `_crop`, then full)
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
            // Crop from full-res source for maximum teeth/eye sharpness, then project onto work grid.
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

    // 3. Assemble requested masks at compact working resolution (drop `raw` right after)
    let mut out: BTreeMap<String, GrayMap> = BTreeMap::new();
    for key in needed {
        if let Some(m) = resolve_single_mask(
            key,
            &work_rgb,
            work_matte.as_ref(),
            work_depth.as_ref(),
            &raw,
        ) {
            out.insert(key.clone(), m);
        }
    }
    Ok(out)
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
    // Focus on the upper 52% of the subject bbox (head, face, neck, upper torso) padded nicely.
    let head_h = (bh * 0.52).max(bw * 0.65).min(h as f32);
    let pad_x = bw * 0.16;
    let pad_top = head_h * 0.16;
    let x0 = (bx0 - pad_x).max(0.0) as u32;
    let y0 = (by0 - pad_top).max(0.0) as u32;
    let x1 = (bx1 + pad_x).min(w as f32) as u32;
    let y1 = (by0 + head_h + pad_top).min(h as f32) as u32;
    let cw = (x1.saturating_sub(x0)).max(64).min(w - x0);
    let ch = (y1.saturating_sub(y0)).max(64).min(h - y0);
    // If crop is almost the entire frame, skip cropping.
    if cw * ch > (w * h * 4) / 5 {
        return (0, 0, w, h);
    }
    (x0, y0, cw, ch)
}

fn resolve_single_mask(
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
                // Smoothly keep dark/night skies and fade out daytime blue skies.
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
        "skin" => {
            // Prefer true semantic full-body skin (`segformer-b2-clothes` face + arms + legs)
            // combined with fine `face-parsing-b5` face/ears/neck, cleanly excluding clothes/hair/lips/eyes/mouth.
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
                // Only fall back to YCbCr arm/hand heuristic when body_skin is missing.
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

                    // When `body_clothing` and `body_body_skin` come from the same full-body parser,
                    // let them compete by probability margin so soft sleeve/cuff halos never suppress
                    // confident skin pixels (e.g. skin=0.66, cloth=0.29 stays 100% skin).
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
                    let part_keep = 1.0 - smoothstep(0.30, 0.65, part_excl);
                    let sharp_skin = smoothstep(0.18, 0.55, s_prob);
                    data[i] = (sharp_skin * cloth_keep * part_keep).clamp(0.0, 1.0);
                }
                Some(GrayMap::new(w, h, data))
            } else {
                Some(heuristic_skin_mask(src_rgb, matte))
            }
        }
        "face" => {
            let parts = ["skin_face", "eyebrows", "eyes", "lips", "mouth"];
            if parts.iter().any(|p| raw.contains_key(*p)) {
                let mut data = vec![0.0f32; n];
                for p in parts {
                    if let Some(m) = raw.get(p) {
                        for (d, &v) in data.iter_mut().zip(m.data.iter()) {
                            *d = (*d + v).clamp(0.0, 1.0);
                        }
                    }
                }
                Some(GrayMap::new(w, h, data))
            } else {
                raw.get("body_face_box").cloned()
            }
        }
        "clothing" => {
            let base_cloth = raw.get("body_clothing").or_else(|| raw.get("clothing"))?;
            let body_skin = raw.get("body_body_skin");
            let face_skin = raw.get("skin_face");
            let neck = raw.get("neck");
            if body_skin.is_some() || face_skin.is_some() || neck.is_some() {
                let mut data = vec![0.0f32; n];
                for i in 0..n {
                    let cp = base_cloth.data[i];
                    let sp = [body_skin, face_skin, neck]
                        .into_iter()
                        .flatten()
                        .fold(0.0f32, |acc, sm| acc.max(sm.data[i]));
                    // Suppress soft clothing tails where skin is competitive or dominant so
                    // garment saturation edits do not bleed onto adjacent wrists, hands, or neck.
                    let skin_cut = if sp > 0.12 {
                        smoothstep(-0.10, 0.10, cp - sp)
                    } else {
                        1.0
                    };
                    data[i] = (cp * skin_cut).clamp(0.0, 1.0);
                }
                Some(GrayMap::new(w, h, data))
            } else {
                Some(base_cloth.clone())
            }
        }
        "hair" => combine_max_opt(raw.get("body_hair"), raw.get("hair")),
        "hat" => combine_max_opt(raw.get("body_hat"), raw.get("hat")),
        "lips" => {
            // Tighten the soft softmax logit tail so lip color stays strictly inside the lip line
            // and never bleeds onto adjacent skin, chin, or teeth.
            let raw_lips = raw.get("lips")?;
            let mouth = raw.get("mouth");
            let mut data = vec![0.0f32; n];
            for i in 0..n {
                let sharp = smoothstep(0.36, 0.72, raw_lips.data[i]);
                let mouth_cut = mouth
                    .map(|mm| 1.0 - smoothstep(0.25, 0.55, mm.data[i]))
                    .unwrap_or(1.0);
                data[i] = (sharp * mouth_cut).clamp(0.0, 1.0);
            }
            Some(GrayMap::new(w, h, data))
        }
        "eyes" => raw.get("eyes").map(|m| {
            let data = m.data.iter().map(|&v| smoothstep(0.10, 0.50, v)).collect();
            GrayMap::new(w, h, data)
        }),
        "eyebrows" => raw.get("eyebrows").map(|m| {
            let data = m.data.iter().map(|&v| smoothstep(0.28, 0.65, v)).collect();
            GrayMap::new(w, h, data)
        }),
        "neck" | "mouth" => raw.get(key).cloned(),
        "teeth" => {
            // Intersect semantic inner-mouth mask with bright non-red pixel check.
            // Using g/r handles both daylight teeth and yellow/tungsten-lit teeth while
            // rejecting red gums, tongue, and dark oral-cavity gaps.
            let mouth = raw.get("mouth")?;
            let mut data = vec![0.0f32; n];
            for (i, px) in src_rgb.pixels().enumerate() {
                let mp = mouth.data[i];
                if mp < 0.08 {
                    continue;
                }
                let r = px[0] as f32 / 255.0;
                let g = px[1] as f32 / 255.0;
                let b = px[2] as f32 / 255.0;
                let luma = rgb_luma(r, g, b);
                let g_over_r = g / r.max(1e-3);
                let bright = smoothstep(0.24, 0.46, luma);
                let non_red = smoothstep(0.58, 0.76, g_over_r);
                data[i] = (mp * bright * non_red).clamp(0.0, 1.0);
            }
            Some(GrayMap::new(w, h, data))
        }
        _ => raw.get(key).cloned(),
    }
}

fn combine_max_opt(a: Option<&GrayMap>, b: Option<&GrayMap>) -> Option<GrayMap> {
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
            // Push confident skin tones cleanly to 1.0 so desaturation leaves no warm/yellow remnant.
            let sharp_prob = smoothstep(0.18, 0.55, prob);
            let m = matte.map(|mm| mm.data[i].clamp(0.0, 1.0)).unwrap_or(1.0);
            (sharp_prob * m).clamp(0.0, 1.0)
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

/// Applies all active region rules in deterministic priority order over linear float32 `img`.
/// Returns `(region_key, coverage_percent)` for each applied region.
pub fn apply_region_adjustments(
    img: &mut F32Image,
    rules: &BTreeMap<String, RegionRule>,
    masks: &BTreeMap<String, GrayMap>,
) -> Vec<(String, f32)> {
    let mut active: Vec<(&String, &RegionRule)> = rules
        .iter()
        .filter(|(_, r)| !r.is_noop())
        .collect();
    active.sort_by_key(|(k, _)| priority_index(k.as_str()));

    let (w, h) = (img.width as usize, img.height as usize);
    let mut report = Vec::new();

    for (key, rule) in active {
        let Some(base_mask) = masks.get(key) else {
            continue;
        };
        // Combine and feather at the compact mask resolution (~1 MP) instead of full 33 MP.
        let (mw, mh) = (base_mask.width as usize, base_mask.height as usize);
        let mut eff = base_mask.data.clone();
        if let Some(ref inter_key) = rule.intersect
            && let Some(inter_m) = masks.get(inter_key)
        {
            for (v, &iv) in eff.iter_mut().zip(inter_m.data.iter()) {
                *v *= iv.clamp(0.0, 1.0);
            }
        }
        if let Some(ref excl_key) = rule.exclude
            && let Some(excl_m) = masks.get(excl_key)
        {
            for (v, &ev) in eff.iter_mut().zip(excl_m.data.iter()) {
                *v *= 1.0 - ev.clamp(0.0, 1.0);
            }
        }
        if rule.feather > 0.5 {
            eff = box_blur_f32(&eff, mw, mh, rule.feather.round() as usize);
        }
        let eff_map = GrayMap::new(base_mask.width, base_mask.height, eff);
        let active_px = eff_map.data.iter().filter(|&&v| v > 0.1).count();
        let coverage = active_px as f32 / eff_map.data.len().max(1) as f32 * 100.0;
        report.push((key.clone(), coverage));
        if active_px == 0 {
            continue;
        }

        // Optional local contrast / sharpening luma reference buffers
        let fine_blur = if rule.sharpen > 1e-4 {
            Some(blur_luma(img, 1))
        } else {
            None
        };
        let wide_blur = if rule.clarity.abs() > 1e-4 {
            let rad = ((w.min(h) as f32 * 0.008).round() as usize).clamp(4, 16);
            Some(blur_luma(img, rad))
        } else {
            None
        };

        let exp_mult = 2.0f32.powf(rule.exposure_ev);
        let temp_norm = (rule.temp_shift_k / 2000.0).clamp(-1.0, 1.0);
        let r_gain = (1.0 + temp_norm * 0.15).clamp(0.72, 1.32);
        let b_gain = (1.0 - temp_norm * 0.18).clamp(0.72, 1.32);
        let g_gain = (1.0 - (rule.tint_shift / 120.0)).clamp(0.78, 1.25);
        let target_srgb = if rule.color_blend > 1e-4 {
            rule.target_color
                .as_deref()
                .and_then(crate::recipe::parse_hex_srgb)
        } else {
            None
        };
        let is_eyes_color_mode = key == "eyes"
            && (target_srgb.is_some()
                || rule.hue_shift.abs() > 0.05
                || rule.temp_shift_k.abs() > 200.0
                || rule.sat_shift > 0.05);
        // For eye recoloring/tinting on real portraits, replace the coarse stride-4 `face-parsing-b5`
        // eye blob with a crisp per-eye geometric iris circle fitted on full-res image pixels.
        // This eliminates blue bleed onto eyelids, lashes, waterlines, and sclera, and normalizes
        // left/right eye confidence independently.
        let eye_iris_pixels: Option<Vec<(usize, f32)>> = if is_eyes_color_mode && w >= 16 && h >= 16 {
            Some(detect_eye_iris_pixels(img, &eff_map))
        } else {
            None
        };
        let is_eyes_target_fallback =
            key == "eyes" && target_srgb.is_some() && eye_iris_pixels.is_none();
        let eye_p90_luma = if is_eyes_target_fallback {
            let mut lumas: Vec<f32> = Vec::new();
            let stride = (img.data.len() / 50_000).max(1);
            let iw = if w > 1 { 1.0 / (w - 1) as f32 } else { 0.0 };
            let ih = if h > 1 { 1.0 / (h - 1) as f32 } else { 0.0 };
            for i in (0..img.data.len()).step_by(stride) {
                let u = (i % w) as f32 * iw;
                let v = (i / w) as f32 * ih;
                if eff_map.sample_bilinear(u, v) > 0.35 {
                    let c = img.data[i];
                    lumas.push(rgb_luma(
                        linear_to_srgb(c[0]),
                        linear_to_srgb(c[1]),
                        linear_to_srgb(c[2]),
                    ));
                }
            }
            if lumas.len() >= 4 {
                lumas.sort_by(|a, b| a.total_cmp(b));
                lumas[(lumas.len() * 9) / 10]
            } else {
                0.70
            }
        } else {
            1.0
        };

        let inv_w = if w > 1 { 1.0 / (w - 1) as f32 } else { 0.0 };
        let inv_h = if h > 1 { 1.0 / (h - 1) as f32 } else { 0.0 };

        let apply_px = |i: usize, raw_a: f32, img: &mut F32Image| {
            let alpha = (raw_a * rule.strength).clamp(0.0, 1.0);
            if alpha < 1e-4 {
                return;
            }
            let src = img.data[i];
            let mut r = src[0];
            let mut g = src[1];
            let mut b = src[2];

            // Exposure & WB
            r *= exp_mult * r_gain;
            g *= exp_mult * g_gain;
            b *= exp_mult * b_gain;

            // Whitening (removes yellow bias and lifts luminance cleanly — ideal for teeth/whites)
            if rule.whiten > 1e-4 {
                let w_s = rule.whiten;
                let l = rgb_luma(r, g, b);
                // Strongly reduce yellow/warm chroma (even after global/subject saturation boosts).
                let desat = (w_s * 0.88).clamp(0.0, 0.95);
                r = r * (1.0 - desat) + l * desat;
                g = g * (1.0 - desat) + l * desat;
                b = b * (1.0 - desat) + l * desat;
                // Neutralize residual yellow cast and gently brighten in linear light.
                r *= 1.0 + w_s * 0.04;
                g *= 1.0 + w_s * 0.08;
                b *= 1.0 + w_s * 0.30;
            }

            // Dehaze (gentle black-floor tightening)
            if rule.dehaze > 1e-4 {
                let black = rule.dehaze * 0.08;
                let scale = 1.0 / (1.0 - black).max(0.2);
                r = ((r - black) * scale).max(0.0);
                g = ((g - black) * scale).max(0.0);
                b = ((b - black) * scale).max(0.0);
            }

            // Contrast around mid-gray (0.18 linear)
            if rule.contrast.abs() > 1e-4 {
                let p = (1.0 + rule.contrast * 0.9).clamp(0.35, 2.2);
                let pivot = 0.18f32;
                r = pivot * (r.max(1e-6) / pivot).powf(p);
                g = pivot * (g.max(1e-6) / pivot).powf(p);
                b = pivot * (b.max(1e-6) / pivot).powf(p);
            }

            // Hue rotation (only if requested)
            if rule.hue_shift.abs() > 0.05 {
                let (hh, ss, vv) = rgb_to_hsv(r.clamp(0.0, 1.0), g.clamp(0.0, 1.0), b.clamp(0.0, 1.0));
                let mut nh = (hh + rule.hue_shift) % 360.0;
                if nh < 0.0 {
                    nh += 360.0;
                }
                let (nr, ng, nb) = hsv_to_rgb(nh, ss, vv);
                r = nr;
                g = ng;
                b = nb;
            }

            // Saturation & Vibrance
            if rule.sat_shift.abs() > 1e-4 || rule.vibrance.abs() > 1e-4 {
                let l = rgb_luma(r, g, b);
                let max_c = r.max(g).max(b);
                let min_c = r.min(g).min(b);
                let cur_sat = if max_c > 1e-4 {
                    (max_c - min_c) / max_c
                } else {
                    0.0
                };
                let vib_boost = rule.vibrance * (1.0 - cur_sat);
                let sat_mult = (1.0 + rule.sat_shift + vib_boost).clamp(0.0, 2.4);
                r = l + (r - l) * sat_mult;
                g = l + (g - l) * sat_mult;
                b = l + (b - l) * sat_mult;
            }

            // Optional absolute target color (luminance-preserving Color blend mode)
            if let Some([tr, tg, tb]) = target_srgb {
                let mut cb = rule.color_blend.clamp(0.0, 1.0);
                let rs = linear_to_srgb(r.clamp(0.0, 1.0));
                let gs = linear_to_srgb(g.clamp(0.0, 1.0));
                let bs = linear_to_srgb(b.clamp(0.0, 1.0));
                if is_eyes_target_fallback {
                    let pl = rgb_luma(rs, gs, bs);
                    let max_c = rs.max(gs).max(bs);
                    let sat = if max_c > 1e-4 {
                        (max_c - rs.min(gs).min(bs)) / max_c
                    } else {
                        0.0
                    };
                    let rel_l = pl / eye_p90_luma.max(0.22);
                    let sclera_w = smoothstep(0.42, 0.68, rel_l) * (1.0 - smoothstep(0.42, 0.65, sat));
                    cb *= 1.0 - sclera_w;
                }
                let [cr, cg, cb_col] = blend_color_preserve_luma([rs, gs, bs], [tr, tg, tb]);
                r = crate::analyze::srgb_to_linear(rs * (1.0 - cb) + cr * cb);
                g = crate::analyze::srgb_to_linear(gs * (1.0 - cb) + cg * cb);
                b = crate::analyze::srgb_to_linear(bs * (1.0 - cb) + cb_col * cb);
            }

            // Clarity & Sharpening (luminance-preserving unsharp mask)
            let base_l = rgb_luma(src[0], src[1], src[2]);
            let mut delta_l = 0.0f32;
            if let Some(ref fb) = fine_blur {
                delta_l += (base_l - fb[i]) * rule.sharpen * 1.4;
            }
            if let Some(ref wb) = wide_blur {
                delta_l += (base_l - wb[i]) * rule.clarity * 0.9;
            }
            if delta_l.abs() > 1e-5 {
                let cur_l = rgb_luma(r, g, b).max(1e-4);
                let target_l = (cur_l + delta_l).clamp(0.0, 1.0);
                let ratio = (target_l / cur_l).clamp(0.5, 1.8);
                r *= ratio;
                g *= ratio;
                b *= ratio;
            }

            img.data[i] = [
                (src[0] * (1.0 - alpha) + r.clamp(0.0, 1.0) * alpha).clamp(0.0, 1.0),
                (src[1] * (1.0 - alpha) + g.clamp(0.0, 1.0) * alpha).clamp(0.0, 1.0),
                (src[2] * (1.0 - alpha) + b.clamp(0.0, 1.0) * alpha).clamp(0.0, 1.0),
            ];
        };

        if let Some(ref sparse_iris) = eye_iris_pixels {
            for &(i, a) in sparse_iris {
                apply_px(i, a, img);
            }
        } else {
            for i in 0..img.data.len() {
                let u = (i % w) as f32 * inv_w;
                let v = (i / w) as f32 * inv_h;
                let raw_a = eff_map.sample_bilinear(u, v);
                apply_px(i, raw_a, img);
            }
        }
    }

    report
}

fn detect_eye_iris_pixels(img: &F32Image, eye_mask: &GrayMap) -> Vec<(usize, f32)> {
    let (w, h) = (img.width as usize, img.height as usize);
    let max_dim = eye_mask.width.max(eye_mask.height).max(1);
    let s = (256.0 / max_dim as f32).min(1.0);
    let sw = ((eye_mask.width as f32 * s).round() as usize).max(1);
    let sh = ((eye_mask.height as f32 * s).round() as usize).max(1);
    let sm = eye_mask.resize_bilinear(sw as u32, sh as u32);

    // 1. Find individual eye blobs via BFS (low threshold catches weaker side/small eyes).
    let mut visited = vec![false; sw * sh];
    let mut boxes: Vec<(usize, usize, usize, usize)> = Vec::new();
    for sy in 0..sh {
        for sx in 0..sw {
            let idx = sy * sw + sx;
            if visited[idx] || sm.data[idx] < 0.08 {
                continue;
            }
            let mut stack = vec![(sx, sy)];
            visited[idx] = true;
            let (mut min_x, mut max_x, mut min_y, mut max_y) = (sx, sx, sy, sy);
            let mut cnt = 0usize;
            while let Some((cx, cy)) = stack.pop() {
                cnt += 1;
                min_x = min_x.min(cx);
                max_x = max_x.max(cx);
                min_y = min_y.min(cy);
                max_y = max_y.max(cy);
                for (dx, dy) in [(-1isize, 0isize), (1, 0), (0, -1), (0, 1)] {
                    let nx = cx as isize + dx;
                    let ny = cy as isize + dy;
                    if nx >= 0 && ny >= 0 && (nx as usize) < sw && (ny as usize) < sh {
                        let nidx = ny as usize * sw + nx as usize;
                        if !visited[nidx] && sm.data[nidx] >= 0.08 {
                            visited[nidx] = true;
                            stack.push((nx as usize, ny as usize));
                        }
                    }
                }
            }
            if cnt >= 2 {
                let fx = w as f32 / sw as f32;
                let fy = h as f32 / sh as f32;
                let bx0 = (min_x as f32 * fx).floor() as usize;
                let bx1 = (((max_x + 1) as f32 * fx).ceil() as usize).min(w);
                let by0 = (min_y as f32 * fy).floor() as usize;
                let by1 = (((max_y + 1) as f32 * fy).ceil() as usize).min(h);
                let bw = bx1.saturating_sub(bx0);
                let bh = by1.saturating_sub(by0);
                let px = ((bw as f32 * 0.30).round() as usize).max(10);
                let py = ((bh as f32 * 0.40).round() as usize).max(10);
                boxes.push((
                    bx0.saturating_sub(px),
                    by0.saturating_sub(py),
                    (bx1 + px).min(w),
                    (by1 + py).min(h),
                ));
            }
        }
    }

    // 2. Fit a crisp iris circle independently inside each eye ROI.
    let mut out = Vec::new();
    let inv_w = if w > 1 { 1.0 / (w - 1) as f32 } else { 0.0 };
    let inv_h = if h > 1 { 1.0 / (h - 1) as f32 } else { 0.0 };

    // Precompute horizontal limbal-ring angles (left & right arcs avoid top/bottom lashes).
    let mut angles_right = [0.0f32; 9];
    let mut angles_left = [0.0f32; 9];
    for k in 0..9 {
        let a = -0.65 + 1.30 * (k as f32 / 8.0);
        angles_right[k] = a;
        angles_left[k] = std::f32::consts::PI + a;
    }
    let mut grid_pts: Vec<(f32, f32)> = Vec::new();
    for iy in 0..7 {
        let dy = -0.80 + 1.60 * (iy as f32 / 6.0);
        for ix in 0..7 {
            let dx = -0.80 + 1.60 * (ix as f32 / 6.0);
            if dx * dx + dy * dy <= 0.68 {
                grid_pts.push((dx, dy));
            }
        }
    }

    for (x0, y0, x1, y1) in boxes.into_iter().take(8) {
        let rw = x1.saturating_sub(x0);
        let rh = y1.saturating_sub(y0);
        if rw < 12 || rh < 8 {
            continue;
        }
        // Normalize eye probability inside this ROI independently so weak right eyes match left eyes.
        let mut roi_p = vec![0.0f32; rw * rh];
        let mut pmax = 0.0f32;
        for ry in 0..rh {
            let v = (y0 + ry) as f32 * inv_h;
            for rx in 0..rw {
                let u = (x0 + rx) as f32 * inv_w;
                let pv = eye_mask.sample_bilinear(u, v).clamp(0.0, 1.0);
                roi_p[ry * rw + rx] = pv;
                pmax = pmax.max(pv);
            }
        }
        if pmax < 0.08 {
            continue;
        }
        for pv in &mut roi_p {
            *pv /= pmax;
        }

        // Work at normalized 64px width so tiny and giant eyes fit symmetrically.
        let scale = 64.0 / rw.max(1) as f32;
        let dw = ((rw as f32 * scale).round() as usize).max(24);
        let dh = ((rh as f32 * scale).round() as usize).max(18);
        let mut l_s = vec![0.0f32; dw * dh];
        let mut s_s = vec![0.0f32; dw * dh];
        let mut p_s = vec![0.0f32; dw * dh];
        let mut core_lumas = Vec::new();
        for dy in 0..dh {
            let fy = (dy as f32 / (dh - 1).max(1) as f32) * (rh - 1) as f32;
            let ry = (fy.round() as usize).min(rh - 1);
            for dx in 0..dw {
                let fx = (dx as f32 / (dw - 1).max(1) as f32) * (rw - 1) as f32;
                let rx = (fx.round() as usize).min(rw - 1);
                let c = img.data[(y0 + ry) * w + (x0 + rx)];
                let rs = linear_to_srgb(c[0]);
                let gs = linear_to_srgb(c[1]);
                let bs = linear_to_srgb(c[2]);
                let l = rgb_luma(rs, gs, bs);
                let maxc = rs.max(gs).max(bs);
                let sat = if maxc > 1e-4 { (maxc - rs.min(gs).min(bs)) / maxc } else { 0.0 };
                let pv = roi_p[ry * rw + rx];
                let idx = dy * dw + dx;
                l_s[idx] = l;
                s_s[idx] = sat;
                p_s[idx] = pv;
                if pv > 0.30 {
                    core_lumas.push(l);
                }
            }
        }
        if core_lumas.len() < 8 {
            continue;
        }
        core_lumas.sort_by(|a, b| a.total_cmp(b));
        let p90 = core_lumas[(core_lumas.len() * 9) / 10].max(0.25);

        let mut sclera_s = vec![0.0f32; dw * dh];
        for i in 0..dw * dh {
            // Allow wider saturation on sclera because global/subject grading may already have
            // warmed eye whites before the `eyes` rule runs.
            sclera_s[i] = smoothstep(0.42 * p90, 0.78 * p90, l_s[i])
                * (1.0 - smoothstep(0.38, 0.68, s_s[i]));
        }

        let (mut mx0, mut mx1, mut my0, mut my1) = (dw, 0usize, dh, 0usize);
        for dy in 0..dh {
            for dx in 0..dw {
                if p_s[dy * dw + dx] > 0.35 {
                    mx0 = mx0.min(dx);
                    mx1 = mx1.max(dx);
                    my0 = my0.min(dy);
                    my1 = my1.max(dy);
                }
            }
        }
        if mx1 <= mx0 || my1 <= my0 {
            continue;
        }
        let ew = (mx1 - mx0).max(1) as f32;
        let eh = (my1 - my0).max(1) as f32;
        let r_min = (dw as f32 * 0.11).max(4.5);
        let r_max = ((dw as f32 * 0.24).min(dh as f32 * 0.42)).max(r_min + 2.0);
        let cx_lo = (mx0 as f32 + ew * 0.10).round().max(2.0) as usize;
        let cx_hi = ((mx1 as f32 - ew * 0.10).round() as usize).min(dw.saturating_sub(3));
        let cy_lo = (my0 as f32 + eh * 0.15).round().max(2.0) as usize;
        let cy_hi = ((my1 as f32 - eh * 0.05).round() as usize).min(dh.saturating_sub(3));
        if cx_hi < cx_lo || cy_hi < cy_lo {
            continue;
        }
        let step_y = ((cy_hi - cy_lo) / 14).max(1);
        let step_x = ((cx_hi - cx_lo) / 18).max(1);

        let mut best_score = f32::NEG_INFINITY;
        let mut best: Option<(f32, f32, f32)> = None;
        for ri in 0..13 {
            let rad = r_min + (r_max - r_min) * (ri as f32 / 12.0);
            for cy in (cy_lo..=cy_hi).step_by(step_y) {
                let cfy = cy as f32;
                for cx in (cx_lo..=cx_hi).step_by(step_x) {
                    let cfx = cx as f32;
                    let mut inner_l = 0.0f32;
                    let mut inner_p = 0.0f32;
                    for &(gx, gy) in &grid_pts {
                        let px = (cfx + gx * rad).round().clamp(0.0, (dw - 1) as f32) as usize;
                        let py = (cfy + gy * rad).round().clamp(0.0, (dh - 1) as f32) as usize;
                        let idx = py * dw + px;
                        inner_l += l_s[idx];
                        inner_p += p_s[idx];
                    }
                    let inv_g = 1.0 / grid_pts.len() as f32;
                    inner_l *= inv_g;
                    inner_p *= inv_g;
                    if inner_p < 0.30 {
                        continue;
                    }

                    let arc_stats = |angles: &[f32; 9]| -> (f32, f32, f32, f32) {
                        let (mut gsum, mut sc_out, mut sc_in, mut lo_sum) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
                        for &a in angles {
                            let ca = a.cos();
                            let sa = a.sin();
                            let xin = (cfx + ca * rad * 0.84).round().clamp(0.0, (dw - 1) as f32) as usize;
                            let yin = (cfy + sa * rad * 0.84).round().clamp(0.0, (dh - 1) as f32) as usize;
                            let xout = (cfx + ca * rad * 1.28).round().clamp(0.0, (dw - 1) as f32) as usize;
                            let yout = (cfy + sa * rad * 1.28).round().clamp(0.0, (dh - 1) as f32) as usize;
                            let i_in = yin * dw + xin;
                            let i_out = yout * dw + xout;
                            gsum += l_s[i_out] - l_s[i_in];
                            sc_out += sclera_s[i_out];
                            sc_in += sclera_s[i_in];
                            lo_sum += l_s[i_out];
                        }
                        let inv_n = 1.0 / 9.0;
                        (gsum * inv_n, sc_out * inv_n, sc_in * inv_n, lo_sum * inv_n)
                    };
                    let (gr, scr, scir, lor) = arc_stats(&angles_right);
                    let (gl, scl, scil, lol) = arc_stats(&angles_left);
                    let grad_score = 0.60 * gl.min(gr) + 0.40 * (gl + gr) * 0.5;
                    let sclera_score = 0.65 * scl.min(scr) + 0.35 * (scl + scr) * 0.5;
                    let inner_sclera_pen = 0.5 * (scil + scir);
                    let outer_l = 0.5 * (lol + lor);
                    let score = grad_score * 1.5
                        + sclera_score * 1.6
                        + (outer_l - inner_l) * 1.3
                        - inner_sclera_pen * 1.4
                        + inner_p * 0.20;
                    if score > best_score {
                        best_score = score;
                        best = Some((cfx / scale, cfy / scale, rad / scale));
                    }
                }
            }
        }

        if best_score < 0.35 {
            continue;
        }
        let Some((cx, cy, rad)) = best else {
            continue;
        };

        // 3. Emit crisp feathered iris pixels kept strictly inside the dark limbal ring so
        // bright sclera pixels never pick up a glowing blue halo beneath or around the iris.
        let p90_f = p90;
        let rx0 = (cx - rad * 0.98).floor().max(0.0) as usize;
        let rx1 = ((cx + rad * 0.98).ceil() as usize).min(rw);
        let ry0 = (cy - rad * 0.98).floor().max(0.0) as usize;
        let ry1 = ((cy + rad * 0.98).ceil() as usize).min(rh);
        for ry in ry0..ry1 {
            let dy = ry as f32 - cy;
            for rx in rx0..rx1 {
                let dx = rx as f32 - cx;
                let dist = (dx * dx + dy * dy).sqrt();
                let circle = 1.0 - smoothstep(rad * 0.78, rad * 0.94, dist);
                if circle < 1e-4 {
                    continue;
                }
                let img_idx = (y0 + ry) * w + (x0 + rx);
                let c = img.data[img_idx];
                let rs = linear_to_srgb(c[0]);
                let gs = linear_to_srgb(c[1]);
                let bs = linear_to_srgb(c[2]);
                let luma = rgb_luma(rs, gs, bs);
                let maxc = rs.max(gs).max(bs);
                let sat = if maxc > 1e-4 { (maxc - rs.min(gs).min(bs)) / maxc } else { 0.0 };
                // Inner catchlights stay safe; at the outer rim, cut off any brightening toward sclera.
                let rim_w = smoothstep(rad * 0.62, rad * 0.88, dist);
                let bright_sclera = smoothstep(0.60 * p90_f, 0.88 * p90_f, luma)
                    * (1.0 - smoothstep(0.24, 0.42, sat));
                let rim_sclera = rim_w
                    * smoothstep(0.36 * p90_f, 0.62 * p90_f, luma)
                    * (1.0 - smoothstep(0.35, 0.62, sat));
                let warm_lid = smoothstep(0.06, 0.16, rs - bs)
                    * smoothstep(0.25 * p90_f, 0.55 * p90_f, luma)
                    * (1.0 - smoothstep(-0.30 * rad, -0.05 * rad, dy));
                let lower_rim_sclera = smoothstep(rad * 0.52, rad * 0.78, dy)
                    * smoothstep(0.30 * p90_f, 0.52 * p90_f, luma);
                let alpha = (circle
                    * (1.0 - bright_sclera)
                    * (1.0 - rim_sclera)
                    * (1.0 - warm_lid)
                    * (1.0 - lower_rim_sclera))
                    .clamp(0.0, 1.0);
                if alpha >= 1e-4 {
                    out.push((img_idx, alpha));
                }
            }
        }
    }
    out
}

fn blur_luma(img: &F32Image, radius: usize) -> Vec<f32> {
    let luma: Vec<f32> = img
        .data
        .iter()
        .map(|c| rgb_luma(linear_to_srgb(c[0]), linear_to_srgb(c[1]), linear_to_srgb(c[2])))
        .collect();
    let blurred_srgb = box_blur_f32(&luma, img.width as usize, img.height as usize, radius);
    // Return in linear space to match compositing deltas.
    blurred_srgb
        .into_iter()
        .map(crate::analyze::srgb_to_linear)
        .collect()
}

fn box_blur_f32(src: &[f32], w: usize, h: usize, radius: usize) -> Vec<f32> {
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
fn blend_color_preserve_luma(base: [f32; 3], target: [f32; 3]) -> [f32; 3] {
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

fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    let t = ((x - edge0) / (edge1 - edge0).max(1e-6)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

fn rgb_to_hsv(r: f32, g: f32, b: f32) -> (f32, f32, f32) {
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

fn hsv_to_rgb(h: f32, s: f32, v: f32) -> (f32, f32, f32) {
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

#[cfg(test)]
mod tests {
    use super::*;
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
    fn teeth_mask_refines_inner_mouth_for_daylight_and_warm_lighting() {
        let mut img = RgbImage::new(3, 1);
        img.put_pixel(0, 0, Rgb([215, 208, 190])); // daylight tooth
        img.put_pixel(1, 0, Rgb([229, 193, 97]));  // tungsten-lit tooth
        img.put_pixel(2, 0, Rgb([150, 50, 55]));   // gum/tongue
        let mut raw = BTreeMap::new();
        raw.insert("mouth".to_string(), GrayMap::new(3, 1, vec![1.0, 1.0, 1.0]));
        let m = resolve_single_mask("teeth", &img, None, None, &raw).unwrap();
        assert!(m.data[0] > 0.8, "daylight tooth should score high, got {}", m.data[0]);
        assert!(m.data[1] > 0.8, "warm tooth should score high, got {}", m.data[1]);
        assert!(m.data[2] < 0.05, "gum pixel should score low, got {}", m.data[2]);
    }

    #[test]
    fn region_adjustment_modifies_masked_pixels_and_leaves_unmasked_intact() {
        let mut img = F32Image {
            width: 2,
            height: 1,
            data: vec![[0.4, 0.36, 0.28], [0.4, 0.36, 0.28]],
        };
        let mut masks = BTreeMap::new();
        masks.insert("teeth".to_string(), GrayMap::new(2, 1, vec![1.0, 0.0]));
        let mut rules = BTreeMap::new();
        rules.insert(
            "teeth".to_string(),
            RegionRule {
                whiten: 0.6,
                ..Default::default()
            },
        );
        apply_region_adjustments(&mut img, &rules, &masks);
        // Masked pixel gets brighter & cooler (higher B/R ratio); unmasked pixel unchanged.
        assert!(img.data[0][2] > img.data[1][2]);
        assert!((img.data[1][0] - 0.4).abs() < 1e-6);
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

    #[test]
    fn target_color_converges_different_starting_hues_while_preserving_luma() {
        // Two very different starting hues (red and green) at the same brightness.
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
        // Both pixels now share a purple-dominant signature (B > R > G).
        for px in &img.data {
            assert!(px[2] > px[0] && px[0] > px[1], "expected purple pixel, got {px:?}");
        }
        // Brightness order preserved (relative luminance close to original).
        let l0_after = rgb_luma(img.data[0][0], img.data[0][1], img.data[0][2]);
        let l1_after = rgb_luma(img.data[1][0], img.data[1][1], img.data[1][2]);
        assert!((l0_after - l0_before).abs() < 0.08);
        assert!((l1_after - l1_before).abs() < 0.08);
    }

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
    fn region_priority_orders_environment_before_portrait_details() {
        assert!(priority_index("sky") < priority_index("subject"));
        assert!(priority_index("subject") < priority_index("skin"));
        assert!(priority_index("skin") < priority_index("teeth"));
    }

    #[test]
    fn skin_ignores_face_clothing_when_body_clothing_exists() {
        let img = RgbImage::new(1, 1);
        let mut raw = BTreeMap::new();
        raw.insert("body_body_skin".to_string(), GrayMap::new(1, 1, vec![0.99]));
        raw.insert("body_clothing".to_string(), GrayMap::new(1, 1, vec![0.002]));
        // face-parsing-b5 false positive on a forearm inside the head crop
        raw.insert("clothing".to_string(), GrayMap::new(1, 1, vec![0.91]));
        let skin = resolve_single_mask("skin", &img, None, None, &raw).unwrap();
        assert!(skin.data[0] > 0.95, "forearm skin must not be wiped by face_clothing, got {}", skin.data[0]);
    }

    #[test]
    fn skin_and_clothing_compete_by_margin_at_soft_boundaries() {
        let img = RgbImage::new(2, 1);
        let mut raw = BTreeMap::new();
        raw.insert("body_body_skin".to_string(), GrayMap::new(2, 1, vec![0.66, 0.15]));
        raw.insert("body_clothing".to_string(), GrayMap::new(2, 1, vec![0.29, 0.85]));
        let skin = resolve_single_mask("skin", &img, None, None, &raw).unwrap();
        let cloth = resolve_single_mask("clothing", &img, None, None, &raw).unwrap();
        assert!(skin.data[0] > 0.95 && cloth.data[0] < 0.05, "skin-dominant edge should stay skin: s={}, c={}", skin.data[0], cloth.data[0]);
        assert!(skin.data[1] < 0.05 && cloth.data[1] > 0.80, "cloth-dominant pixel should stay cloth: s={}, c={}", skin.data[1], cloth.data[1]);
    }

    #[test]
    fn whiten_strongly_neutralizes_yellow_teeth() {
        let mut img = F32Image {
            width: 1,
            height: 1,
            data: vec![[0.93, 0.55, 0.16]], // strong warm/yellow teeth in linear RGB
        };
        let mut masks = BTreeMap::new();
        masks.insert("teeth".to_string(), GrayMap::new(1, 1, vec![1.0]));
        let mut rules = BTreeMap::new();
        rules.insert(
            "teeth".to_string(),
            RegionRule {
                whiten: 0.85,
                ..Default::default()
            },
        );
        apply_region_adjustments(&mut img, &rules, &masks);
        let [r, _g, b] = img.data[0];
        assert!(
            (r - b).abs() < 0.12,
            "expected yellow teeth to neutralize cleanly, got r={r:.3}, b={b:.3}"
        );
    }

    #[test]
    fn eyes_target_color_tints_iris_without_dyeing_white_sclera() {
        // 4 pixels: 2 dark brown iris pixels, 2 bright neutral sclera pixels
        let iris_lin = [
            crate::analyze::srgb_to_linear(0.18),
            crate::analyze::srgb_to_linear(0.12),
            crate::analyze::srgb_to_linear(0.08),
        ];
        let sclera_lin = [
            crate::analyze::srgb_to_linear(0.75),
            crate::analyze::srgb_to_linear(0.72),
            crate::analyze::srgb_to_linear(0.71),
        ];
        let mut img = F32Image {
            width: 4,
            height: 1,
            data: vec![iris_lin, iris_lin, sclera_lin, sclera_lin],
        };
        let mut masks = BTreeMap::new();
        masks.insert("eyes".to_string(), GrayMap::new(4, 1, vec![1.0, 1.0, 1.0, 1.0]));
        let mut rules = BTreeMap::new();
        rules.insert(
            "eyes".to_string(),
            RegionRule {
                target_color: Some("#2f7ee8".to_string()),
                color_blend: 0.85,
                ..Default::default()
            },
        );
        apply_region_adjustments(&mut img, &rules, &masks);
        // Iris should now be clearly blue-dominant (B > R).
        assert!(img.data[0][2] > img.data[0][0], "iris should turn blue: {:?}", img.data[0]);
        // Sclera should remain neutral white (B - R small).
        let sr = linear_to_srgb(img.data[2][0]);
        let sb = linear_to_srgb(img.data[2][2]);
        assert!((sb - sr).abs() < 0.08, "sclera must stay white, got r={sr:.3}, b={sb:.3}");
    }
}
