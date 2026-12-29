//! Region-specific masking, caching, and grading organized by purpose:
//!
//! - `common`: shared math, color-blend, and blur utilities
//! - `cache`: ONNX semantic/body/face parsing cache & crop-box helpers
//! - `apply`: priority-ordered region grading execution
//! - `eyes`: eye mask, geometric per-eye iris fitter, sclera protection
//! - `teeth`: inner-mouth & teeth refinement and whitening
//! - `skin`: skin, face, eyebrows, lips, and neck masks
//! - `cloth`: clothing, hair, and hat masks
//! - `scene`: environment (`sky`, `night_sky`, `water`, `foliage`, ...) and tonal masks

pub mod apply;
pub mod cache;
pub mod cloth;
pub mod common;
pub mod eyes;
pub mod landmarks;
pub mod scene;
pub mod skin;
pub mod teeth;

pub use apply::{apply_region_adjustments, apply_region_adjustments_with_guide};
pub use cache::{
    ensure_body_parse_cached, ensure_face_parse_cached, ensure_scene_parse_cached,
    needs_body_parse, needs_face_parse, needs_scene_parse,
};
pub use landmarks::{
    ensure_landmarks_cached, landmarks_model_key, load_cached_landmarks,
};

use crate::cache::DiskCache;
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
    ("eyes", "Left and right eyes (iris-fitted for color edits)"),
    ("lips", "Upper and lower lips"),
    ("mouth", "Inner mouth opening"),
    ("teeth", "Bright low-saturation teeth pixels inside the inner mouth"),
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

/// Builds all needed region masks at a compact working resolution (`<= 1024 px` long edge)
/// from cached semantic/face parse outputs (and/or live parsers if provided), refined with
/// exact 478-point facial landmarks when available so `skin`/`lips`/`mouth`/`teeth`/`eyes`/
/// `eyebrows` share one gap-free partition.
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
    landmarks: Option<&[crate::perceive::FaceLandmarkSet]>,
    scene_parser: Option<&Arc<Mutex<Box<dyn ParseModel>>>>,
    face_parser: Option<&Arc<Mutex<Box<dyn ParseModel>>>>,
) -> Result<BTreeMap<String, GrayMap>> {
    let work_rgb = crate::analyze::downscale_rgb(src_rgb, 1024);
    let (w, h) = work_rgb.dimensions();
    let work_matte = matte.map(|m| m.resize_bilinear(w, h));
    let work_depth = depth.map(|d| d.resize_bilinear(w, h));

    let mut raw = cache::load_raw_parse_maps(
        src_rgb,
        &work_rgb,
        src_hash,
        needed,
        matte,
        work_matte.as_ref(),
        cache,
        scene_parse_id,
        body_parse_id,
        face_parse_id,
        scene_parser,
        face_parser,
    )?;

    if let Some(lm) = landmarks
        && !lm.is_empty()
    {
        inject_landmarks_into_raw(&mut raw, w, h, lm);
    }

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

/// Replaces coarse `face-parsing-b5` part blobs with exact 478-point landmark polygons and
/// reclaims any boundary sliver that `face-parsing-b5` over-assigned to lips/brows/eyes/mouth
/// back into `skin_face` so `skin` and facial parts form a gap-free partition.
fn inject_landmarks_into_raw(
    raw: &mut BTreeMap<String, GrayMap>,
    w: u32,
    h: u32,
    landmarks: &[crate::perceive::FaceLandmarkSet],
) {
    let n = (w as usize) * (h as usize);
    let mut reclaimed = vec![0.0f32; n];
    let pairs: [(&str, GrayMap); 4] = [
        ("eyes", landmarks::rasterize_eye_aperture_mask(landmarks, w, h)),
        ("lips", landmarks::rasterize_lips_mask(landmarks, w, h)),
        ("mouth", landmarks::rasterize_mouth_mask(landmarks, w, h)),
        ("eyebrows", landmarks::rasterize_eyebrows_mask(landmarks, w, h)),
    ];
    for (key, lm_map) in pairs {
        if let Some(old) = raw.get(key)
            && old.data.len() == n
        {
            for i in 0..n {
                // Reclaim pixels that coarse face-parsing stole from surrounding face skin
                // (e.g. thin halo around lips/eyebrows in monochrome selective-color edits).
                let diff = (old.data[i] - lm_map.data[i]).max(0.0);
                if diff > reclaimed[i] {
                    reclaimed[i] = diff;
                }
            }
        }
        raw.insert(key.to_string(), lm_map);
    }
    if reclaimed.iter().any(|&v| v > 1e-3) {
        if let Some(sf) = raw.get_mut("skin_face")
            && sf.data.len() == n
        {
            for i in 0..n {
                sf.data[i] = (sf.data[i] + reclaimed[i]).clamp(0.0, 1.0);
            }
        }
        if let Some(s) = raw.get_mut("skin")
            && s.data.len() == n
        {
            for i in 0..n {
                s.data[i] = (s.data[i] + reclaimed[i]).clamp(0.0, 1.0);
            }
        }
    }
}

pub(crate) fn resolve_single_mask(
    key: &str,
    src_rgb: &RgbImage,
    matte: Option<&GrayMap>,
    depth: Option<&GrayMap>,
    raw: &BTreeMap<String, GrayMap>,
) -> Option<GrayMap> {
    if let Some(m) = scene::resolve_scene_mask(key, src_rgb, matte, depth, raw) {
        return Some(m);
    }
    match key {
        "skin" => skin::skin_mask(src_rgb, matte, raw),
        "face" => skin::face_mask(raw),
        "lips" => skin::lips_mask(raw),
        "eyebrows" => skin::eyebrows_mask(raw),
        "neck" => raw.get("neck").cloned(),
        "eyes" => eyes::eyes_mask(raw),
        "mouth" => teeth::mouth_mask(raw),
        "teeth" => teeth::teeth_mask(src_rgb, raw),
        "clothing" => cloth::clothing_mask(raw),
        "hair" => cloth::hair_mask(src_rgb, matte, raw),
        "hat" => cloth::hat_mask(raw),
        _ => raw.get(key).cloned(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn region_priority_orders_environment_before_portrait_details() {
        assert!(priority_index("sky") < priority_index("subject"));
        assert!(priority_index("subject") < priority_index("skin"));
        assert!(priority_index("skin") < priority_index("teeth"));
    }
}
