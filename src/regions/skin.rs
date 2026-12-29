//! Skin, face, eyebrows, and lips masks.

use crate::matte::GrayMap;
use crate::regions::common::smoothstep;
use image::RgbImage;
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
            let part_keep = 1.0 - smoothstep(0.30, 0.65, part_excl);
            let sharp_skin = smoothstep(0.18, 0.55, s_prob);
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

/// Tightens the soft softmax tail so lip color stays strictly inside the lip line
/// and never bleeds onto adjacent skin, chin, or teeth.
pub(crate) fn lips_mask(raw: &BTreeMap<String, GrayMap>) -> Option<GrayMap> {
    let raw_lips = raw.get("lips")?;
    let mouth = raw.get("mouth");
    let mut data = vec![0.0f32; raw_lips.data.len()];
    for i in 0..data.len() {
        let sharp = smoothstep(0.36, 0.72, raw_lips.data[i]);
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
}
