//! Inner-mouth and teeth mask refinement plus linear whitening helper.

use crate::analyze::rgb_luma;
use crate::matte::GrayMap;
use crate::regions::common::smoothstep;
use image::RgbImage;
use std::collections::BTreeMap;

pub(crate) fn mouth_mask(raw: &BTreeMap<String, GrayMap>) -> Option<GrayMap> {
    raw.get("mouth").cloned()
}

/// Intersects semantic inner-mouth mask with a bright non-red pixel check.
/// Using `g/r` handles both daylight teeth and yellow/tungsten-lit teeth while
/// rejecting red gums, tongue, and dark oral-cavity gaps.
pub(crate) fn teeth_mask(src_rgb: &RgbImage, raw: &BTreeMap<String, GrayMap>) -> Option<GrayMap> {
    let mouth = raw.get("mouth")?;
    let (w, h) = src_rgb.dimensions();
    let mut data = vec![0.0f32; w as usize * h as usize];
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

/// Strongly neutralizes yellow/warm chroma and gently brightens in linear light
/// (effective even after global or `subject` saturation boosts).
pub(crate) fn apply_whiten(r: &mut f32, g: &mut f32, b: &mut f32, strength: f32) {
    let l = rgb_luma(*r, *g, *b);
    let desat = (strength * 0.88).clamp(0.0, 0.95);
    *r = *r * (1.0 - desat) + l * desat;
    *g = *g * (1.0 - desat) + l * desat;
    *b = *b * (1.0 - desat) + l * desat;
    *r *= 1.0 + strength * 0.04;
    *g *= 1.0 + strength * 0.08;
    *b *= 1.0 + strength * 0.30;
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::composite::F32Image;
    use crate::recipe::RegionRule;
    use crate::regions::{apply_region_adjustments, resolve_single_mask};
    use image::Rgb;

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
        assert!(img.data[0][2] > img.data[1][2]);
        assert!((img.data[1][0] - 0.4).abs() < 1e-6);
    }

    #[test]
    fn whiten_strongly_neutralizes_yellow_teeth() {
        let mut img = F32Image {
            width: 1,
            height: 1,
            data: vec![[0.93, 0.55, 0.16]],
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
}
