//! Clothing, hair, and hat masks with skin/clothing margin competition.

use crate::matte::GrayMap;
use crate::regions::common::{combine_max_opt, smoothstep};
use std::collections::BTreeMap;

/// Full-body clothing mask (`segformer-b2-clothes`, falling back to `face-parsing-b5`).
/// Suppresses soft clothing tails where skin is competitive or dominant so garment saturation
/// edits do not bleed onto adjacent wrists, hands, or neck.
pub(crate) fn clothing_mask(raw: &BTreeMap<String, GrayMap>) -> Option<GrayMap> {
    let base_cloth = raw.get("body_clothing").or_else(|| raw.get("clothing"))?;
    let body_skin = raw.get("body_body_skin");
    let face_skin = raw.get("skin_face");
    let neck = raw.get("neck");
    if body_skin.is_some() || face_skin.is_some() || neck.is_some() {
        let mut data = vec![0.0f32; base_cloth.data.len()];
        for i in 0..data.len() {
            let cp = base_cloth.data[i];
            let sp = [body_skin, face_skin, neck]
                .into_iter()
                .flatten()
                .fold(0.0f32, |acc, sm| acc.max(sm.data[i]));
            let skin_cut = if sp > 0.12 {
                smoothstep(-0.10, 0.10, cp - sp)
            } else {
                1.0
            };
            data[i] = (cp * skin_cut).clamp(0.0, 1.0);
        }
        Some(GrayMap::new(base_cloth.width, base_cloth.height, data))
    } else {
        Some(base_cloth.clone())
    }
}

pub(crate) fn hair_mask(raw: &BTreeMap<String, GrayMap>) -> Option<GrayMap> {
    combine_max_opt(raw.get("body_hair"), raw.get("hair"))
}

pub(crate) fn hat_mask(raw: &BTreeMap<String, GrayMap>) -> Option<GrayMap> {
    combine_max_opt(raw.get("body_hat"), raw.get("hat"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::regions::resolve_single_mask;
    use image::RgbImage;

    #[test]
    fn skin_and_clothing_compete_by_margin_at_soft_boundaries() {
        let img = RgbImage::new(2, 1);
        let mut raw = BTreeMap::new();
        raw.insert("body_body_skin".to_string(), GrayMap::new(2, 1, vec![0.66, 0.15]));
        raw.insert("body_clothing".to_string(), GrayMap::new(2, 1, vec![0.29, 0.85]));
        let skin = resolve_single_mask("skin", &img, None, None, &raw).unwrap();
        let cloth = resolve_single_mask("clothing", &img, None, None, &raw).unwrap();
        assert!(
            skin.data[0] > 0.95 && cloth.data[0] < 0.05,
            "skin-dominant edge should stay skin: s={}, c={}",
            skin.data[0],
            cloth.data[0]
        );
        assert!(
            skin.data[1] < 0.05 && cloth.data[1] > 0.80,
            "cloth-dominant pixel should stay cloth: s={}, c={}",
            skin.data[1],
            cloth.data[1]
        );
    }
}
