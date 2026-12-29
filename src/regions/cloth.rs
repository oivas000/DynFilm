//! Clothing, hair, and hat masks with skin/clothing margin competition,
//! color-guided hair edge refinement, and physically grounded hair dye blending.

use crate::analyze::{linear_to_srgb, rgb_luma, srgb_to_linear};
use crate::composite::F32Image;
use crate::matte::{GrayMap, guided_filter_color};
use crate::regions::common::{blend_color_preserve_luma, combine_max_opt, smoothstep};
use image::RgbImage;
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

/// Refines hair mask against actual RGB strand edges via Guided Filter and clips
/// soft background wall bleed using the high-res subject matte when available.
pub(crate) fn hair_mask(
    src_rgb: &RgbImage,
    matte: Option<&GrayMap>,
    raw: &BTreeMap<String, GrayMap>,
) -> Option<GrayMap> {
    let raw_hair = combine_max_opt(raw.get("body_hair"), raw.get("hair"))?;
    let (w, h) = (raw_hair.width, raw_hair.height);
    let refined = if src_rgb.width() == w && src_rgb.height() == h && w >= 16 && h >= 16 {
        let gf = guided_filter_color(src_rgb, &raw_hair, 4, 1.5e-3);
        let data: Vec<f32> = raw_hair
            .data
            .iter()
            .zip(gf.data.iter())
            .map(|(&r, &g)| (r * 0.25 + g * 0.75).clamp(0.0, 1.0))
            .collect();
        GrayMap::new(w, h, data)
    } else {
        raw_hair
    };

    if let Some(m) = matte {
        let data: Vec<f32> = refined
            .data
            .iter()
            .zip(m.data.iter())
            .map(|(&hv, &mv)| (hv * smoothstep(0.08, 0.38, mv)).clamp(0.0, 1.0))
            .collect();
        Some(GrayMap::new(w, h, data))
    } else {
        Some(refined)
    }
}

/// Computes the 90th-percentile sRGB luminance of the active hair mask so shadow-root
/// and specular-sheen curves adapt automatically across black, brunette, and blonde hair.
pub(crate) fn hair_p90_luma(img: &F32Image, eff_map: &GrayMap) -> f32 {
    let (w, h) = (img.width as usize, img.height as usize);
    let mut lumas: Vec<f32> = Vec::new();
    let stride = (img.data.len() / 60_000).max(1);
    let iw = if w > 1 { 1.0 / (w - 1) as f32 } else { 0.0 };
    let ih = if h > 1 { 1.0 / (h - 1) as f32 } else { 0.0 };
    for i in (0..img.data.len()).step_by(stride) {
        let u = (i % w) as f32 * iw;
        let v = (i / w) as f32 * ih;
        if eff_map.sample_bilinear(u, v) > 0.5 {
            let c = img.data[i];
            lumas.push(rgb_luma(
                linear_to_srgb(c[0]),
                linear_to_srgb(c[1]),
                linear_to_srgb(c[2]),
            ));
        }
    }
    if lumas.len() >= 8 {
        lumas.sort_by(|a, b| a.total_cmp(b));
        lumas[(lumas.len() * 9) / 10].max(0.25)
    } else {
        0.45
    }
}

/// Physically grounded salon-style hair dye blend:
/// - Keeps deep shadow roots darker with only a whisper of dye undertone (no glowing roots).
/// - Lets specular cuticle highlights fade smoothly toward natural shine (no flat chalky pastel).
/// - Concentrates rich dye chroma in midtones with subtle multiply-style depth.
pub(crate) fn blend_hair_dye(
    rs: f32,
    gs: f32,
    bs: f32,
    target_srgb: [f32; 3],
    blend: f32,
    hair_p90: f32,
) -> [f32; 3] {
    let pl = rgb_luma(rs, gs, bs);
    let rel = pl / hair_p90.max(0.25);

    // Deep roots keep dark depth; glossy cuticle sheen stays closer to neutral white/warm shine.
    let root_w = smoothstep(0.08, 0.38, rel);
    let sheen_keep = 1.0 - smoothstep(0.76, 1.18, rel) * 0.65;
    let eff_cb = (blend * (0.28 + 0.72 * root_w) * sheen_keep).clamp(0.0, 1.0);

    // Mix luminance-preserving Color blend with a subtle Multiply dye absorption for 3D strand depth.
    let color_rgb = blend_color_preserve_luma([rs, gs, bs], target_srgb);
    let mul_depth = 0.24 * (1.0 - smoothstep(0.65, 1.10, rel));
    let dyed = [
        (color_rgb[0] * (1.0 - mul_depth) + (rs * target_srgb[0]) * mul_depth).clamp(0.0, 1.0),
        (color_rgb[1] * (1.0 - mul_depth) + (gs * target_srgb[1]) * mul_depth).clamp(0.0, 1.0),
        (color_rgb[2] * (1.0 - mul_depth) + (bs * target_srgb[2]) * mul_depth).clamp(0.0, 1.0),
    ];

    // Preserve slight natural strand brightness variance while applying dye smoothly.
    [
        srgb_to_linear(rs * (1.0 - eff_cb) + dyed[0] * eff_cb),
        srgb_to_linear(gs * (1.0 - eff_cb) + dyed[1] * eff_cb),
        srgb_to_linear(bs * (1.0 - eff_cb) + dyed[2] * eff_cb),
    ]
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

    #[test]
    fn hair_mask_clips_bleed_outside_subject_matte() {
        let img = RgbImage::new(2, 1);
        let mut raw = BTreeMap::new();
        raw.insert("hair".to_string(), GrayMap::new(2, 1, vec![0.9, 0.9]));
        let matte = GrayMap::new(2, 1, vec![0.95, 0.02]); // inside subject, outside on wall
        let m = resolve_single_mask("hair", &img, Some(&matte), None, &raw).unwrap();
        assert!(m.data[0] > 0.85, "subject hair must remain strong, got {}", m.data[0]);
        assert!(m.data[1] < 0.01, "wall bleed outside matte must be clipped, got {}", m.data[1]);
    }

    #[test]
    fn hair_dye_blend_preserves_dark_roots_and_specular_sheen() {
        let target = [0.43, 0.25, 0.71]; // #6e3fb5 violet
        let p90 = 0.44;
        // Shadow root, midtone hair body, and bright specular shine
        let root = blend_hair_dye(0.05, 0.04, 0.03, target, 0.75, p90);
        let mid = blend_hair_dye(0.24, 0.19, 0.16, target, 0.75, p90);
        let shine = blend_hair_dye(0.56, 0.54, 0.52, target, 0.75, p90);

        let chroma = |c: [f32; 3]| {
            let s = [linear_to_srgb(c[0]), linear_to_srgb(c[1]), linear_to_srgb(c[2])];
            s[0].max(s[1]).max(s[2]) - s[0].min(s[1]).min(s[2])
        };
        assert!(mid[2] > mid[0], "midtone should pick up violet hue: {mid:?}");
        assert!(chroma(root) < chroma(mid) * 0.65, "roots must stay deeper/less neon than midtones");
        assert!(chroma(shine) < chroma(mid) * 0.85, "specular sheen must keep lower dye chroma than midtones");
    }
}
