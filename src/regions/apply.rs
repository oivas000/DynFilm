//! Priority-ordered region grading loop over linear float32 images.

use crate::analyze::{linear_to_srgb, rgb_luma, srgb_to_linear};
use crate::composite::F32Image;
use crate::matte::GrayMap;
use crate::perceive::FaceLandmarkSet;
use crate::recipe::RegionRule;
use crate::regions::cloth::{blend_hair_dye, hair_p90_luma};
use crate::regions::common::{blend_color_preserve_luma, blur_luma, box_blur_f32, hsv_to_rgb, rgb_to_hsv};
use crate::regions::eyes::{detect_eye_iris_pixels, eye_p90_luma, sclera_blend_factor};
use crate::regions::landmarks::rasterize_iris_pixels_fullres;
use crate::regions::priority_index;
use crate::regions::skin::apply_region_smooth;
use crate::regions::teeth::apply_whiten;
use std::collections::BTreeMap;

/// Applies all active region rules in deterministic priority order over linear float32 `img`.
/// Returns `(region_key, coverage_percent)` for each applied region.
pub fn apply_region_adjustments(
    img: &mut F32Image,
    rules: &BTreeMap<String, RegionRule>,
    masks: &BTreeMap<String, GrayMap>,
) -> Vec<(String, f32)> {
    apply_region_adjustments_with_guide(img, None, rules, masks, None)
}

/// Same as [`apply_region_adjustments`], but reads anatomy/luminance reference statistics from
/// the ungraded `guide_img` (so masks are recipe-independent) and prefers exact 478-point iris
/// polygons when `landmarks` are available.
pub fn apply_region_adjustments_with_guide(
    img: &mut F32Image,
    guide_img: Option<&F32Image>,
    rules: &BTreeMap<String, RegionRule>,
    masks: &BTreeMap<String, GrayMap>,
    landmarks: Option<&[FaceLandmarkSet]>,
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

        // Edge-preserving surface smoothing (natural skin retouching before local grading).
        if rule.smooth > 1e-4 {
            apply_region_smooth(img, &eff_map, rule.smooth, rule.strength);
        }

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
        let guide_ref: &F32Image = guide_img.unwrap_or(img);
        let eye_iris_pixels: Option<Vec<(usize, f32)>> =
            if is_eyes_color_mode && w >= 16 && h >= 16 {
                // Prefer exact 478-point iris polygon intersection with open-eye aperture.
                let lm_iris = landmarks
                    .filter(|fs| !fs.is_empty())
                    .map(|fs| rasterize_iris_pixels_fullres(fs, guide_ref))
                    .filter(|px| !px.is_empty());
                Some(lm_iris.unwrap_or_else(|| detect_eye_iris_pixels(guide_ref, &eff_map)))
            } else {
                None
            };
        let is_eyes_target_fallback =
            key == "eyes" && target_srgb.is_some() && eye_iris_pixels.is_none();
        let eye_p90 = if is_eyes_target_fallback {
            eye_p90_luma(guide_ref, &eff_map)
        } else {
            1.0
        };
        let is_hair_target = key == "hair" && target_srgb.is_some();
        let hair_p90 = if is_hair_target {
            hair_p90_luma(guide_ref, &eff_map)
        } else {
            0.45
        };

        let inv_w = if w > 1 { 1.0 / (w - 1) as f32 } else { 0.0 };
        let inv_h = if h > 1 { 1.0 / (h - 1) as f32 } else { 0.0 };

        let apply_px = |i: usize, raw_a: f32, img: &mut F32Image| {
            let alpha = (raw_a * rule.strength).clamp(0.0, 1.0);
            if alpha < 1e-4 {
                return;
            }
            let src = img.data[i];
            let mut r = src[0] * exp_mult * r_gain;
            let mut g = src[1] * exp_mult * g_gain;
            let mut b = src[2] * exp_mult * b_gain;

            if rule.whiten > 1e-4 {
                apply_whiten(&mut r, &mut g, &mut b, rule.whiten);
            }

            if rule.dehaze > 1e-4 {
                let black = rule.dehaze * 0.08;
                let scale = 1.0 / (1.0 - black).max(0.2);
                r = ((r - black) * scale).max(0.0);
                g = ((g - black) * scale).max(0.0);
                b = ((b - black) * scale).max(0.0);
            }

            if rule.contrast.abs() > 1e-4 {
                let p = (1.0 + rule.contrast * 0.9).clamp(0.35, 2.2);
                let pivot = 0.18f32;
                r = pivot * (r.max(1e-6) / pivot).powf(p);
                g = pivot * (g.max(1e-6) / pivot).powf(p);
                b = pivot * (b.max(1e-6) / pivot).powf(p);
            }

            if rule.hue_shift.abs() > 0.05 {
                let (hh, ss, vv) =
                    rgb_to_hsv(r.clamp(0.0, 1.0), g.clamp(0.0, 1.0), b.clamp(0.0, 1.0));
                let mut nh = (hh + rule.hue_shift) % 360.0;
                if nh < 0.0 {
                    nh += 360.0;
                }
                let (nr, ng, nb) = hsv_to_rgb(nh, ss, vv);
                r = nr;
                g = ng;
                b = nb;
            }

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

            if let Some([tr, tg, tb]) = target_srgb {
                let mut cb = rule.color_blend.clamp(0.0, 1.0);
                let rs = linear_to_srgb(r.clamp(0.0, 1.0));
                let gs = linear_to_srgb(g.clamp(0.0, 1.0));
                let bs = linear_to_srgb(b.clamp(0.0, 1.0));
                if is_hair_target {
                    [r, g, b] = blend_hair_dye(rs, gs, bs, [tr, tg, tb], cb, hair_p90);
                } else {
                    if is_eyes_target_fallback {
                        cb *= sclera_blend_factor(rs, gs, bs, eye_p90);
                    }
                    let [cr, cg, cb_col] = blend_color_preserve_luma([rs, gs, bs], [tr, tg, tb]);
                    r = srgb_to_linear(rs * (1.0 - cb) + cr * cb);
                    g = srgb_to_linear(gs * (1.0 - cb) + cg * cb);
                    b = srgb_to_linear(bs * (1.0 - cb) + cb_col * cb);
                }
            }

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
