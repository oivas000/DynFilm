use crate::analyze::SceneStats;
use crate::recipe::{ContrastFeel, OpticsMode, Recipe, WbStrategy};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DepthStats {
    pub near_p10: f32,
    pub mid_p50: f32,
    pub far_p90: f32,
    /// Dynamic range between near and far background (`0.0..=1.0`).
    pub depth_span: f32,
    /// Mean depth of the subject matte (`0.0 = near, 1.0 = far`).
    pub fg_mean_depth: f32,
    /// Mean depth of the background (`0.0 = near, 1.0 = far`).
    pub bg_mean_depth: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MatteStats {
    /// Fraction of pixels classified as subject (`0.0..=1.0`).
    pub subject_fraction: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LensBlurParams {
    pub enabled: bool,
    pub radius: f32,
    /// Aperture shape accepted by PhotoCraft `filter.blur.lensBlur`.
    pub shape: String,
    pub blade_curvature: f32,
    pub brightness: f32,
    pub threshold: u8,
    pub hotspot_attenuation: f32,
    pub anti_halo: bool,
    pub use_depth_bands: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SeparationParams {
    pub bg_exposure_ev: f32,
    pub bg_temp_shift_k: f32,
    pub bg_sat_shift: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ResolvedPlan {
    pub lightcraft_settings: Value,
    pub wb_shift_k: f32,
    pub wb_clamped: bool,
    pub exposure_ev: f32,
    pub lens_blur: LensBlurParams,
    pub separation: SeparationParams,
    pub guided_filter_radius: usize,
    pub notes: Vec<String>,
}

/// Solves concrete LightCraft develop JSON and optical blur parameters from intent + stats.
pub fn solve(
    recipe: &Recipe,
    scene: &SceneStats,
    matte: Option<&MatteStats>,
    depth: Option<&DepthStats>,
    skip_blur: bool,
) -> ResolvedPlan {
    let mut notes = Vec::new();
    let short_edge = scene.width.min(scene.height).max(1) as f32;
    let res_scale = (short_edge / 1080.0).clamp(0.4, 4.5);

    // 1. White balance solving
    let raw_shift = match recipe.wb.strategy {
        WbStrategy::AutoNeutralize => scene.color_cast.suggested_shift_k * recipe.wb.strength,
        WbStrategy::PreserveMood => scene.color_cast.suggested_shift_k * recipe.wb.strength * 0.25,
        WbStrategy::FixedOffset => 0.0,
    };
    let clamped_shift = raw_shift.clamp(-recipe.wb.max_shift_k, recipe.wb.max_shift_k);
    let wb_clamped = (clamped_shift - raw_shift).abs() > 1.0;
    if wb_clamped {
        notes.push(format!(
            "WB auto-shift clamped from {:.0}K to {:.0}K (max_shift_k={:.0}K)",
            raw_shift, clamped_shift, recipe.wb.max_shift_k
        ));
    }
    let total_shift_k = clamped_shift + recipe.wb.bias_k;
    let wb_temp = (6500.0 + total_shift_k).clamp(2000.0, 50000.0);
    let wb_tint_auto = match recipe.wb.strategy {
        WbStrategy::AutoNeutralize => scene.color_cast.suggested_tint * recipe.wb.strength,
        WbStrategy::PreserveMood => scene.color_cast.suggested_tint * recipe.wb.strength * 0.25,
        WbStrategy::FixedOffset => 0.0,
    };
    let wb_tint = (wb_tint_auto.clamp(-35.0, 35.0) + recipe.wb.bias_tint).clamp(-150.0, 150.0);

    // 2. Exposure and tonal curve targets
    let default_mid_target = if scene.is_low_key { 0.34 } else { 0.46 };
    let target_mid = recipe.tone.mid_p50_target.unwrap_or(default_mid_target);
    let mid_delta = target_mid - scene.luma.p50;
    // Gentle EV mapping so extreme dark/bright scenes stay natural.
    let exposure_ev = (mid_delta * 1.65).clamp(-1.35, 1.35);

    let blacks = ((recipe.tone.black_p05_target - scene.luma.p05) * 180.0).clamp(-75.0, 45.0);
    let highlight_over = (scene.luma.p995 - recipe.tone.highlight_p995_ceiling).max(0.0);
    let highlights = (-highlight_over * 260.0 - scene.hotspot_fraction * 40.0).clamp(-90.0, 20.0);
    let whites = if scene.luma.p95 < recipe.tone.highlight_p995_ceiling - 0.12 {
        ((recipe.tone.highlight_p995_ceiling - scene.luma.p95) * 95.0).clamp(0.0, 35.0)
    } else {
        (-highlight_over * 120.0).clamp(-45.0, 0.0)
    };
    let shadows = if scene.luma.p05 < recipe.tone.black_p05_target + 0.04 {
        (recipe.tone.preserve_shadow_detail * 52.0).clamp(0.0, 65.0)
    } else {
        (recipe.tone.preserve_shadow_detail * 24.0 - scene.lifted_shadow_haze * 28.0)
            .clamp(-25.0, 50.0)
    };

    let base_contrast = match recipe.tone.contrast_feel {
        ContrastFeel::Flat => -18.0,
        ContrastFeel::Soft => -6.0,
        ContrastFeel::Balanced => 8.0,
        ContrastFeel::Punchy => 22.0,
        ContrastFeel::Dramatic => 38.0,
    };
    // Slightly ease contrast when scene is already very high-contrast.
    let dr = (scene.luma.p95 - scene.luma.p05).clamp(0.1, 1.0);
    let contrast = (base_contrast + (0.62 - dr) * 28.0).clamp(-45.0, 60.0);

    let dehaze = (scene.lifted_shadow_haze * recipe.tone.dehaze_strength * 55.0).clamp(0.0, 38.0);

    // 3. Color & skin protection
    let skin_guard = if recipe.color.protect_skin && scene.skin_fraction > 0.03 {
        notes.push(format!(
            "Skin-tone guard active ({:.1}% skin-like pixels)",
            scene.skin_fraction * 100.0
        ));
        0.55
    } else {
        1.0
    };
    let vibrance = (recipe.color.vibrance_boost * (0.7 + 0.3 * skin_guard)
        - (scene.mean_saturation - 0.38).max(0.0) * 35.0)
        .clamp(-50.0, 80.0);
    let saturation = (recipe.color.saturation_bias * skin_guard).clamp(-100.0, 50.0);

    // Clean yellow-tinted whites/creams gently via yellow/orange mixer.
    let yellow_clean_intensity =
        (recipe.color.clean_yellow_whites * (0.35 + scene.yellow_white_fraction * 1.4))
            .clamp(0.0, 1.0);
    let yellow_sat = -(yellow_clean_intensity * 32.0).clamp(0.0, 42.0);
    let yellow_lum = (yellow_clean_intensity * 14.0).clamp(0.0, 20.0);
    let orange_sat = if recipe.color.protect_skin && scene.skin_fraction > 0.03 {
        0.0
    } else {
        -(yellow_clean_intensity * 10.0).clamp(0.0, 16.0)
    };

    // Split toning (grading wheels in LightCraft: sat 0..100)
    let sh_sat = (recipe.color.shadow_split.strength * 42.0).clamp(0.0, 65.0);
    let hi_sat = (recipe.color.highlight_split.strength * 38.0).clamp(0.0, 60.0);

    // Resolution-scaled grain & sharpening
    let grain_size = (25.0 * res_scale.sqrt()).clamp(15.0, 55.0);
    let sharpen_radius = (1.0 * res_scale.powf(0.35)).clamp(0.7, 2.2);

    let lightcraft_settings = json!({
        "wb": {
            "mode": "custom",
            "temp": round1(wb_temp),
            "tint": round1(wb_tint),
        },
        "light": {
            "exposure": round2(exposure_ev),
            "contrast": round1(contrast),
            "highlights": round1(highlights),
            "shadows": round1(shadows),
            "whites": round1(whites),
            "blacks": round1(blacks),
        },
        "color": {
            "vibrance": round1(vibrance),
            "saturation": round1(saturation),
        },
        "mixer": {
            "yellow": { "hue": 0.0, "sat": round1(yellow_sat), "lum": round1(yellow_lum) },
            "orange": { "hue": 0.0, "sat": round1(orange_sat), "lum": 0.0 },
        },
        "grading": {
            "shadows": {
                "hue": round1(recipe.color.shadow_split.hue),
                "sat": round1(sh_sat),
                "lum": round1(recipe.color.shadow_split.lum),
            },
            "highlights": {
                "hue": round1(recipe.color.highlight_split.hue),
                "sat": round1(hi_sat),
                "lum": round1(recipe.color.highlight_split.lum),
            },
            "blending": 55.0,
            "balance": 0.0,
        },
        "effects": {
            "clarity": round1(recipe.detail.clarity),
            "texture": round1(recipe.detail.texture),
            "dehaze": round1(dehaze),
        },
        "vignette": {
            "amount": round1(recipe.color.vignette),
            "midpoint": 50.0,
            "roundness": 0.0,
            "feather": 62.0,
            "highlights": 25.0,
        },
        "grain": {
            "amount": round1(recipe.detail.grain_amount),
            "size": round1(grain_size),
            "roughness": 50.0,
            "seed": 42,
        },
        "detail": {
            "sharpen_amount": round1(recipe.detail.sharpen),
            "sharpen_radius": round2(sharpen_radius),
            "sharpen_detail": 30.0,
            "sharpen_masking": 25.0,
        }
    });

    // 4. Optical bokeh sizing (scaled from min(width, height))
    let has_usable_matte =
        matte.is_some_and(|m| m.subject_fraction >= 0.05 && m.subject_fraction <= 0.90);
    // Physical depth sanity check: real background bokeh requires the background to sit
    // behind the subject (`bg_mean_depth > fg_mean_depth`). On macro/flat shots where the
    // segmented "background" is actually closer (e.g. lips around teeth), skip blur.
    let depth_fg_in_front = depth
        .map(|d| d.bg_mean_depth > d.fg_mean_depth + 0.04)
        .unwrap_or(true);
    let blur_enabled = !skip_blur
        && recipe.optics.mode != OpticsMode::None
        && recipe.optics.strength > 0.01
        && has_usable_matte
        && depth_fg_in_front;
    if !skip_blur && recipe.optics.mode != OpticsMode::None {
        if !has_usable_matte {
            notes.push("Optical blur skipped: no usable subject matte available".to_string());
        } else if !depth_fg_in_front {
            notes.push(
                "Optical blur skipped: background is not behind subject (macro or flat scene)"
                    .to_string(),
            );
        }
    }

    let radius = (recipe.optics.strength * 22.0 * res_scale).clamp(2.0, 95.0);
    let shape = blades_to_photocraft_shape(recipe.optics.blades).to_string();
    let brightness = (recipe.optics.specular_boost * 100.0).clamp(0.0, 100.0);
    let threshold = (recipe.optics.specular_threshold * 255.0).round().clamp(0.0, 255.0) as u8;
    let use_depth_bands = blur_enabled
        && recipe.optics.mode == OpticsMode::DepthBokeh
        && depth.is_some_and(|d| d.depth_span > 0.08);

    let guided_filter_radius = ((short_edge * 0.008).round() as usize).clamp(4, 24);

    ResolvedPlan {
        lightcraft_settings,
        wb_shift_k: total_shift_k,
        wb_clamped,
        exposure_ev,
        lens_blur: LensBlurParams {
            enabled: blur_enabled,
            radius: round1(radius),
            shape,
            blade_curvature: recipe.optics.blade_curvature,
            brightness: round1(brightness),
            threshold,
            hotspot_attenuation: recipe.optics.hotspot_attenuation,
            anti_halo: recipe.optics.anti_halo,
            use_depth_bands,
        },
        separation: SeparationParams {
            bg_exposure_ev: recipe.separation.bg_exposure_ev,
            bg_temp_shift_k: recipe.separation.bg_temp_shift_k,
            bg_sat_shift: recipe.separation.bg_sat_shift,
        },
        guided_filter_radius,
        notes,
    }
}

pub fn blades_to_photocraft_shape(blades: u8) -> &'static str {
    match blades {
        3 => "triangle",
        4 => "square",
        5 => "pentagon",
        6 => "hexagon",
        7 => "heptagon",
        _ => "octagon",
    }
}

fn round1(v: f32) -> f32 {
    (v * 10.0).round() / 10.0
}

fn round2(v: f32) -> f32 {
    (v * 100.0).round() / 100.0
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::analyze::{ColorCast, Percentiles};

    fn synthetic_warm_dark_scene() -> SceneStats {
        SceneStats {
            width: 2160,
            height: 3240,
            analysis_width: 512,
            analysis_height: 768,
            luma: Percentiles {
                p005: 0.02,
                p05: 0.06,
                p50: 0.25,
                p95: 0.85,
                p995: 0.96,
            },
            lifted_shadow_haze: 0.15,
            highlight_clip_ratio: 0.01,
            mean_saturation: 0.32,
            color_cast: ColorCast {
                r_over_g: 1.25,
                b_over_g: 0.72,
                suggested_shift_k: -2800.0,
                suggested_tint: 4.0,
                neutral_fraction: 0.2,
            },
            skin_fraction: 0.12,
            yellow_white_fraction: 0.18,
            hotspot_count: 3,
            hotspot_fraction: 0.02,
            is_low_key: true,
        }
    }

    #[test]
    fn clamps_wb_shift_and_protects_skin() {
        let recipe = Recipe::default();
        let scene = synthetic_warm_dark_scene();
        let plan = solve(&recipe, &scene, None, None, false);

        assert!(plan.wb_clamped);
        assert_eq!(plan.lightcraft_settings["wb"]["mode"], "custom");
        let temp = plan.lightcraft_settings["wb"]["temp"].as_f64().unwrap();
        assert!(temp >= 5100.0 && temp <= 6500.0);
        assert_eq!(plan.lightcraft_settings["mixer"]["orange"]["sat"], 0.0);
        assert!(!plan.lens_blur.enabled);
    }

    #[test]
    fn scales_blur_radius_with_resolution() {
        let mut recipe = Recipe::default();
        recipe.optics.mode = OpticsMode::DepthBokeh;
        recipe.optics.strength = 0.55;
        let mut s_small = synthetic_warm_dark_scene();
        s_small.width = 1080;
        s_small.height = 1620;
        let s_large = synthetic_warm_dark_scene();
        let matte = MatteStats {
            subject_fraction: 0.35,
        };
        let depth = DepthStats {
            near_p10: 0.1,
            mid_p50: 0.4,
            far_p90: 0.9,
            depth_span: 0.8,
            fg_mean_depth: 0.25,
            bg_mean_depth: 0.72,
        };
        let p_small = solve(&recipe, &s_small, Some(&matte), Some(&depth), false);
        let p_large = solve(&recipe, &s_large, Some(&matte), Some(&depth), false);

        assert!(p_small.lens_blur.enabled);
        assert!(p_large.lens_blur.use_depth_bands);
        assert!(p_large.lens_blur.radius > p_small.lens_blur.radius * 1.5);
    }

    #[test]
    fn skips_blur_when_background_is_closer_than_subject() {
        let mut recipe = Recipe::default();
        recipe.optics.mode = OpticsMode::DepthBokeh;
        recipe.optics.strength = 0.65;
        let scene = synthetic_warm_dark_scene();
        let matte = MatteStats {
            subject_fraction: 0.44,
        };
        // Macro mouth case: teeth ("subject") are deeper than surrounding lips ("background").
        let depth = DepthStats {
            near_p10: 0.1,
            mid_p50: 0.4,
            far_p90: 0.8,
            depth_span: 0.7,
            fg_mean_depth: 0.58,
            bg_mean_depth: 0.22,
        };
        let plan = solve(&recipe, &scene, Some(&matte), Some(&depth), false);
        assert!(!plan.lens_blur.enabled);
    }
}
