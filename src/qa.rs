use crate::analyze::{SceneStats, downscale_rgb};
use crate::matte::GrayMap;
use crate::solver::ResolvedPlan;
use anyhow::{Context, Result};
use image::{Rgb, RgbImage};
use std::path::Path;

pub fn collect_warnings(
    scene: &SceneStats,
    matte: Option<&GrayMap>,
    plan: &ResolvedPlan,
) -> Vec<String> {
    let mut warnings = Vec::new();
    if scene.highlight_clip_ratio > 0.04 {
        warnings.push(format!(
            "Highlight clipping above 0.96 affects {:.1}% of pixels",
            scene.highlight_clip_ratio * 100.0
        ));
    }
    if plan.wb_clamped {
        warnings.push(format!(
            "White balance shift clamped to protect mood (applied {:+.0}K)",
            plan.wb_shift_k
        ));
    }
    if let Some(m) = matte {
        let frac = m.subject_fraction(0.5);
        if frac < 0.05 {
            warnings.push(format!(
                "Subject matte covers only {:.1}% (< 5%) — verify segmentation",
                frac * 100.0
            ));
        } else if frac > 0.92 {
            warnings.push(format!(
                "Subject matte covers {:.1}% (> 92%) — background blur may be minimal",
                frac * 100.0
            ));
        }
    }
    warnings
}

/// Writes a horizontal QA contact sheet: Source | Matte | Depth | Anti-Halo | Final.
pub fn write_debug_contact_sheet(
    out_path: &Path,
    source: &RgbImage,
    matte: Option<&GrayMap>,
    depth: Option<&GrayMap>,
    anti_halo: Option<&RgbImage>,
    final_img: &RgbImage,
) -> Result<()> {
    let tile_max = 512u32;
    let src_t = downscale_rgb(source, tile_max);
    let (tw, th) = src_t.dimensions();

    let mut tiles: Vec<RgbImage> = vec![src_t];
    if let Some(m) = matte {
        tiles.push(gray_to_rgb(&m.resize_bilinear(tw, th), false));
    }
    if let Some(d) = depth {
        tiles.push(gray_to_rgb(&d.resize_bilinear(tw, th), true));
    }
    if let Some(plate) = anti_halo {
        tiles.push(image::imageops::resize(
            plate,
            tw,
            th,
            image::imageops::FilterType::Triangle,
        ));
    }
    tiles.push(image::imageops::resize(
        final_img,
        tw,
        th,
        image::imageops::FilterType::Triangle,
    ));

    let pad = 8u32;
    let sheet_w = tiles.len() as u32 * tw + (tiles.len() as u32 + 1) * pad;
    let sheet_h = th + pad * 2;
    let mut sheet = RgbImage::from_pixel(sheet_w, sheet_h, Rgb([18, 18, 22]));

    for (idx, tile) in tiles.iter().enumerate() {
        let ox = pad + idx as u32 * (tw + pad);
        for y in 0..th {
            for x in 0..tw {
                sheet.put_pixel(ox + x, pad + y, *tile.get_pixel(x, y));
            }
        }
    }

    if let Some(parent) = out_path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)
            .with_context(|| format!("failed to create debug dir {}", parent.display()))?;
    }
    sheet
        .save(out_path)
        .with_context(|| format!("failed to write debug contact sheet {}", out_path.display()))?;
    Ok(())
}

fn gray_to_rgb(map: &GrayMap, tint_depth: bool) -> RgbImage {
    let mut img = RgbImage::new(map.width, map.height);
    for y in 0..map.height {
        for x in 0..map.width {
            let v = map.data[y as usize * map.width as usize + x as usize].clamp(0.0, 1.0);
            let px = if tint_depth {
                // Cool-to-warm depth visualization
                Rgb([
                    ((1.0 - v) * 240.0) as u8,
                    ((0.35 + 0.55 * (1.0 - (v - 0.5).abs() * 2.0)) * 220.0) as u8,
                    (v * 255.0) as u8,
                ])
            } else {
                let b = (v * 255.0).round() as u8;
                Rgb([b, b, b])
            };
            img.put_pixel(x, y, px);
        }
    }
    img
}
