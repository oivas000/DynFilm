use crate::analyze::{linear_to_srgb, rgb_luma, srgb_to_linear};
use crate::backends::RenderBackend;
use crate::composite::F32Image;
use crate::solver::LensBlurParams;
use anyhow::Result;
use image::RgbImage;
use rayon::prelude::*;
use serde_json::Value;
use std::path::Path;

/// Pure-Rust rendering backend requiring zero external CLI binaries or PNG disk round-trips.
#[derive(Debug, Default, Clone, Copy)]
pub struct NativeBackend;

impl RenderBackend for NativeBackend {
    fn name(&self) -> &str {
        "native"
    }

    fn check_versions(&self) -> Result<Vec<String>> {
        Ok(Vec::new())
    }

    fn render_grade(
        &self,
        source_path: &Path,
        out_png_16bit: &Path,
        lightcraft_settings: &Value,
    ) -> Result<()> {
        let rgb = crate::analyze::load_oriented_rgb(source_path)?;
        let graded = grade_image_in_memory(&rgb, lightcraft_settings);
        graded.save_with_format(out_png_16bit, 95)
    }

    fn render_lens_blur(
        &self,
        input_png: &Path,
        out_png: &Path,
        params: &LensBlurParams,
        radius_override: f32,
    ) -> Result<()> {
        let src = F32Image::load_linear(input_png)?;
        let blurred = lens_blur_in_memory(&src, params, radius_override);
        blurred.save_with_format(out_png, 95)
    }
}

/// Applies the full solved grading parameter JSON directly in memory in linear float32 space.
pub fn grade_image_in_memory(src_rgb: &RgbImage, settings: &Value) -> F32Image {
    let (w, h) = src_rgb.dimensions();
    let wu = w as usize;
    let hu = h as usize;
    let n = wu * hu;

    let get_f = |ptr: &str, def: f32| -> f32 {
        settings
            .pointer(ptr)
            .and_then(Value::as_f64)
            .map(|v| v as f32)
            .unwrap_or(def)
    };

    // White balance relative to neutral 6500K
    let wb_temp = get_f("/wb/temp", 6500.0);
    let wb_tint = get_f("/wb/tint", 0.0);
    let temp_norm = ((wb_temp - 6500.0) / 3500.0).clamp(-1.0, 1.0);
    let wb_r = (1.0 + temp_norm * 0.24).clamp(0.65, 1.45);
    let wb_b = (1.0 - temp_norm * 0.26).clamp(0.65, 1.45);
    let wb_g = (1.0 - wb_tint / 150.0).clamp(0.75, 1.30);

    // Tonal controls
    let exposure = get_f("/light/exposure", 0.0);
    let exp_mult = 2.0f32.powf(exposure.clamp(-5.0, 5.0));
    let contrast = get_f("/light/contrast", 0.0) / 100.0;
    let highlights = get_f("/light/highlights", 0.0) / 100.0;
    let shadows = get_f("/light/shadows", 0.0) / 100.0;
    let whites = get_f("/light/whites", 0.0) / 100.0;
    let blacks = get_f("/light/blacks", 0.0) / 100.0;

    // Color
    let vibrance = get_f("/color/vibrance", 0.0) / 100.0;
    let saturation = get_f("/color/saturation", 0.0) / 100.0;

    // HSL mixer (yellow & orange)
    let y_sat = get_f("/mixer/yellow/sat", 0.0) / 100.0;
    let y_lum = get_f("/mixer/yellow/lum", 0.0) / 100.0;
    let o_sat = get_f("/mixer/orange/sat", 0.0) / 100.0;
    let o_lum = get_f("/mixer/orange/lum", 0.0) / 100.0;

    // Split toning
    let sh_hue = get_f("/grading/shadows/hue", 0.0);
    let sh_sat = (get_f("/grading/shadows/sat", 0.0) / 100.0).clamp(0.0, 1.0);
    let sh_lum = get_f("/grading/shadows/lum", 0.0) / 100.0;
    let (sh_r, sh_g, sh_b) = hue_unit_rgb(sh_hue);

    let hi_hue = get_f("/grading/highlights/hue", 0.0);
    let hi_sat = (get_f("/grading/highlights/sat", 0.0) / 100.0).clamp(0.0, 1.0);
    let hi_lum = get_f("/grading/highlights/lum", 0.0) / 100.0;
    let (hi_r, hi_g, hi_b) = hue_unit_rgb(hi_hue);

    // Effects
    let dehaze = (get_f("/effects/dehaze", 0.0) / 100.0).clamp(0.0, 1.0);
    let clarity = get_f("/effects/clarity", 0.0) / 100.0;
    let texture = get_f("/effects/texture", 0.0) / 100.0;

    // Vignette
    let vig_amount = get_f("/vignette/amount", 0.0) / 100.0;
    let vig_mid = (get_f("/vignette/midpoint", 50.0) / 100.0).clamp(0.1, 0.9);
    let vig_feather = (get_f("/vignette/feather", 62.0) / 100.0).clamp(0.15, 1.0);

    // Grain
    let grain_amt = (get_f("/grain/amount", 0.0) / 100.0).clamp(0.0, 1.0);
    let grain_seed = settings
        .pointer("/grain/seed")
        .and_then(Value::as_u64)
        .unwrap_or(42) as u32;

    // Sharpen
    let sharpen_amt = (get_f("/detail/sharpen_amount", 0.0) / 100.0).clamp(0.0, 1.5);
    let sharpen_rad = get_f("/detail/sharpen_radius", 1.0).round().clamp(1.0, 3.0) as usize;
    let sharpen_mask = (get_f("/detail/sharpen_masking", 25.0) / 100.0).clamp(0.0, 1.0);

    // 1. Per-pixel global tonal, WB, color, mixer, split-tone, vignette, and grain pass (parallelized via rayon).
    let raw = src_rgb.as_raw();
    let mut data: Vec<[f32; 3]> = (0..n)
        .into_par_iter()
        .map(|i| {
            let x = i % wu;
            let y = i / wu;
            let r0 = srgb_to_linear(raw[i * 3] as f32 / 255.0);
            let g0 = srgb_to_linear(raw[i * 3 + 1] as f32 / 255.0);
            let b0 = srgb_to_linear(raw[i * 3 + 2] as f32 / 255.0);

            // WB + Exposure
            let mut r = (r0 * wb_r * exp_mult).max(0.0);
            let mut g = (g0 * wb_g * exp_mult).max(0.0);
            let mut b = (b0 * wb_b * exp_mult).max(0.0);

            // Dehaze (gentle black-floor tighten + micro contrast boost)
            if dehaze > 1e-4 {
                let bf = dehaze * 0.045;
                let inv = 1.0 / (1.0 - bf).max(0.2);
                r = ((r - bf) * inv).max(0.0);
                g = ((g - bf) * inv).max(0.0);
                b = ((b - bf) * inv).max(0.0);
            }

            // Work tonal curves in perceptual sRGB-like space for natural shadow/highlight feel
            let mut rs = linear_to_srgb(r);
            let mut gs = linear_to_srgb(g);
            let mut bs = linear_to_srgb(b);
            let l = rgb_luma(rs, gs, bs);

            // Blacks / Shadows / Highlights / Whites weights
            let w_bl = (1.0 - l * 3.0).clamp(0.0, 1.0).powi(2);
            let w_sh = (1.0 - l * 1.8).clamp(0.0, 1.0);
            let w_hi = ((l - 0.35) / 0.65).clamp(0.0, 1.0);
            let w_wh = ((l - 0.62) / 0.38).clamp(0.0, 1.0).powi(2);
            let tone_delta = blacks * 0.14 * w_bl
                + shadows * 0.22 * w_sh
                + highlights * 0.22 * w_hi
                + whites * 0.14 * w_wh;
            if tone_delta.abs() > 1e-5 {
                let target = (l + tone_delta).clamp(0.0, 1.0);
                if target <= l {
                    let ratio = if l > 1e-5 {
                        (target / l).clamp(0.0, 1.0)
                    } else {
                        0.0
                    };
                    rs = (rs * ratio).clamp(0.0, 1.0);
                    gs = (gs * ratio).clamp(0.0, 1.0);
                    bs = (bs * ratio).clamp(0.0, 1.0);
                } else {
                    // Lift luminance without exploding sub-LSB noise in near-black pixels
                    // (unclamped `target / l` turned (0,0,2) and (2,0,0) into neon blue/red).
                    let chroma_scale = if l > 1e-5 {
                        (target / l).min(1.65)
                    } else {
                        1.0
                    };
                    let chroma_guard = (l / 0.05).clamp(0.0, 1.0);
                    let eff_scale = 1.0 + (chroma_scale - 1.0) * chroma_guard;
                    rs = (target + (rs - l) * eff_scale).clamp(0.0, 1.0);
                    gs = (target + (gs - l) * eff_scale).clamp(0.0, 1.0);
                    bs = (target + (bs - l) * eff_scale).clamp(0.0, 1.0);
                }
            }

            // S-curve contrast around 0.5 perceptual mid-gray
            if contrast.abs() > 1e-4 {
                let k = contrast * 0.65;
                let curve = |v: f32| -> f32 {
                    let c = v.clamp(0.0, 1.0);
                    let s = c * c * (3.0 - 2.0 * c);
                    (c + (s - c) * k).clamp(0.0, 1.0)
                };
                rs = curve(rs);
                gs = curve(gs);
                bs = curve(bs);
            }

            // HSL mixer targeting yellow & orange hues
            if y_sat.abs() > 1e-4 || y_lum.abs() > 1e-4 || o_sat.abs() > 1e-4 || o_lum.abs() > 1e-4
            {
                let (hue, sat, _) = rgb_to_hsv(rs, gs, bs);
                let y_w = hue_band_weight(hue, 56.0, 24.0) * sat.min(1.0);
                let o_w = hue_band_weight(hue, 28.0, 18.0) * sat.min(1.0);
                let lm = 1.0 + y_lum * 0.14 * y_w + o_lum * 0.14 * o_w;
                let sm = (1.0 + y_sat * 0.75 * y_w + o_sat * 0.75 * o_w).clamp(0.0, 2.0);
                let ml = rgb_luma(rs, gs, bs);
                rs = ((ml + (rs - ml) * sm) * lm).clamp(0.0, 1.0);
                gs = ((ml + (gs - ml) * sm) * lm).clamp(0.0, 1.0);
                bs = ((ml + (bs - ml) * sm) * lm).clamp(0.0, 1.0);
            }

            // Split toning (luminance-proportional so near-black shadows never clip into neon color specks)
            let pl = rgb_luma(rs, gs, bs);
            if sh_sat > 1e-4 || sh_lum.abs() > 1e-4 {
                let lum_guard = (pl / 0.30).clamp(0.0, 1.0);
                let sw = (1.0 - pl).powi(2) * lum_guard;
                let t = sh_sat * 0.32 * sw;
                rs = (rs + (sh_r - 0.5) * t + sh_lum * 0.08 * sw).clamp(0.0, 1.0);
                gs = (gs + (sh_g - 0.5) * t + sh_lum * 0.08 * sw).clamp(0.0, 1.0);
                bs = (bs + (sh_b - 0.5) * t + sh_lum * 0.08 * sw).clamp(0.0, 1.0);
            }
            if hi_sat > 1e-4 || hi_lum.abs() > 1e-4 {
                let hw = pl * pl;
                let t = hi_sat * 0.30 * hw;
                rs = (rs + (hi_r - 0.5) * t + hi_lum * 0.08 * hw).clamp(0.0, 1.0);
                gs = (gs + (hi_g - 0.5) * t + hi_lum * 0.08 * hw).clamp(0.0, 1.0);
                bs = (bs + (hi_b - 0.5) * t + hi_lum * 0.08 * hw).clamp(0.0, 1.0);
            }

            // Vibrance & Saturation
            if vibrance.abs() > 1e-4 || saturation.abs() > 1e-4 {
                let ml = rgb_luma(rs, gs, bs);
                let max_c = rs.max(gs).max(bs);
                let min_c = rs.min(gs).min(bs);
                let cur_sat = if max_c > 1e-4 {
                    (max_c - min_c) / max_c
                } else {
                    0.0
                };
                let sat_mult = (1.0 + saturation + vibrance * (1.0 - cur_sat)).clamp(0.0, 2.2);
                rs = (ml + (rs - ml) * sat_mult).clamp(0.0, 1.0);
                gs = (ml + (gs - ml) * sat_mult).clamp(0.0, 1.0);
                bs = (ml + (bs - ml) * sat_mult).clamp(0.0, 1.0);
            }

            // Vignette
            if vig_amount.abs() > 1e-4 {
                let nx = (x as f32 / wu.max(1) as f32 - 0.5) * 2.0;
                let ny = (y as f32 / hu.max(1) as f32 - 0.5) * 2.0;
                let dist = (nx * nx + ny * ny).sqrt() / std::f32::consts::SQRT_2;
                let edge = ((dist - vig_mid * 0.7) / vig_feather).clamp(0.0, 1.0);
                let vg = 1.0 + vig_amount * 0.55 * edge * edge;
                rs = (rs * vg).clamp(0.0, 1.0);
                gs = (gs * vg).clamp(0.0, 1.0);
                bs = (bs * vg).clamp(0.0, 1.0);
            }

            // Subtle deterministic film grain
            if grain_amt > 1e-4 {
                let nval = hash_noise(x as u32, y as u32, grain_seed) * grain_amt * 0.065;
                rs = (rs + nval).clamp(0.0, 1.0);
                gs = (gs + nval).clamp(0.0, 1.0);
                bs = (bs + nval).clamp(0.0, 1.0);
            }

            [srgb_to_linear(rs), srgb_to_linear(gs), srgb_to_linear(bs)]
        })
        .collect();

    // 2. Spatial pass: clarity, texture, and masked sharpening (luminance-only unsharp masks).
    if clarity.abs() > 1e-3 || texture.abs() > 1e-3 || sharpen_amt > 1e-3 {
        let luma_s: Vec<f32> = data
            .par_iter()
            .map(|c| rgb_luma(linear_to_srgb(c[0]), linear_to_srgb(c[1]), linear_to_srgb(c[2])))
            .collect();

        let blur_sharp = if sharpen_amt > 1e-3 {
            Some(box_blur_sep(&luma_s, wu, hu, sharpen_rad))
        } else {
            None
        };
        let blur_tex = if texture.abs() > 1e-3 {
            Some(box_blur_sep(&luma_s, wu, hu, 3))
        } else {
            None
        };
        let blur_clar = if clarity.abs() > 1e-3 {
            let rad = ((wu.min(hu) as f32 * 0.012).round() as usize).clamp(6, 20);
            Some(box_blur_sep(&luma_s, wu, hu, rad))
        } else {
            None
        };

        data.par_iter_mut().enumerate().for_each(|(i, px)| {
            let l0 = luma_s[i];
            let mut dl = 0.0f32;
            if let Some(ref b) = blur_sharp {
                let d = l0 - b[i];
                if d.abs() >= sharpen_mask * 0.04 {
                    dl += d * sharpen_amt * 0.85;
                }
            }
            if let Some(ref b) = blur_tex {
                dl += (l0 - b[i]) * texture * 0.55;
            }
            if let Some(ref b) = blur_clar {
                let mid_w = (1.0 - (l0 - 0.5).abs() * 1.6).clamp(0.2, 1.0);
                dl += (l0 - b[i]) * clarity * 0.45 * mid_w;
            }
            if dl.abs() > 1e-5 {
                let target_s = (l0 + dl).clamp(0.0, 1.0);
                let l_lin = srgb_to_linear(l0).max(1e-4);
                let t_lin = srgb_to_linear(target_s);
                let ratio = (t_lin / l_lin).clamp(0.5, 1.8);
                px[0] = (px[0] * ratio).clamp(0.0, 1.0);
                px[1] = (px[1] * ratio).clamp(0.0, 1.0);
                px[2] = (px[2] * ratio).clamp(0.0, 1.0);
            }
        });
    }

    F32Image {
        width: w,
        height: h,
        data,
    }
}

/// Pure-Rust polygonal aperture lens blur with specular highlight boost.
/// For large radii, automatically operates on a smoothly downscaled buffer so large bokeh
/// stays silky-smooth, fast on CPU, and low-memory.
pub fn lens_blur_in_memory(src: &F32Image, params: &LensBlurParams, radius: f32) -> F32Image {
    let r_full = radius.max(0.0);
    if r_full < 0.5 {
        return src.clone();
    }

    // Choose working scale so convolution kernel radius stays <= 9 px (very fast + smooth).
    let max_k = 9.0f32;
    let scale = (max_k / r_full).clamp(0.18, 1.0);
    let sw = ((src.width as f32 * scale).round() as u32).max(16);
    let sh = ((src.height as f32 * scale).round() as u32).max(16);
    let work = if scale < 0.99 {
        resize_f32(src, sw, sh)
    } else {
        src.clone()
    };
    let k_radius = (r_full * scale).clamp(1.0, 9.0);
    let sides = match params.shape.as_str() {
        "triangle" => 3.0f32,
        "square" => 4.0,
        "pentagon" => 5.0,
        "hexagon" => 6.0,
        "heptagon" => 7.0,
        _ => 8.0,
    };
    let roundness = (params.blade_curvature / 100.0).clamp(0.0, 1.0);
    let spec_thresh = srgb_to_linear(params.threshold as f32 / 255.0);
    let spec_boost = (params.brightness / 100.0).clamp(0.0, 1.0) * 1.8;

    let kernel = build_aperture_kernel(k_radius, sides, roundness);
    let (ww, wh) = (work.width as usize, work.height as usize);
    let out_data: Vec<[f32; 3]> = (0..ww * wh)
        .into_par_iter()
        .map(|idx| {
            let cx = (idx % ww) as isize;
            let cy = (idx / ww) as isize;
            let mut sum = [0.0f32; 3];
            let mut wsum = 0.0f32;
            for &(dx, dy, kw) in &kernel {
                let sx = (cx + dx).clamp(0, ww as isize - 1) as usize;
                let sy = (cy + dy).clamp(0, wh as isize - 1) as usize;
                let p = work.data[sy * ww + sx];
                let pl = rgb_luma(p[0], p[1], p[2]);
                let boost = if spec_boost > 0.01 && pl > spec_thresh {
                    1.0 + ((pl - spec_thresh) / (1.0 - spec_thresh).max(0.05)) * spec_boost
                } else {
                    1.0
                };
                let wt = kw * boost;
                sum[0] += p[0] * wt;
                sum[1] += p[1] * wt;
                sum[2] += p[2] * wt;
                wsum += wt;
            }
            let inv = 1.0 / wsum.max(1e-6);
            [
                (sum[0] * inv).clamp(0.0, 1.0),
                (sum[1] * inv).clamp(0.0, 1.0),
                (sum[2] * inv).clamp(0.0, 1.0),
            ]
        })
        .collect();

    let blurred_work = F32Image {
        width: work.width,
        height: work.height,
        data: out_data,
    };
    if scale < 0.99 {
        resize_f32(&blurred_work, src.width, src.height)
    } else {
        blurred_work
    }
}

fn build_aperture_kernel(radius: f32, sides: f32, roundness: f32) -> Vec<(isize, isize, f32)> {
    let ir = radius.ceil() as isize;
    let mut taps = Vec::new();
    let sector = std::f32::consts::TAU / sides;
    for dy in -ir..=ir {
        for dx in -ir..=ir {
            let fx = dx as f32;
            let fy = dy as f32;
            let dist = (fx * fx + fy * fy).sqrt();
            if dist > radius + 0.5 {
                continue;
            }
            let angle = fy.atan2(fx);
            let local = ((angle % sector) + sector) % sector - sector * 0.5;
            let poly_r = radius * (sector * 0.5).cos() / local.cos().max(0.2);
            let effective_r = poly_r * (1.0 - roundness) + radius * roundness;
            let w = (effective_r + 0.5 - dist).clamp(0.0, 1.0);
            if w > 0.01 {
                taps.push((dx, dy, w));
            }
        }
    }
    taps
}

fn resize_f32(src: &F32Image, dst_w: u32, dst_h: u32) -> F32Image {
    let (sw, sh) = (src.width as usize, src.height as usize);
    let dw = dst_w as usize;
    let dh = dst_h as usize;
    let sx = (sw.saturating_sub(1)) as f32 / (dw.saturating_sub(1)).max(1) as f32;
    let sy = (sh.saturating_sub(1)) as f32 / (dh.saturating_sub(1)).max(1) as f32;
    let data: Vec<[f32; 3]> = (0..dw * dh)
        .into_par_iter()
        .map(|idx| {
            let x = idx % dw;
            let y = idx / dw;
            let fx = x as f32 * sx;
            let fy = y as f32 * sy;
            let x0 = fx.floor() as usize;
            let y0 = fy.floor() as usize;
            let x1 = (x0 + 1).min(sw - 1);
            let y1 = (y0 + 1).min(sh - 1);
            let wx = fx - x0 as f32;
            let wy = fy - y0 as f32;
            let p00 = src.data[y0 * sw + x0];
            let p10 = src.data[y0 * sw + x1];
            let p01 = src.data[y1 * sw + x0];
            let p11 = src.data[y1 * sw + x1];
            let mut out = [0.0f32; 3];
            for ch in 0..3 {
                let top = p00[ch] * (1.0 - wx) + p10[ch] * wx;
                let bot = p01[ch] * (1.0 - wx) + p11[ch] * wx;
                out[ch] = top * (1.0 - wy) + bot * wy;
            }
            out
        })
        .collect();
    F32Image {
        width: dst_w,
        height: dst_h,
        data,
    }
}

fn box_blur_sep(src: &[f32], w: usize, h: usize, radius: usize) -> Vec<f32> {
    if radius == 0 || w == 0 || h == 0 {
        return src.to_vec();
    }
    let tmp: Vec<f32> = (0..h)
        .into_par_iter()
        .flat_map_iter(|y| {
            let row = &src[y * w..(y + 1) * w];
            (0..w).map(move |x| {
                let x0 = x.saturating_sub(radius);
                let x1 = (x + radius + 1).min(w);
                let mut sum = 0.0f32;
                for &v in &row[x0..x1] {
                    sum += v;
                }
                sum / (x1 - x0) as f32
            }).collect::<Vec<_>>()
        })
        .collect();
    let mut out = vec![0.0f32; w * h];
    out.par_chunks_mut(w).enumerate().for_each(|(y, out_row)| {
        let y0 = y.saturating_sub(radius);
        let y1 = (y + radius + 1).min(h);
        let inv = 1.0 / (y1 - y0) as f32;
        for x in 0..w {
            let mut sum = 0.0f32;
            for sy in y0..y1 {
                sum += tmp[sy * w + x];
            }
            out_row[x] = sum * inv;
        }
    });
    out
}

fn hue_band_weight(hue: f32, center: f32, width: f32) -> f32 {
    let mut d = (hue - center).abs();
    if d > 180.0 {
        d = 360.0 - d;
    }
    (1.0 - d / width).clamp(0.0, 1.0)
}

fn hue_unit_rgb(hue_deg: f32) -> (f32, f32, f32) {
    let h = ((hue_deg % 360.0) + 360.0) % 360.0;
    let x = 1.0 - (((h / 60.0) % 2.0) - 1.0).abs();
    if h < 60.0 {
        (1.0, x, 0.0)
    } else if h < 120.0 {
        (x, 1.0, 0.0)
    } else if h < 180.0 {
        (0.0, 1.0, x)
    } else if h < 240.0 {
        (0.0, x, 1.0)
    } else if h < 300.0 {
        (x, 0.0, 1.0)
    } else {
        (1.0, 0.0, x)
    }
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

fn hash_noise(x: u32, y: u32, seed: u32) -> f32 {
    let mut h = x.wrapping_mul(374761393)
        ^ y.wrapping_mul(668265263)
        ^ seed.wrapping_mul(1442695041);
    h = (h ^ (h >> 13)).wrapping_mul(1274126177);
    h ^= h >> 16;
    (h as f32 / u32::MAX as f32) * 2.0 - 1.0
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::Rgb;
    use serde_json::json;

    #[test]
    fn native_grade_warms_and_brightens_image() {
        let img = RgbImage::from_pixel(16, 16, Rgb([100, 100, 100]));
        let settings = json!({
            "wb": { "mode": "custom", "temp": 8500.0, "tint": 0.0 },
            "light": { "exposure": 0.5, "contrast": 0.0, "highlights": 0.0, "shadows": 0.0, "whites": 0.0, "blacks": 0.0 },
            "color": { "vibrance": 0.0, "saturation": 0.0 }
        });
        let out = grade_image_in_memory(&img, &settings);
        let px = out.data[0];
        assert!(px[0] > px[2], "warming should raise red above blue: {px:?}");
        assert!(px[1] > srgb_to_linear(100.0 / 255.0));
    }

    #[test]
    fn native_lens_blur_softens_sharp_edge() {
        let mut data = vec![[0.05, 0.05, 0.05]; 32 * 32];
        for y in 12..20 {
            for x in 12..20 {
                data[y * 32 + x] = [0.95, 0.95, 0.95];
            }
        }
        let img = F32Image {
            width: 32,
            height: 32,
            data,
        };
        let params = LensBlurParams {
            enabled: true,
            radius: 5.0,
            shape: "octagon".to_string(),
            blade_curvature: 90.0,
            brightness: 25.0,
            threshold: 200,
            hotspot_attenuation: 0.2,
            anti_halo: true,
            use_depth_bands: false,
        };
        let out = lens_blur_in_memory(&img, &params, 5.0);
        // Pixel just outside bright square should brighten from bokeh spill.
        assert!(out.data[16 * 32 + 10][0] > 0.15);
    }

    #[test]
    fn shadow_split_tone_does_not_turn_near_black_neon_blue() {
        let img = RgbImage::from_pixel(4, 4, Rgb([6, 6, 6]));
        let settings = json!({
            "wb": { "mode": "custom", "temp": 6500.0, "tint": 0.0 },
            "light": { "exposure": 0.0, "contrast": 0.0, "highlights": 0.0, "shadows": 0.0, "whites": 0.0, "blacks": 0.0 },
            "color": { "vibrance": 30.0, "saturation": 20.0 },
            "grading": { "shadows": { "hue": 220.0, "sat": 35.0, "lum": 0.0 } }
        });
        let out = grade_image_in_memory(&img, &settings);
        let px = out.data[0];
        assert!(px[2] < 0.008, "near-black pixel should stay dark/neutral, got {px:?}");
    }

    #[test]
    fn shadow_lift_does_not_explode_near_black_noise_chroma() {
        let mut img = RgbImage::new(2, 1);
        img.put_pixel(0, 0, Rgb([0, 0, 2]));
        img.put_pixel(1, 0, Rgb([2, 0, 0]));
        let settings = json!({
            "wb": { "mode": "custom", "temp": 6500.0, "tint": 0.0 },
            "light": { "exposure": 0.0, "contrast": 20.0, "highlights": 0.0, "shadows": 35.0, "whites": 0.0, "blacks": 5.0 },
            "color": { "vibrance": 30.0, "saturation": 10.0 },
            "effects": { "dehaze": 15.0 }
        });
        let out = grade_image_in_memory(&img, &settings);
        for (idx, px) in out.data.iter().enumerate() {
            let sr = linear_to_srgb(px[0]);
            let sg = linear_to_srgb(px[1]);
            let sb = linear_to_srgb(px[2]);
            let chroma = sr.max(sg).max(sb) - sr.min(sg).min(sb);
            assert!(
                chroma < 0.08,
                "near-black pixel {idx} exploded into chroma={chroma:.3}: sRGB=({sr:.3},{sg:.3},{sb:.3})"
            );
        }
    }
}
