//! Eye mask extraction, per-eye geometric iris fitting, and sclera protection.

use crate::analyze::{linear_to_srgb, rgb_luma};
use crate::composite::F32Image;
use crate::matte::GrayMap;
use crate::regions::common::smoothstep;
use std::collections::BTreeMap;

/// Raw eye mask with an eased lower threshold so weaker side/small eyes survive into iris fitting.
pub(crate) fn eyes_mask(raw: &BTreeMap<String, GrayMap>) -> Option<GrayMap> {
    raw.get("eyes").map(|m| {
        let data = m.data.iter().map(|&v| smoothstep(0.10, 0.50, v)).collect();
        GrayMap::new(m.width, m.height, data)
    })
}

/// Computes the eye region's bright sclera reference (`p90` luma) for fallback sclera protection.
pub(crate) fn eye_p90_luma(img: &F32Image, eff_map: &GrayMap) -> f32 {
    let (w, h) = (img.width as usize, img.height as usize);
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
}

/// Protects bright, low-saturation sclera (whites of the eyes) in the fallback path.
pub(crate) fn sclera_blend_factor(rs: f32, gs: f32, bs: f32, p90_luma: f32) -> f32 {
    let pl = rgb_luma(rs, gs, bs);
    let max_c = rs.max(gs).max(bs);
    let sat = if max_c > 1e-4 {
        (max_c - rs.min(gs).min(bs)) / max_c
    } else {
        0.0
    };
    let rel_l = pl / p90_luma.max(0.22);
    let sclera_w = smoothstep(0.42, 0.68, rel_l) * (1.0 - smoothstep(0.42, 0.65, sat));
    1.0 - sclera_w
}

/// Replaces the coarse stride-4 `face-parsing-b5` eye blob with a crisp per-eye geometric iris
/// circle fitted on full-res image pixels. Keeps color strictly inside the dark limbal ring and
/// normalizes left/right eye confidence independently.
pub(crate) fn detect_eye_iris_pixels(img: &F32Image, eye_mask: &GrayMap) -> Vec<(usize, f32)> {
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
        let mut rb_s = vec![0.0f32; dw * dh];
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
                rb_s[idx] = rs - bs;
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
        let mut skin_s = vec![0.0f32; dw * dh];
        for i in 0..dw * dh {
            // Allow wider saturation on sclera because global/subject grading may already have
            // warmed eye whites before the `eyes` rule runs.
            sclera_s[i] = smoothstep(0.42 * p90, 0.78 * p90, l_s[i])
                * (1.0 - smoothstep(0.38, 0.68, s_s[i]));
            // Warm eyelid / tear-duct / corner skin (kept gentler than warm hazel irises).
            skin_s[i] = smoothstep(0.16, 0.30, rb_s[i])
                * smoothstep(0.30 * p90, 0.62 * p90, l_s[i]);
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
        let cy_lo = (my0 as f32 + eh * 0.22).round().max(2.0) as usize;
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
                    let mut inner_sc = 0.0f32;
                    let mut inner_sk = 0.0f32;
                    for &(gx, gy) in &grid_pts {
                        let px = (cfx + gx * rad).round().clamp(0.0, (dw - 1) as f32) as usize;
                        let py = (cfy + gy * rad).round().clamp(0.0, (dh - 1) as f32) as usize;
                        let idx = py * dw + px;
                        inner_l += l_s[idx];
                        inner_p += p_s[idx];
                        inner_sc += sclera_s[idx];
                        inner_sk += skin_s[idx];
                    }
                    let inv_g = 1.0 / grid_pts.len() as f32;
                    inner_l *= inv_g;
                    inner_p *= inv_g;
                    inner_sc *= inv_g;
                    inner_sk *= inv_g;
                    if inner_p < 0.30 {
                        continue;
                    }

                    let arc_stats = |angles: &[f32; 9]| -> (f32, f32, f32, f32) {
                        let (mut gsum, mut sc_out, mut sc_in, mut lo_sum) =
                            (0.0f32, 0.0f32, 0.0f32, 0.0f32);
                        for &a in angles {
                            let ca = a.cos();
                            let sa = a.sin();
                            let xin =
                                (cfx + ca * rad * 0.84).round().clamp(0.0, (dw - 1) as f32) as usize;
                            let yin =
                                (cfy + sa * rad * 0.84).round().clamp(0.0, (dh - 1) as f32) as usize;
                            let xout =
                                (cfx + ca * rad * 1.28).round().clamp(0.0, (dw - 1) as f32) as usize;
                            let yout =
                                (cfy + sa * rad * 1.28).round().clamp(0.0, (dh - 1) as f32) as usize;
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
                    // Balance bilateral `min` (anchors centered eyes against dark upper lashes)
                    // with average (prevents side-gaze eyes from sliding into a dark corner).
                    let grad_score = 0.58 * gl.min(gr) + 0.42 * (gl + gr) * 0.5;
                    let sclera_score = 0.58 * scl.min(scr) + 0.42 * (scl + scr) * 0.5;
                    let inner_sclera_pen = 0.5 * (scil + scir);
                    let outer_l = 0.5 * (lol + lor);
                    let score = grad_score * 1.5
                        + sclera_score * 1.65
                        + (outer_l - inner_l) * 1.25
                        - inner_sclera_pen * 1.4
                        - inner_sc * 0.65
                        - inner_sk * 0.75
                        + inner_p * 0.22;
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

        // 3. Emit crisp feathered iris pixels clipped strictly to the open-eye aperture and
        // inside the dark limbal ring so eyelashes, eyelids, eye corners, and white sclera
        // never pick up iris color (even on side-gaze eyes).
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
                let pv = roi_p[ry * rw + rx];
                let open_eye = smoothstep(0.18, 0.44, pv);
                if open_eye < 1e-4 {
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
                let rim_w = smoothstep(rad * 0.62, rad * 0.88, dist);
                let bright_sclera = smoothstep(0.56 * p90_f, 0.80 * p90_f, luma)
                    * (1.0 - smoothstep(0.24, 0.42, sat));
                let rim_sclera = rim_w
                    * smoothstep(0.36 * p90_f, 0.62 * p90_f, luma)
                    * (1.0 - smoothstep(0.35, 0.62, sat));
                let warm_skin = smoothstep(0.18, 0.30, rs - bs)
                    * smoothstep(0.28 * p90_f, 0.55 * p90_f, luma);
                let lower_rim_sclera = smoothstep(rad * 0.56, rad * 0.84, dy)
                    * smoothstep(0.34 * p90_f, 0.56 * p90_f, luma);
                let upper_lash = smoothstep(-rad * 0.42, -rad * 0.82, dy)
                    * (1.0 - smoothstep(0.08 * p90_f, 0.18 * p90_f, luma))
                    * (1.0 - smoothstep(0.65, 0.90, pv));
                let alpha = (circle
                    * open_eye
                    * (1.0 - bright_sclera)
                    * (1.0 - rim_sclera)
                    * (1.0 - warm_skin)
                    * (1.0 - lower_rim_sclera)
                    * (1.0 - upper_lash))
                    .clamp(0.0, 1.0);
                if alpha >= 1e-4 {
                    out.push((img_idx, alpha));
                }
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::analyze::srgb_to_linear;
    use crate::recipe::RegionRule;
    use crate::regions::apply_region_adjustments;

    #[test]
    fn eyes_target_color_tints_iris_without_dyeing_white_sclera() {
        let iris_lin = [
            srgb_to_linear(0.18),
            srgb_to_linear(0.12),
            srgb_to_linear(0.08),
        ];
        let sclera_lin = [
            srgb_to_linear(0.75),
            srgb_to_linear(0.72),
            srgb_to_linear(0.71),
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
        assert!(img.data[0][2] > img.data[0][0], "iris should turn blue: {:?}", img.data[0]);
        let sr = linear_to_srgb(img.data[2][0]);
        let sb = linear_to_srgb(img.data[2][2]);
        assert!((sb - sr).abs() < 0.08, "sclera must stay white, got r={sr:.3}, b={sb:.3}");
    }

    #[test]
    fn side_gaze_iris_fitter_clips_strictly_to_open_eye_mask() {
        // Synthetic 64x36 side-gaze eye: white sclera on left, dark iris near right edge,
        // dark eyelid/corner skin immediately right of the eye mask (outside open eye).
        let (w, h) = (64usize, 36usize);
        let sclera = [srgb_to_linear(0.85), srgb_to_linear(0.83), srgb_to_linear(0.82)];
        let iris = [srgb_to_linear(0.18), srgb_to_linear(0.14), srgb_to_linear(0.10)];
        let lid_skin = [srgb_to_linear(0.55), srgb_to_linear(0.38), srgb_to_linear(0.28)];
        let dark_corner = [srgb_to_linear(0.16), srgb_to_linear(0.10), srgb_to_linear(0.08)];

        let mut data = vec![lid_skin; w * h];
        let mut mask = vec![0.0f32; w * h];
        let (cx, cy, rx, ry) = (32.0f32, 18.0f32, 18.0f32, 9.0f32);
        let (icx, icy, ir) = (40.0f32, 18.0f32, 7.5f32);
        for y in 0..h {
            for x in 0..w {
                let ex = (x as f32 - cx) / rx;
                let ey = (y as f32 - cy) / ry;
                let in_eye = ex * ex + ey * ey <= 1.0;
                let id = ((x as f32 - icx).powi(2) + (y as f32 - icy).powi(2)).sqrt();
                let idx = y * w + x;
                if in_eye {
                    mask[idx] = 1.0;
                    data[idx] = if id <= ir { iris } else { sclera };
                } else if id <= ir + 3.0 {
                    // Dark corner/eyelash pixels just outside open eye aperture.
                    data[idx] = dark_corner;
                }
            }
        }
        let img = F32Image { width: w as u32, height: h as u32, data };
        let eye_mask = GrayMap::new(w as u32, h as u32, mask.clone());
        let pixels = detect_eye_iris_pixels(&img, &eye_mask);
        assert!(!pixels.is_empty(), "should detect side-gaze iris pixels");
        for (idx, alpha) in pixels {
            assert!(
                mask[idx] > 0.18,
                "emitted pixel at ({}, {}) with alpha={alpha:.3} leaked outside open eye mask",
                idx % w,
                idx / w
            );
        }
    }
}
