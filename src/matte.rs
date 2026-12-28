use crate::analyze::rgb_luma;
use image::RgbImage;

/// Grayscale float map in `[0.0, 1.0]`.
#[derive(Debug, Clone)]
pub struct GrayMap {
    pub width: u32,
    pub height: u32,
    pub data: Vec<f32>,
}

impl GrayMap {
    pub fn new(width: u32, height: u32, data: Vec<f32>) -> Self {
        debug_assert_eq!(data.len(), width as usize * height as usize);
        Self {
            width,
            height,
            data,
        }
    }

    pub fn mean(&self) -> f32 {
        if self.data.is_empty() {
            return 0.0;
        }
        let sum: f64 = self.data.iter().map(|&v| v as f64).sum();
        (sum / self.data.len() as f64) as f32
    }

    pub fn subject_fraction(&self, threshold: f32) -> f32 {
        if self.data.is_empty() {
            return 0.0;
        }
        let cnt = self.data.iter().filter(|&&v| v >= threshold).count();
        cnt as f32 / self.data.len() as f32
    }

    /// Bilinearly samples this map at normalized image coordinates `(u, v)` in `[0.0, 1.0]`.
    #[inline]
    pub fn sample_bilinear(&self, u: f32, v: f32) -> f32 {
        let w = self.width;
        let h = self.height;
        if w == 0 || h == 0 || self.data.is_empty() {
            return 0.0;
        }
        let fx = u.clamp(0.0, 1.0) * (w - 1) as f32;
        let fy = v.clamp(0.0, 1.0) * (h - 1) as f32;
        let x0 = fx.floor() as u32;
        let y0 = fy.floor() as u32;
        let x1 = (x0 + 1).min(w - 1);
        let y1 = (y0 + 1).min(h - 1);
        let wx = fx - x0 as f32;
        let wy = fy - y0 as f32;
        let wu = w as usize;
        let v00 = self.data[y0 as usize * wu + x0 as usize];
        let v10 = self.data[y0 as usize * wu + x1 as usize];
        let v01 = self.data[y1 as usize * wu + x0 as usize];
        let v11 = self.data[y1 as usize * wu + x1 as usize];
        let top = v00 * (1.0 - wx) + v10 * wx;
        let bot = v01 * (1.0 - wx) + v11 * wx;
        top * (1.0 - wy) + bot * wy
    }

    pub fn resize_bilinear(&self, dst_w: u32, dst_h: u32) -> GrayMap {
        if self.width == dst_w && self.height == dst_h {
            return self.clone();
        }
        let mut out = vec![0.0f32; dst_w as usize * dst_h as usize];
        let sx = (self.width as f32 - 1.0).max(0.0) / (dst_w as f32 - 1.0).max(1.0);
        let sy = (self.height as f32 - 1.0).max(0.0) / (dst_h as f32 - 1.0).max(1.0);
        for y in 0..dst_h {
            let fy = y as f32 * sy;
            let y0 = fy.floor() as u32;
            let y1 = (y0 + 1).min(self.height - 1);
            let wy = fy - y0 as f32;
            for x in 0..dst_w {
                let fx = x as f32 * sx;
                let x0 = fx.floor() as u32;
                let x1 = (x0 + 1).min(self.width - 1);
                let wx = fx - x0 as f32;

                let v00 = self.data[y0 as usize * self.width as usize + x0 as usize];
                let v10 = self.data[y0 as usize * self.width as usize + x1 as usize];
                let v01 = self.data[y1 as usize * self.width as usize + x0 as usize];
                let v11 = self.data[y1 as usize * self.width as usize + x1 as usize];

                let top = v00 * (1.0 - wx) + v10 * wx;
                let bot = v01 * (1.0 - wx) + v11 * wx;
                out[y as usize * dst_w as usize + x as usize] = top * (1.0 - wy) + bot * wy;
            }
        }
        GrayMap::new(dst_w, dst_h, out)
    }

    pub fn percentile(&self, q: f32) -> f32 {
        if self.data.is_empty() {
            return 0.0;
        }
        let mut hist = [0u32; 1024];
        for &v in &self.data {
            let bin = ((v.clamp(0.0, 1.0) * 1023.0).round() as usize).min(1023);
            hist[bin] += 1;
        }
        let target = (self.data.len() as f32 * q.clamp(0.0, 1.0)).ceil() as u64;
        let mut cum = 0u64;
        for (i, &c) in hist.iter().enumerate() {
            cum += c as u64;
            if cum >= target {
                return i as f32 / 1023.0;
            }
        }
        1.0
    }
}

/// Fast integral-image color Guided Filter (He et al.) aligning `p` to guide `guide_rgb`.
/// Complexity is O(W*H) independent of `radius`.
pub fn guided_filter_color(guide_rgb: &RgbImage, p: &GrayMap, radius: usize, eps: f32) -> GrayMap {
    let (w, h) = (p.width as usize, p.height as usize);
    assert_eq!((guide_rgb.width() as usize, guide_rgb.height() as usize), (w, h));
    if w == 0 || h == 0 || radius == 0 {
        return p.clone();
    }

    let n = w * h;
    let mut r = vec![0.0f64; n];
    let mut g = vec![0.0f64; n];
    let mut b = vec![0.0f64; n];
    let mut pv = vec![0.0f64; n];
    for (i, px) in guide_rgb.pixels().enumerate() {
        r[i] = px[0] as f64 / 255.0;
        g[i] = px[1] as f64 / 255.0;
        b[i] = px[2] as f64 / 255.0;
        pv[i] = p.data[i].clamp(0.0, 1.0) as f64;
    }

    let ones = vec![1.0f64; n];
    let count = box_filter(&ones, w, h, radius);

    let mean_r = box_mean(&r, &count, w, h, radius);
    let mean_g = box_mean(&g, &count, w, h, radius);
    let mean_b = box_mean(&b, &count, w, h, radius);
    let mean_p = box_mean(&pv, &count, w, h, radius);

    let cov_rp = box_cov(&r, &pv, &mean_r, &mean_p, &count, w, h, radius);
    let cov_gp = box_cov(&g, &pv, &mean_g, &mean_p, &count, w, h, radius);
    let cov_bp = box_cov(&b, &pv, &mean_b, &mean_p, &count, w, h, radius);

    let var_rr = box_cov(&r, &r, &mean_r, &mean_r, &count, w, h, radius);
    let var_rg = box_cov(&r, &g, &mean_r, &mean_g, &count, w, h, radius);
    let var_rb = box_cov(&r, &b, &mean_r, &mean_b, &count, w, h, radius);
    let var_gg = box_cov(&g, &g, &mean_g, &mean_g, &count, w, h, radius);
    let var_gb = box_cov(&g, &b, &mean_g, &mean_b, &count, w, h, radius);
    let var_bb = box_cov(&b, &b, &mean_b, &mean_b, &count, w, h, radius);

    let eps64 = eps.max(1e-6) as f64;
    let mut a_r = vec![0.0f64; n];
    let mut a_g = vec![0.0f64; n];
    let mut a_b = vec![0.0f64; n];
    let mut b_term = vec![0.0f64; n];

    for i in 0..n {
        let s = [
            [var_rr[i] + eps64, var_rg[i], var_rb[i]],
            [var_rg[i], var_gg[i] + eps64, var_gb[i]],
            [var_rb[i], var_gb[i], var_bb[i] + eps64],
        ];
        let rhs = [cov_rp[i], cov_gp[i], cov_bp[i]];
        let sol = solve_3x3(s, rhs);
        a_r[i] = sol[0];
        a_g[i] = sol[1];
        a_b[i] = sol[2];
        b_term[i] = mean_p[i] - a_r[i] * mean_r[i] - a_g[i] * mean_g[i] - a_b[i] * mean_b[i];
    }

    let mean_ar = box_mean(&a_r, &count, w, h, radius);
    let mean_ag = box_mean(&a_g, &count, w, h, radius);
    let mean_ab = box_mean(&a_b, &count, w, h, radius);
    let mean_bterm = box_mean(&b_term, &count, w, h, radius);

    let mut out = vec![0.0f32; n];
    for i in 0..n {
        let q = mean_ar[i] * r[i] + mean_ag[i] * g[i] + mean_ab[i] * b[i] + mean_bterm[i];
        out[i] = q.clamp(0.0, 1.0) as f32;
    }
    GrayMap::new(p.width, p.height, out)
}

/// Removes tiny disconnected foreground islands and fills small enclosed background holes.
pub fn cleanup_matte_morphology(matte: &GrayMap, min_island_frac: f32, max_hole_frac: f32) -> GrayMap {
    let (w, h) = (matte.width as usize, matte.height as usize);
    let total = (w * h).max(1);
    let min_island = ((total as f32 * min_island_frac).round() as usize).max(4);
    let max_hole = ((total as f32 * max_hole_frac).round() as usize).max(4);

    let mut out = matte.data.clone();
    // 1. Remove tiny foreground islands
    let mut visited = vec![false; total];
    let mut comp = Vec::new();
    let mut stack = Vec::new();
    for start in 0..total {
        if visited[start] || out[start] < 0.5 {
            continue;
        }
        comp.clear();
        stack.push(start);
        visited[start] = true;
        while let Some(idx) = stack.pop() {
            comp.push(idx);
            let x = idx % w;
            let y = idx / w;
            for (nx, ny) in neighbors(x, y, w, h) {
                let nidx = ny * w + nx;
                if !visited[nidx] && out[nidx] >= 0.5 {
                    visited[nidx] = true;
                    stack.push(nidx);
                }
            }
        }
        if comp.len() < min_island {
            for &idx in &comp {
                out[idx] = 0.0;
            }
        }
    }

    // 2. Fill small interior background holes (components not touching border)
    visited.fill(false);
    for start in 0..total {
        if visited[start] || out[start] >= 0.5 {
            continue;
        }
        comp.clear();
        let mut touches_border = false;
        stack.push(start);
        visited[start] = true;
        while let Some(idx) = stack.pop() {
            comp.push(idx);
            let x = idx % w;
            let y = idx / w;
            if x == 0 || y == 0 || x + 1 == w || y + 1 == h {
                touches_border = true;
            }
            for (nx, ny) in neighbors(x, y, w, h) {
                let nidx = ny * w + nx;
                if !visited[nidx] && out[nidx] < 0.5 {
                    visited[nidx] = true;
                    stack.push(nidx);
                }
            }
        }
        if !touches_border && comp.len() <= max_hole {
            for &idx in &comp {
                out[idx] = 1.0;
            }
        }
    }

    // Soften any hard binary transition introduced by hole-fill / island-removal
    // without touching smooth original matte pixels.
    let mut softened = out.clone();
    for y in 1..h.saturating_sub(1) {
        for x in 1..w.saturating_sub(1) {
            let i = y * w + x;
            if (out[i] - matte.data[i]).abs() > 0.25 {
                let mut sum = out[i];
                let mut cnt = 1.0f32;
                for (nx, ny) in neighbors(x, y, w, h) {
                    sum += out[ny * w + nx];
                    cnt += 1.0;
                }
                softened[i] = sum / cnt;
            }
        }
    }

    GrayMap::new(matte.width, matte.height, softened)
}

/// Builds an anti-halo background plate using multi-scale masked pull-fill inpainting
/// so subject colors never bleed into optical background blur.
pub fn build_anti_halo_plate(
    src_rgb: &RgbImage,
    matte: &GrayMap,
    hotspot_attenuation: f32,
) -> RgbImage {
    let (w, h) = (src_rgb.width() as usize, src_rgb.height() as usize);
    let n = w * h;

    // Dilate the subject mask gently so feathery edge pixels cannot contaminate
    // the pull-fill background plate without wiping out adjacent background detail.
    let dilate_r = ((w.min(h) as f32 * 0.002).round() as usize).clamp(1, 3);
    let dilated_matte = dilate_max(&matte.data, w, h, dilate_r);

    let mut color = vec![[0.0f32; 3]; n];
    let mut weight = vec![0.0f32; n];

    for i in 0..n {
        let px = src_rgb.as_raw();
        let mut r = px[i * 3] as f32 / 255.0;
        let mut g = px[i * 3 + 1] as f32 / 255.0;
        let mut b = px[i * 3 + 2] as f32 / 255.0;
        let m = dilated_matte[i].clamp(0.0, 1.0);

        // Background confidence weight: discard subject and partial-hair halo pixels.
        let bg_w = if m < 0.03 {
            1.0
        } else if m < 0.12 {
            (0.12 - m) / 0.09
        } else {
            0.0
        };

        // Gently attenuate extreme hotspots on background plate to curb bloom across edges.
        if hotspot_attenuation > 0.01 && bg_w > 0.0 {
            let luma = rgb_luma(r, g, b);
            if luma > 0.88 {
                let excess = (luma - 0.88) / 0.12;
                let gain = 1.0 - excess * hotspot_attenuation.clamp(0.0, 0.8) * 0.55;
                r *= gain;
                g *= gain;
                b *= gain;
            }
        }

        color[i] = [r * bg_w, g * bg_w, b * bg_w];
        weight[i] = bg_w;
    }

    let filled = pull_fill_pyramid(&color, &weight, w, h);

    // Clean strong saturated color bleed right outside high-contrast matte edges.
    let mut out = RgbImage::new(src_rgb.width(), src_rgb.height());
    for y in 0..h {
        for x in 0..w {
            let i = y * w + x;
            let m = matte.data[i];
            let mut rgb = filled[i];
            if m > 0.02 && m < 0.60 {
                // Blend edge ring lightly toward local average saturation
                let avg = (rgb[0] + rgb[1] + rgb[2]) / 3.0;
                let max_c = rgb[0].max(rgb[1]).max(rgb[2]);
                let min_c = rgb[0].min(rgb[1]).min(rgb[2]);
                let sat = if max_c > 1e-4 {
                    (max_c - min_c) / max_c
                } else {
                    0.0
                };
                if sat > 0.55 {
                    let desat = 0.22;
                    rgb[0] = rgb[0] * (1.0 - desat) + avg * desat;
                    rgb[1] = rgb[1] * (1.0 - desat) + avg * desat;
                    rgb[2] = rgb[2] * (1.0 - desat) + avg * desat;
                }
            }
            out.put_pixel(
                x as u32,
                y as u32,
                image::Rgb([
                    (rgb[0].clamp(0.0, 1.0) * 255.0).round() as u8,
                    (rgb[1].clamp(0.0, 1.0) * 255.0).round() as u8,
                    (rgb[2].clamp(0.0, 1.0) * 255.0).round() as u8,
                ]),
            );
        }
    }
    out
}

fn pull_fill_pyramid(
    premul_rgb: &[[f32; 3]],
    weight: &[f32],
    w: usize,
    h: usize,
) -> Vec<[f32; 3]> {
    if w <= 2 || h <= 2 {
        let mut sum = [0.0f32; 3];
        let mut wsum = 0.0f32;
        for (c, &wt) in premul_rgb.iter().zip(weight.iter()) {
            sum[0] += c[0];
            sum[1] += c[1];
            sum[2] += c[2];
            wsum += wt;
        }
        let fallback = if wsum > 1e-5 {
            [sum[0] / wsum, sum[1] / wsum, sum[2] / wsum]
        } else {
            [0.0, 0.0, 0.0]
        };
        return premul_rgb
            .iter()
            .zip(weight.iter())
            .map(|(c, &wt)| {
                if wt > 1e-4 {
                    [c[0] / wt, c[1] / wt, c[2] / wt]
                } else {
                    fallback
                }
            })
            .collect();
    }

    // Pull (downsample 2x averaging weighted valid samples)
    let cw = w.div_ceil(2);
    let ch = h.div_ceil(2);
    let mut c_rgb = vec![[0.0f32; 3]; cw * ch];
    let mut c_wt = vec![0.0f32; cw * ch];

    for cy in 0..ch {
        for cx in 0..cw {
            let mut sum = [0.0f32; 3];
            let mut ws = 0.0f32;
            for dy in 0..2 {
                let sy = (cy * 2 + dy).min(h - 1);
                for dx in 0..2 {
                    let sx = (cx * 2 + dx).min(w - 1);
                    let idx = sy * w + sx;
                    let wt = weight[idx];
                    if wt > 0.0 {
                        sum[0] += premul_rgb[idx][0];
                        sum[1] += premul_rgb[idx][1];
                        sum[2] += premul_rgb[idx][2];
                        ws += wt;
                    }
                }
            }
            let cidx = cy * cw + cx;
            if ws > 1e-5 {
                c_rgb[cidx] = sum;
                c_wt[cidx] = ws;
            }
        }
    }

    let coarse_filled = pull_fill_pyramid(&c_rgb, &c_wt, cw, ch);

    // Push (upsample coarse colors into holes, keeping original background intact)
    let mut out = vec![[0.0f32; 3]; w * h];
    for y in 0..h {
        let fy = (y as f32 * 0.5).min((ch - 1) as f32);
        let y0 = fy.floor() as usize;
        let y1 = (y0 + 1).min(ch - 1);
        let wy = fy - y0 as f32;
        for x in 0..w {
            let idx = y * w + x;
            let wt = weight[idx];
            if wt >= 0.999 {
                out[idx] = [
                    premul_rgb[idx][0] / wt,
                    premul_rgb[idx][1] / wt,
                    premul_rgb[idx][2] / wt,
                ];
                continue;
            }
            let fx = (x as f32 * 0.5).min((cw - 1) as f32);
            let x0 = fx.floor() as usize;
            let x1 = (x0 + 1).min(cw - 1);
            let wx = fx - x0 as f32;

            let c00 = coarse_filled[y0 * cw + x0];
            let c10 = coarse_filled[y0 * cw + x1];
            let c01 = coarse_filled[y1 * cw + x0];
            let c11 = coarse_filled[y1 * cw + x1];

            let mut interp = [0.0f32; 3];
            for ch_i in 0..3 {
                let top = c00[ch_i] * (1.0 - wx) + c10[ch_i] * wx;
                let bot = c01[ch_i] * (1.0 - wx) + c11[ch_i] * wx;
                interp[ch_i] = top * (1.0 - wy) + bot * wy;
            }

            if wt > 1e-4 {
                out[idx] = [
                    premul_rgb[idx][0] + interp[0] * (1.0 - wt),
                    premul_rgb[idx][1] + interp[1] * (1.0 - wt),
                    premul_rgb[idx][2] + interp[2] * (1.0 - wt),
                ];
            } else {
                out[idx] = interp;
            }
        }
    }
    out
}

fn dilate_max(src: &[f32], w: usize, h: usize, radius: usize) -> Vec<f32> {
    if radius == 0 || w == 0 || h == 0 {
        return src.to_vec();
    }
    let mut tmp = vec![0.0f32; w * h];
    for y in 0..h {
        let row = y * w;
        for x in 0..w {
            let x0 = x.saturating_sub(radius);
            let x1 = (x + radius + 1).min(w);
            let mut mx = 0.0f32;
            for sx in x0..x1 {
                mx = mx.max(src[row + sx]);
            }
            tmp[row + x] = mx;
        }
    }
    let mut out = vec![0.0f32; w * h];
    for y in 0..h {
        let y0 = y.saturating_sub(radius);
        let y1 = (y + radius + 1).min(h);
        for x in 0..w {
            let mut mx = 0.0f32;
            for sy in y0..y1 {
                mx = mx.max(tmp[sy * w + x]);
            }
            out[y * w + x] = mx;
        }
    }
    out
}

fn neighbors(x: usize, y: usize, w: usize, h: usize) -> impl Iterator<Item = (usize, usize)> {
    let left = if x > 0 { Some((x - 1, y)) } else { None };
    let right = if x + 1 < w { Some((x + 1, y)) } else { None };
    let up = if y > 0 { Some((x, y - 1)) } else { None };
    let down = if y + 1 < h { Some((x, y + 1)) } else { None };
    [left, right, up, down].into_iter().flatten()
}

fn box_filter(src: &[f64], w: usize, h: usize, radius: usize) -> Vec<f64> {
    let stride = w + 1;
    let mut sat = vec![0.0f64; (w + 1) * (h + 1)];
    for y in 0..h {
        let mut row_sum = 0.0f64;
        for x in 0..w {
            row_sum += src[y * w + x];
            sat[(y + 1) * stride + (x + 1)] = sat[y * stride + (x + 1)] + row_sum;
        }
    }
    let mut out = vec![0.0f64; w * h];
    for y in 0..h {
        let y0 = y.saturating_sub(radius);
        let y1 = (y + radius + 1).min(h);
        for x in 0..w {
            let x0 = x.saturating_sub(radius);
            let x1 = (x + radius + 1).min(w);
            out[y * w + x] = sat[y1 * stride + x1]
                - sat[y0 * stride + x1]
                - sat[y1 * stride + x0]
                + sat[y0 * stride + x0];
        }
    }
    out
}

fn box_mean(src: &[f64], count: &[f64], w: usize, h: usize, radius: usize) -> Vec<f64> {
    let sums = box_filter(src, w, h, radius);
    sums.into_iter()
        .zip(count.iter())
        .map(|(s, &c)| s / c.max(1.0))
        .collect()
}

fn box_cov(
    a: &[f64],
    b: &[f64],
    mean_a: &[f64],
    mean_b: &[f64],
    count: &[f64],
    w: usize,
    h: usize,
    radius: usize,
) -> Vec<f64> {
    let prod: Vec<f64> = a.iter().zip(b.iter()).map(|(&x, &y)| x * y).collect();
    let mean_ab = box_mean(&prod, count, w, h, radius);
    mean_ab
        .into_iter()
        .zip(mean_a.iter().zip(mean_b.iter()))
        .map(|(mab, (&ma, &mb))| mab - ma * mb)
        .collect()
}

fn solve_3x3(m: [[f64; 3]; 3], rhs: [f64; 3]) -> [f64; 3] {
    // Symmetric 3x3 cofactor inverse (note c10=c01, c20=c02, c21=c12).
    let c00 = m[1][1] * m[2][2] - m[1][2] * m[2][1];
    let c01 = m[1][2] * m[2][0] - m[1][0] * m[2][2];
    let c02 = m[1][0] * m[2][1] - m[1][1] * m[2][0];
    let det = m[0][0] * c00 + m[0][1] * c01 + m[0][2] * c02;
    if det.abs() < 1e-12 {
        return [0.0, 0.0, 0.0];
    }
    let inv_det = 1.0 / det;
    let c11 = m[0][0] * m[2][2] - m[0][2] * m[2][0];
    let c12 = m[0][1] * m[2][0] - m[0][0] * m[2][1];
    let c22 = m[0][0] * m[1][1] - m[0][1] * m[1][0];
    [
        (c00 * rhs[0] + c01 * rhs[1] + c02 * rhs[2]) * inv_det,
        (c01 * rhs[0] + c11 * rhs[1] + c12 * rhs[2]) * inv_det,
        (c02 * rhs[0] + c12 * rhs[1] + c22 * rhs[2]) * inv_det,
    ]
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::Rgb;

    #[test]
    fn guided_filter_aligns_matte_edge_to_guide() {
        let w = 32;
        let h = 32;
        let mut guide = RgbImage::new(w, h);
        let mut noisy_matte = vec![0.0f32; (w * h) as usize];
        for y in 0..h {
            for x in 0..w {
                if x < w / 2 {
                    guide.put_pixel(x, y, Rgb([20, 20, 20]));
                    noisy_matte[(y * w + x) as usize] = if x < w / 2 + 2 { 0.1 } else { 0.9 };
                } else {
                    guide.put_pixel(x, y, Rgb([235, 235, 235]));
                    noisy_matte[(y * w + x) as usize] = if x > w / 2 - 2 && x < w / 2 + 2 {
                        0.4
                    } else {
                        0.95
                    };
                }
            }
        }
        let refined = guided_filter_color(&guide, &GrayMap::new(w, h, noisy_matte), 4, 1e-3);
        let left_val = refined.data[(16 * w + 10) as usize];
        let right_val = refined.data[(16 * w + 22) as usize];
        assert!(left_val < 0.2, "left side should stay dark, got {left_val}");
        assert!(right_val > 0.8, "right side should stay bright, got {right_val}");
    }

    #[test]
    fn pull_fill_replaces_subject_with_background_color() {
        let w = 32;
        let h = 32;
        let mut img = RgbImage::from_pixel(w, h, Rgb([20, 80, 180]));
        let mut matte = vec![0.0f32; (w * h) as usize];
        for y in 10..22 {
            for x in 10..22 {
                img.put_pixel(x, y, Rgb([240, 30, 30]));
                matte[(y * w + x) as usize] = 1.0;
            }
        }
        let plate = build_anti_halo_plate(&img, &GrayMap::new(w, h, matte), 0.2);
        let center = plate.get_pixel(16, 16);
        assert!(
            center[2] > center[0],
            "subject region should be filled with blue background, got {:?}",
            center
        );
    }

    #[test]
    fn solve_3x3_handles_asymmetric_color_covariance() {
        let m = [[4.0, 1.0, 2.0], [1.0, 5.0, 3.0], [2.0, 3.0, 6.0]];
        let expected = [0.7, -1.2, 0.9];
        let rhs = [
            m[0][0] * expected[0] + m[0][1] * expected[1] + m[0][2] * expected[2],
            m[1][0] * expected[0] + m[1][1] * expected[1] + m[1][2] * expected[2],
            m[2][0] * expected[0] + m[2][1] * expected[1] + m[2][2] * expected[2],
        ];
        let got = solve_3x3(m, rhs);
        for i in 0..3 {
            assert!((got[i] - expected[i]).abs() < 1e-9, "idx {i}: got {}, want {}", got[i], expected[i]);
        }
    }

    #[test]
    fn morphology_fills_hole_and_removes_island() {
        let w = 24;
        let h = 24;
        let mut m = vec![0.0f32; (w * h) as usize];
        // Main subject block with a 2x2 hole inside
        for y in 6..18 {
            for x in 6..18 {
                m[(y * w + x) as usize] = 1.0;
            }
        }
        m[(12 * w + 12) as usize] = 0.0;
        m[(12 * w + 13) as usize] = 0.0;
        // Tiny stray island
        m[(1 * w + 1) as usize] = 1.0;
        m[(1 * w + 2) as usize] = 1.0;

        let cleaned = cleanup_matte_morphology(&GrayMap::new(w, h, m), 0.02, 0.05);
        assert_eq!(cleaned.data[(12 * w + 12) as usize], 1.0);
        assert_eq!(cleaned.data[(1 * w + 1) as usize], 0.0);
    }
}
