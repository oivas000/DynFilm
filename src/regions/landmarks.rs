//! 478-point face & iris landmark caching and sub-pixel SDF polygon rasterization.
//!
//! Uses MediaPipe Face Landmarker canonical indices produced by `face-landmarker-478`
//! on roll-aligned crops detected by `yunet-2023mar`. Falls back cleanly to coarse
//! `face-parsing-b5` masks whenever landmark models are absent or detect no faces.

use crate::analyze::{linear_to_srgb, rgb_luma};
use crate::cache::DiskCache;
use crate::composite::F32Image;
use crate::matte::GrayMap;
use crate::perceive::{FaceDetectModel, FaceLandmarkModel, FaceLandmarkSet, IrisRefineModel};
use crate::regions::common::smoothstep;
use anyhow::Result;
use image::RgbImage;
use std::fs;
use std::io::Write;
use std::path::Path;

/// Canonical MediaPipe 478 open-eye aperture contour (subject's right eye / viewer's left).
pub const EYE_RIGHT_CONTOUR: &[usize] = &[
    33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246,
];
pub const IRIS_RIGHT_CENTER: usize = 468;
pub const IRIS_RIGHT_RING: &[usize] = &[469, 470, 471, 472];

/// Canonical MediaPipe 478 open-eye aperture contour (subject's left eye / viewer's right).
pub const EYE_LEFT_CONTOUR: &[usize] = &[
    362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398,
];
pub const IRIS_LEFT_CENTER: usize = 473;
pub const IRIS_LEFT_RING: &[usize] = &[474, 475, 476, 477];

/// Outer lip boundary (closed loop, 20 points).
pub const LIPS_OUTER_CONTOUR: &[usize] = &[
    61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 409, 270, 269, 267, 0, 37, 39, 40, 185,
];

/// Inner mouth opening (closed loop, 20 points — cleanly isolates teeth & gums from lips).
pub const LIPS_INNER_CONTOUR: &[usize] = &[
    78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308, 415, 310, 311, 312, 13, 82, 81, 80, 191,
];

/// Eyebrow contours (subject's right / viewer's left, and subject's left / viewer's right).
pub const BROW_RIGHT_CONTOUR: &[usize] = &[70, 63, 105, 66, 107, 55, 65, 52, 53, 46];
pub const BROW_LEFT_CONTOUR: &[usize] = &[300, 293, 334, 296, 336, 285, 295, 282, 283, 276];

const MIN_FACE_PRESENCE: f32 = 0.45;
const LANDMARK_COUNT: usize = 478;
const CACHE_KIND: &str = "face_landmarks";

/// Returns cache file path for a serialized landmark set list.
fn landmark_cache_path(cache: &DiskCache, src_hash: &str, model_id: &str) -> std::path::PathBuf {
    cache.entry_path(src_hash, CACHE_KIND, model_id)
}

/// Serializes detected faces' 478-point landmark sets (~5.7 KB per face).
pub fn save_landmarks(path: &Path, faces: &[FaceLandmarkSet]) -> Result<()> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    let mut buf = Vec::with_capacity(4 + faces.len() * (4 + LANDMARK_COUNT * 12));
    buf.extend_from_slice(&(faces.len() as u32).to_le_bytes());
    for f in faces {
        buf.extend_from_slice(&f.presence.to_le_bytes());
        for i in 0..LANDMARK_COUNT {
            let p = f.points.get(i).copied().unwrap_or([0.0, 0.0, 0.0]);
            buf.extend_from_slice(&p[0].to_le_bytes());
            buf.extend_from_slice(&p[1].to_le_bytes());
            buf.extend_from_slice(&p[2].to_le_bytes());
        }
    }
    let mut file = fs::File::create(path)?;
    file.write_all(&buf)?;
    Ok(())
}

/// Loads cached 478-point landmark sets if present and structurally valid.
pub fn load_cached_landmarks(
    cache: &DiskCache,
    src_hash: &str,
    model_id: &str,
) -> Option<Vec<FaceLandmarkSet>> {
    let path = landmark_cache_path(cache, src_hash, model_id);
    let bytes = fs::read(path).ok()?;
    if bytes.len() < 4 {
        return None;
    }
    let count = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]) as usize;
    let stride = 4 + LANDMARK_COUNT * 12;
    if bytes.len() != 4 + count * stride {
        return None;
    }
    let mut faces = Vec::with_capacity(count);
    let mut off = 4usize;
    for _ in 0..count {
        let presence = f32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]]);
        off += 4;
        let mut points = Vec::with_capacity(LANDMARK_COUNT);
        for _ in 0..LANDMARK_COUNT {
            let x = f32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]]);
            let y = f32::from_le_bytes([bytes[off + 4], bytes[off + 5], bytes[off + 6], bytes[off + 7]]);
            let z = f32::from_le_bytes([bytes[off + 8], bytes[off + 9], bytes[off + 10], bytes[off + 11]]);
            off += 12;
            points.push([x, y, z]);
        }
        faces.push(FaceLandmarkSet { presence, points });
    }
    Some(faces)
}

/// Detects all faces with `detector`, predicts 478-point landmarks with `landmarker`, and
/// optionally refines both eyes with the high-res Stage-2 `iris_refiner`, saving the compact
/// result in `DiskCache` (even when 0 faces are found, to skip re-runs).
pub fn ensure_landmarks_cached(
    rgb: &RgbImage,
    src_hash: &str,
    cache: &DiskCache,
    detector: &mut dyn FaceDetectModel,
    landmarker: &mut dyn FaceLandmarkModel,
    mut iris_refiner: Option<&mut (dyn IrisRefineModel + '_)>,
) -> Result<()> {
    let refiner_id = iris_refiner.as_deref().map(|r| r.id());
    let model_id = landmarks_model_key(detector.id(), landmarker.id(), refiner_id);
    let path = landmark_cache_path(cache, src_hash, &model_id);
    if path.is_file() {
        return Ok(());
    }
    let faces = detector.detect_faces(rgb)?;
    let mut sets = Vec::with_capacity(faces.len());
    for face in &faces {
        if let Ok(mut lm) = landmarker.predict_landmarks(rgb, face)
            && lm.presence >= MIN_FACE_PRESENCE
            && lm.points.len() >= LANDMARK_COUNT
        {
            if let Some(ref mut refiner) = iris_refiner {
                let _ = refiner.refine_eyes(rgb, &mut lm);
            }
            sets.push(lm);
        }
    }
    save_landmarks(&path, &sets)?;
    Ok(())
}

/// Combined cache key used by `ensure_landmarks_cached` and `load_cached_landmarks`.
pub fn landmarks_model_key(
    detect_id: &str,
    landmark_id: &str,
    iris_refine_id: Option<&str>,
) -> String {
    match iris_refine_id {
        Some(r) => format!("{detect_id}_{landmark_id}_{r}"),
        None => format!("{detect_id}_{landmark_id}"),
    }
}

fn polygon_pts(face: &FaceLandmarkSet, indices: &[usize], w: f32, h: f32) -> Vec<(f32, f32)> {
    indices
        .iter()
        .filter_map(|&idx| face.points.get(idx).map(|p| (p[0] * w, p[1] * h)))
        .collect()
}

fn polygon_bbox(poly: &[(f32, f32)], w: usize, h: usize, pad: f32) -> Option<(usize, usize, usize, usize)> {
    if poly.len() < 3 || w == 0 || h == 0 {
        return None;
    }
    let mut min_x = f32::INFINITY;
    let mut max_x = f32::NEG_INFINITY;
    let mut min_y = f32::INFINITY;
    let mut max_y = f32::NEG_INFINITY;
    for &(x, y) in poly {
        min_x = min_x.min(x);
        max_x = max_x.max(x);
        min_y = min_y.min(y);
        max_y = max_y.max(y);
    }
    let x0 = (min_x - pad).floor().clamp(0.0, (w - 1) as f32) as usize;
    let y0 = (min_y - pad).floor().clamp(0.0, (h - 1) as f32) as usize;
    let x1 = (max_x + pad).ceil().clamp(0.0, w as f32) as usize;
    let y1 = (max_y + pad).ceil().clamp(0.0, h as f32) as usize;
    if x1 <= x0 || y1 <= y0 {
        None
    } else {
        Some((x0, y0, x1, y1))
    }
}

/// Exact signed distance from `(px, py)` to a closed polygon (positive inside, negative outside).
pub(crate) fn polygon_signed_distance(px: f32, py: f32, poly: &[(f32, f32)]) -> f32 {
    let n = poly.len();
    if n < 3 {
        return f32::NEG_INFINITY;
    }
    let mut inside = false;
    let mut min_d2 = f32::INFINITY;
    let mut j = n - 1;
    for i in 0..n {
        let (xi, yi) = poly[i];
        let (xj, yj) = poly[j];
        if ((yi > py) != (yj > py)) && (px < (xj - xi) * (py - yi) / (yj - yi) + xi) {
            inside = !inside;
        }
        let dx = xi - xj;
        let dy = yi - yj;
        let len2 = dx * dx + dy * dy;
        let t = if len2 > 1e-8 {
            (((px - xj) * dx + (py - yj) * dy) / len2).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let cx = xj + t * dx;
        let cy = yj + t * dy;
        let ex = px - cx;
        let ey = py - cy;
        let d2 = ex * ex + ey * ey;
        if d2 < min_d2 {
            min_d2 = d2;
        }
        j = i;
    }
    let d = min_d2.sqrt();
    if inside { d } else { -d }
}

fn stamp_polygon_max(data: &mut [f32], w: usize, h: usize, poly: &[(f32, f32)], feather: f32) {
    let Some((x0, y0, x1, y1)) = polygon_bbox(poly, w, h, feather + 1.5) else {
        return;
    };
    let f = feather.max(0.5);
    for y in y0..y1 {
        let py = y as f32 + 0.5;
        for x in x0..x1 {
            let px = x as f32 + 0.5;
            let sd = polygon_signed_distance(px, py, poly);
            let a = smoothstep(-f, f, sd);
            let idx = y * w + x;
            if a > data[idx] {
                data[idx] = a;
            }
        }
    }
}

/// Rasterizes exact open-eye aperture polygons for all detected faces.
pub(crate) fn rasterize_eye_aperture_mask(faces: &[FaceLandmarkSet], w: u32, h: u32) -> GrayMap {
    let (wu, hu) = (w as usize, h as usize);
    let (wf, hf) = (w as f32, h as f32);
    let mut data = vec![0.0f32; wu * hu];
    for f in faces {
        for contour in [EYE_RIGHT_CONTOUR, EYE_LEFT_CONTOUR] {
            let poly = polygon_pts(f, contour, wf, hf);
            let feather = ((poly_width(&poly) * 0.025).clamp(0.6, 2.2)) as f32;
            stamp_polygon_max(&mut data, wu, hu, &poly, feather);
        }
    }
    GrayMap::new(w, h, data)
}

/// Rasterizes exact lip donut polygons (`outer_lips \ inner_mouth`) for all detected faces.
pub(crate) fn rasterize_lips_mask(faces: &[FaceLandmarkSet], w: u32, h: u32) -> GrayMap {
    let (wu, hu) = (w as usize, h as usize);
    let (wf, hf) = (w as f32, h as f32);
    let mut data = vec![0.0f32; wu * hu];
    for f in faces {
        let outer = polygon_pts(f, LIPS_OUTER_CONTOUR, wf, hf);
        let inner = polygon_pts(f, LIPS_INNER_CONTOUR, wf, hf);
        let feather = (poly_width(&outer) * 0.015).clamp(0.6, 2.5);
        let Some((x0, y0, x1, y1)) = polygon_bbox(&outer, wu, hu, feather + 1.5) else {
            continue;
        };
        for y in y0..y1 {
            let py = y as f32 + 0.5;
            for x in x0..x1 {
                let px = x as f32 + 0.5;
                let sd_out = polygon_signed_distance(px, py, &outer);
                let out_a = smoothstep(-feather, feather, sd_out);
                if out_a < 1e-4 {
                    continue;
                }
                let sd_in = polygon_signed_distance(px, py, &inner);
                let hole = smoothstep(-feather * 0.7, feather * 0.7, sd_in);
                let a = (out_a * (1.0 - hole)).clamp(0.0, 1.0);
                let idx = y * wu + x;
                if a > data[idx] {
                    data[idx] = a;
                }
            }
        }
    }
    GrayMap::new(w, h, data)
}

/// Rasterizes exact inner-mouth opening polygons (teeth + gums only, excluding lips & skin).
pub(crate) fn rasterize_mouth_mask(faces: &[FaceLandmarkSet], w: u32, h: u32) -> GrayMap {
    let (wu, hu) = (w as usize, h as usize);
    let (wf, hf) = (w as f32, h as f32);
    let mut data = vec![0.0f32; wu * hu];
    for f in faces {
        let inner = polygon_pts(f, LIPS_INNER_CONTOUR, wf, hf);
        let feather = (poly_width(&inner) * 0.015).clamp(0.5, 2.0);
        stamp_polygon_max(&mut data, wu, hu, &inner, feather);
    }
    GrayMap::new(w, h, data)
}

/// Rasterizes exact eyebrow polygons for all detected faces.
pub(crate) fn rasterize_eyebrows_mask(faces: &[FaceLandmarkSet], w: u32, h: u32) -> GrayMap {
    let (wu, hu) = (w as usize, h as usize);
    let (wf, hf) = (w as f32, h as f32);
    let mut data = vec![0.0f32; wu * hu];
    for f in faces {
        for contour in [BROW_RIGHT_CONTOUR, BROW_LEFT_CONTOUR] {
            let poly = polygon_pts(f, contour, wf, hf);
            let feather = (poly_width(&poly) * 0.03).clamp(0.8, 3.0);
            stamp_polygon_max(&mut data, wu, hu, &poly, feather);
        }
    }
    GrayMap::new(w, h, data)
}

fn poly_width(poly: &[(f32, f32)]) -> f32 {
    let mut min_x = f32::INFINITY;
    let mut max_x = f32::NEG_INFINITY;
    for &(x, _) in poly {
        min_x = min_x.min(x);
        max_x = max_x.max(x);
    }
    (max_x - min_x).max(1.0)
}

fn poly_height(poly: &[(f32, f32)]) -> f32 {
    let mut min_y = f32::INFINITY;
    let mut max_y = f32::NEG_INFINITY;
    for &(_, y) in poly {
        min_y = min_y.min(y);
        max_y = max_y.max(y);
    }
    (max_y - min_y).max(1.0)
}

/// Computes exact full-resolution visible iris pixels by intersecting each face's 5-point
/// MediaPipe iris circle (`468..472` / `473..477`) with the exact 16-point open-eye aperture
/// polygon, using ungraded `guide_img` only for white specular catchlight protection.
///
/// Works accurately across head tilts, extreme side-gaze, small/multiple faces, and arbitrary
/// lighting where color/gradient circle fitting fails.
pub(crate) fn rasterize_iris_pixels_fullres(
    faces: &[FaceLandmarkSet],
    guide_img: &F32Image,
) -> Vec<(usize, f32)> {
    let (w, h) = (guide_img.width as usize, guide_img.height as usize);
    let (wf, hf) = (w as f32, h as f32);
    let mut out = Vec::new();

    for f in faces {
        if f.points.len() < LANDMARK_COUNT {
            continue;
        }
        for (eye_contour, center_idx, ring_indices) in [
            (EYE_RIGHT_CONTOUR, IRIS_RIGHT_CENTER, IRIS_RIGHT_RING),
            (EYE_LEFT_CONTOUR, IRIS_LEFT_CENTER, IRIS_LEFT_RING),
        ] {
            let eye_poly = polygon_pts(f, eye_contour, wf, hf);
            let ew = poly_width(&eye_poly);
            let eh = poly_height(&eye_poly);
            // Blink / occluded / tiny-face confidence gate.
            if ew < 6.0 || eh < 2.2 || eh / ew < 0.08 {
                continue;
            }
            let c = f.points[center_idx];
            let cx = c[0] * wf;
            let cy = c[1] * hf;

            // Robust iris radius from median/mean of the 4 cardinal iris-ring landmarks.
            let mut rads = [0.0f32; 4];
            for (k, &ri) in ring_indices.iter().enumerate() {
                let p = f.points[ri];
                let dx = p[0] * wf - cx;
                let dy = p[1] * hf - cy;
                rads[k] = (dx * dx + dy * dy).sqrt();
            }
            rads.sort_by(|a, b| a.total_cmp(b));
            let rad = 0.5 * (rads[1] + rads[2]);
            if rad < 2.0 {
                continue;
            }

            // Compute eye bright sclera reference (p90 luma) from ungraded guide pixels.
            let Some((ex0, ey0, ex1, ey1)) = polygon_bbox(&eye_poly, w, h, 0.0) else {
                continue;
            };
            let step = (((ex1 - ex0) * (ey1 - ey0)) / 400).max(1);
            let mut lumas = Vec::new();
            let mut k = 0usize;
            for y in ey0..ey1 {
                for x in ex0..ex1 {
                    if k % step == 0 {
                        let px = guide_img.data[y * w + x];
                        lumas.push(rgb_luma(
                            linear_to_srgb(px[0]),
                            linear_to_srgb(px[1]),
                            linear_to_srgb(px[2]),
                        ));
                    }
                    k += 1;
                }
            }
            let p90 = if lumas.len() >= 4 {
                lumas.sort_by(|a, b| a.total_cmp(b));
                lumas[(lumas.len() * 9) / 10].max(0.25)
            } else {
                0.75
            };

            let x0 = (cx - rad * 1.04).floor().clamp(0.0, (w - 1) as f32) as usize;
            let x1 = (cx + rad * 1.04).ceil().clamp(0.0, w as f32) as usize;
            let y0 = (cy - rad * 1.04).floor().clamp(0.0, (h - 1) as f32) as usize;
            let y1 = (cy + rad * 1.04).ceil().clamp(0.0, h as f32) as usize;
            let lid_feather = (eh * 0.045).clamp(0.5, 1.8);
            // Inset eye aperture slightly (0.4 px) so upper/lower lash lines stay untouched.
            let lid_inset = (eh * 0.03).clamp(0.3, 1.4);

            for y in y0..y1 {
                let py = y as f32 + 0.5;
                let dy = py - cy;
                for x in x0..x1 {
                    let px = x as f32 + 0.5;
                    let dx = px - cx;
                    let dist = (dx * dx + dy * dy).sqrt();
                    let circle = 1.0 - smoothstep(rad * 0.86, rad * 0.99, dist);
                    if circle < 1e-4 {
                        continue;
                    }
                    let sd = polygon_signed_distance(px, py, &eye_poly) - lid_inset;
                    let open_eye = smoothstep(-lid_feather, lid_feather, sd);
                    if open_eye < 1e-4 {
                        continue;
                    }
                    let img_idx = y * w + x;
                    let col = guide_img.data[img_idx];
                    let rs = linear_to_srgb(col[0]);
                    let gs = linear_to_srgb(col[1]);
                    let bs = linear_to_srgb(col[2]);
                    let luma = rgb_luma(rs, gs, bs);
                    let maxc = rs.max(gs).max(bs);
                    let sat = if maxc > 1e-4 { (maxc - rs.min(gs).min(bs)) / maxc } else { 0.0 };
                    // Preserve crisp white specular catchlights and any 1px rim sclera anti-alias.
                    let catchlight = smoothstep(0.76 * p90, 0.92 * p90, luma)
                        * (1.0 - smoothstep(0.18, 0.34, sat));
                    let rim_sclera = smoothstep(rad * 0.72, rad * 0.95, dist)
                        * smoothstep(0.46 * p90, 0.72 * p90, luma)
                        * (1.0 - smoothstep(0.28, 0.52, sat));
                    let alpha = (circle * open_eye * (1.0 - catchlight) * (1.0 - rim_sclera))
                        .clamp(0.0, 1.0);
                    if alpha >= 1e-4 {
                        out.push((img_idx, alpha));
                    }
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

    #[test]
    fn iris_rasterizer_clips_to_exact_eye_polygon_on_side_gaze() {
        let mut pts = vec![[0.0f32; 3]; LANDMARK_COUNT];
        // Build an almond eye centered at (0.5, 0.5), width 0.40, height 0.16.
        for (i, &idx) in EYE_RIGHT_CONTOUR.iter().enumerate() {
            let a = std::f32::consts::TAU * (i as f32 / EYE_RIGHT_CONTOUR.len() as f32);
            pts[idx] = [0.5 + 0.20 * a.cos(), 0.5 + 0.08 * a.sin(), 0.0];
        }
        // Extreme side-gaze iris shifted toward right corner (center at x=0.62, r=0.10).
        pts[IRIS_RIGHT_CENTER] = [0.62, 0.50, 0.0];
        pts[469] = [0.72, 0.50, 0.0];
        pts[470] = [0.62, 0.60, 0.0];
        pts[471] = [0.52, 0.50, 0.0];
        pts[472] = [0.62, 0.40, 0.0];
        // Collapse left eye (simulate blink/closed eye -> must emit 0 pixels).
        for &idx in EYE_LEFT_CONTOUR {
            pts[idx] = [0.20, 0.50, 0.0];
        }

        let (w, h) = (100usize, 100usize);
        let dark_iris = [srgb_to_linear(0.18), srgb_to_linear(0.14), srgb_to_linear(0.10)];
        let img = F32Image {
            width: w as u32,
            height: h as u32,
            data: vec![dark_iris; w * h],
        };
        let face = FaceLandmarkSet { presence: 0.99, points: pts };
        let eye_poly = polygon_pts(&face, EYE_RIGHT_CONTOUR, w as f32, h as f32);
        let px = rasterize_iris_pixels_fullres(&[face], &img);
        assert!(!px.is_empty(), "visible side-gaze iris should emit pixels");
        for (idx, a) in px {
            let x = (idx % w) as f32 + 0.5;
            let y = (idx / w) as f32 + 0.5;
            let sd = polygon_signed_distance(x, y, &eye_poly);
            assert!(
                sd > -2.5,
                "iris pixel ({x}, {y}) alpha={a:.3} leaked outside eye polygon (sd={sd:.2})"
            );
        }
    }

    #[test]
    fn landmarks_round_trip_binary_cache() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("test.bin");
        let mut pts = vec![[0.0f32; 3]; LANDMARK_COUNT];
        pts[468] = [0.42, 0.37, -0.01];
        let src = vec![FaceLandmarkSet { presence: 0.91, points: pts }];
        save_landmarks(&path, &src).unwrap();
        let cache = DiskCache::new(dir.path().to_path_buf());
        let saved_path = cache.entry_path("abcd", CACHE_KIND, "yunet_lm");
        fs::create_dir_all(saved_path.parent().unwrap()).unwrap();
        fs::copy(&path, &saved_path).unwrap();
        let loaded = load_cached_landmarks(&cache, "abcd", "yunet_lm").unwrap();
        assert_eq!(loaded.len(), 1);
        assert!((loaded[0].presence - 0.91).abs() < 1e-6);
        assert!((loaded[0].points[468][0] - 0.42).abs() < 1e-6);
    }
}
