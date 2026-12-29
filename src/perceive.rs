use crate::cache::sha256_file;
use crate::config::{AppConfig, MODEL_REGISTRY, ModelSlot, ModelSpec};
use crate::matte::GrayMap;
use crate::resources::ResourceBudget;
use anyhow::{Context, Result, bail};
use image::RgbImage;
use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::Write;
use std::path::Path;

pub trait MattingModel: Send + Sync {
    fn id(&self) -> &str;
    fn predict_matte(&mut self, img: &RgbImage) -> Result<GrayMap>;
}

pub trait DepthModel: Send + Sync {
    fn id(&self) -> &str;
    fn predict_depth(&mut self, img: &RgbImage) -> Result<GrayMap>;
}

pub trait SceneModel: Send + Sync {
    fn id(&self) -> &str;
    fn embed(&mut self, img: &RgbImage) -> Result<Vec<f32>>;
}

/// Detected face bounding box and 5 keypoints in full-image pixel coordinates.
/// Keypoint order (YuNet): `[right_eye, left_eye, nose, right_mouth, left_mouth]`
/// where `right_eye` is the subject's right eye (viewer's left).
#[derive(Debug, Clone, Copy)]
pub struct DetectedFace {
    pub x0: f32,
    pub y0: f32,
    pub x1: f32,
    pub y1: f32,
    pub score: f32,
    pub kps: [(f32, f32); 5],
}

/// 478-point facial landmark set (including 10 iris landmarks at indices `468..478`)
/// stored in normalized `[0.0, 1.0]` coordinates relative to the full oriented image.
#[derive(Debug, Clone)]
pub struct FaceLandmarkSet {
    pub presence: f32,
    pub points: Vec<[f32; 3]>,
}

/// Multi-face detector returning bounding boxes and 5 alignment keypoints.
pub trait FaceDetectModel: Send + Sync {
    fn id(&self) -> &str;
    fn detect_faces(&mut self, img: &RgbImage) -> Result<Vec<DetectedFace>>;
}

/// 478-point face & iris landmark model run on a roll-aligned square face crop.
pub trait FaceLandmarkModel: Send + Sync {
    fn id(&self) -> &str;
    fn predict_landmarks(
        &mut self,
        img: &RgbImage,
        face: &DetectedFace,
    ) -> Result<FaceLandmarkSet>;
}

/// Stage-2 tight per-eye refiner overwriting the 16 eye-aperture points and 5 iris points
/// inside a [`FaceLandmarkSet`] with high-resolution single-eye predictions.
pub trait IrisRefineModel: Send + Sync {
    fn id(&self) -> &str;
    fn refine_eyes(&mut self, img: &RgbImage, landmarks: &mut FaceLandmarkSet) -> Result<()>;
}

/// Multi-class semantic/part segmentation model returning softmax probabilities grouped by key.
pub trait ParseModel: Send + Sync {
    fn id(&self) -> &str;
    /// Predicts `[0.0, 1.0]` probability maps for each `(group_key, class_ids)` pair,
    /// resized to `img`'s dimensions.
    fn predict_groups(
        &mut self,
        img: &RgbImage,
        groups: &[(&str, &[usize])],
    ) -> Result<BTreeMap<String, GrayMap>>;
}

pub fn load_matting_model(
    cfg: &AppConfig,
    budget: &ResourceBudget,
) -> Result<Option<Box<dyn MattingModel>>> {
    let Some(spec) = cfg.find_installed_model(ModelSlot::Matting) else {
        return Ok(None);
    };
    let path = cfg.model_path(spec);
    build_onnx_matting(spec, &path, budget).map(Some)
}

pub fn load_depth_model(
    cfg: &AppConfig,
    budget: &ResourceBudget,
) -> Result<Option<Box<dyn DepthModel>>> {
    let Some(spec) = cfg.find_installed_model(ModelSlot::Depth) else {
        return Ok(None);
    };
    let path = cfg.model_path(spec);
    build_onnx_depth(spec, &path, budget).map(Some)
}

pub fn load_scene_model(
    cfg: &AppConfig,
    budget: &ResourceBudget,
) -> Result<Option<Box<dyn SceneModel>>> {
    let Some(spec) = cfg.find_installed_model(ModelSlot::Scene) else {
        return Ok(None);
    };
    let path = cfg.model_path(spec);
    build_onnx_scene(spec, &path, budget).map(Some)
}

pub fn load_scene_parse_model(
    cfg: &AppConfig,
    budget: &ResourceBudget,
) -> Result<Option<Box<dyn ParseModel>>> {
    let Some(spec) = cfg.find_installed_model(ModelSlot::SceneParse) else {
        return Ok(None);
    };
    let path = cfg.model_path(spec);
    build_onnx_parse(spec, &path, budget).map(Some)
}

pub fn load_face_detect_model(
    cfg: &AppConfig,
    budget: &ResourceBudget,
) -> Result<Option<Box<dyn FaceDetectModel>>> {
    let Some(spec) = cfg.find_installed_model(ModelSlot::FaceDetect) else {
        return Ok(None);
    };
    let path = cfg.model_path(spec);
    build_onnx_face_detect(spec, &path, budget).map(Some)
}

pub fn load_face_landmark_model(
    cfg: &AppConfig,
    budget: &ResourceBudget,
) -> Result<Option<Box<dyn FaceLandmarkModel>>> {
    let Some(spec) = cfg.find_installed_model(ModelSlot::FaceLandmark) else {
        return Ok(None);
    };
    let path = cfg.model_path(spec);
    build_onnx_face_landmark(spec, &path, budget).map(Some)
}

pub fn load_iris_refine_model(
    cfg: &AppConfig,
    budget: &ResourceBudget,
) -> Result<Option<Box<dyn IrisRefineModel>>> {
    let Some(spec) = cfg.find_installed_model(ModelSlot::IrisRefine) else {
        return Ok(None);
    };
    let path = cfg.model_path(spec);
    build_onnx_iris_refine(spec, &path, budget).map(Some)
}

pub fn load_body_parse_model(
    cfg: &AppConfig,
    budget: &ResourceBudget,
) -> Result<Option<Box<dyn ParseModel>>> {
    let Some(spec) = cfg.find_installed_model(ModelSlot::BodyParse) else {
        return Ok(None);
    };
    let path = cfg.model_path(spec);
    build_onnx_parse(spec, &path, budget).map(Some)
}

pub fn load_face_parse_model(
    cfg: &AppConfig,
    budget: &ResourceBudget,
) -> Result<Option<Box<dyn ParseModel>>> {
    let Some(spec) = cfg.find_installed_model(ModelSlot::FaceParse) else {
        return Ok(None);
    };
    let path = cfg.model_path(spec);
    build_onnx_parse(spec, &path, budget).map(Some)
}

pub fn print_model_status(cfg: &AppConfig) {
    println!("Models directory: {}", cfg.models_dir.display());
    println!("{:<24} {:<9} {:<10} {:<14} {}", "MODEL ID", "SLOT", "STATUS", "LICENSE", "DESCRIPTION");
    for spec in MODEL_REGISTRY {
        let installed = cfg.model_path(spec).is_file();
        let status = if installed { "installed" } else { "missing" };
        println!(
            "{:<24} {:<9} {:<10} {:<14} {}",
            spec.id,
            spec.slot.label(),
            status,
            spec.license,
            spec.description
        );
    }
}

pub fn fetch_model(cfg: &AppConfig, spec: &ModelSpec) -> Result<()> {
    let Some(url) = spec.download_url else {
        bail!(
            "No automatic download URL is configured for `{}`. Place the ONNX file manually at {}",
            spec.id,
            cfg.model_path(spec).display()
        );
    };
    fs::create_dir_all(&cfg.models_dir)
        .with_context(|| format!("failed to create {}", cfg.models_dir.display()))?;
    let dest = cfg.model_path(spec);
    let tmp_path = dest.with_extension("onnx.part");
    println!("Downloading {} -> {}", url, dest.display());

    let mut resp = ureq::get(url)
        .call()
        .with_context(|| format!("failed to download model `{}` from {url}", spec.id))?;
    let mut reader = resp.body_mut().as_reader();
    let mut file = File::create(&tmp_path)
        .with_context(|| format!("failed to create {}", tmp_path.display()))?;
    std::io::copy(&mut reader, &mut file)
        .with_context(|| format!("failed while downloading {}", spec.id))?;
    file.flush()?;
    drop(file);

    let digest = sha256_file(&tmp_path)?;
    if let Some(expected) = spec.sha256
        && !digest.eq_ignore_ascii_case(expected)
    {
        let _ = fs::remove_file(&tmp_path);
        bail!(
            "SHA-256 mismatch for {}: expected {expected}, got {digest}",
            spec.id
        );
    }

    fs::rename(&tmp_path, &dest)
        .with_context(|| format!("failed to move downloaded model to {}", dest.display()))?;
    println!("Installed {} (sha256: {})", spec.id, digest);
    Ok(())
}

pub fn verify_models(cfg: &AppConfig) -> Result<usize> {
    let mut verified = 0usize;
    for spec in MODEL_REGISTRY {
        let path = cfg.model_path(spec);
        if !path.is_file() {
            continue;
        }
        let digest = sha256_file(&path)?;
        match spec.sha256 {
            Some(expected) if digest.eq_ignore_ascii_case(expected) => {
                println!("[OK]   {} ({})", spec.id, digest);
            }
            Some(expected) => {
                bail!(
                    "SHA-256 mismatch for {}: expected {expected}, got {digest}",
                    spec.id
                );
            }
            None => {
                println!("[HASH] {} ({}) — checksum not pinned in registry", spec.id, digest);
            }
        }
        verified += 1;
    }
    if verified == 0 {
        println!("No models installed in {}", cfg.models_dir.display());
    }
    Ok(verified)
}

#[cfg(feature = "onnx")]
mod onnx_impl {
    use super::*;
    use crate::analyze::downscale_rgb;
    use ort::environment::Environment;
    use ort::ep;
    use ort::session::{Session, builder::GraphOptimizationLevel};
    use ort::value::Tensor;
    use std::sync::OnceLock;

    static ORT_ENV: OnceLock<Environment> = OnceLock::new();

    fn ort_env() -> Result<&'static Environment> {
        if let Some(env) = ORT_ENV.get() {
            return Ok(env);
        }
        let env = ort::init()
            .with_name("dynfilm")
            .build()
            .map_err(|e| anyhow::anyhow!("failed to initialize ONNX Runtime environment: {e}"))?;
        let _ = ORT_ENV.set(env);
        Ok(ORT_ENV.get().expect("ORT_ENV initialized"))
    }

    fn build_session(path: &Path, budget: &ResourceBudget) -> Result<Session> {
        let env = ort_env()?;
        let cpu_ep = ep::CPU::default()
            .with_arena_allocator(budget.use_ort_arena)
            .build();
        Session::builder(env)
            .map_err(|e| anyhow::anyhow!("failed to create ONNX session builder: {e}"))?
            .with_optimization_level(GraphOptimizationLevel::Level3)
            .map_err(|e| anyhow::anyhow!("failed to set ONNX optimization level: {e}"))?
            .with_intra_threads(budget.ort_threads)
            .map_err(|e| anyhow::anyhow!("failed to set ONNX intra threads: {e}"))?
            .with_memory_pattern(budget.use_memory_pattern)
            .map_err(|e| anyhow::anyhow!("failed to configure ONNX memory pattern: {e}"))?
            .with_execution_providers([cpu_ep])
            .map_err(|e| anyhow::anyhow!("failed to configure ONNX CPU provider: {e}"))?
            .commit_from_file(path)
            .map_err(|e| anyhow::anyhow!("failed to load ONNX model {}: {e}", path.display()))
    }

    pub struct OnnxGrayRunner {
        id: String,
        input_size: u32,
        sigmoid: bool,
        normalize_minmax: bool,
        invert_output: bool,
        session: Session,
    }

    impl OnnxGrayRunner {
        pub fn open(
            spec: &ModelSpec,
            path: &Path,
            sigmoid: bool,
            normalize_minmax: bool,
            invert_output: bool,
            budget: &ResourceBudget,
        ) -> Result<Self> {
            let session = build_session(path, budget)?;
            Ok(Self {
                id: spec.id.to_string(),
                input_size: spec.input_size,
                sigmoid,
                normalize_minmax,
                invert_output,
                session,
            })
        }

        fn run_gray(&mut self, img: &RgbImage) -> Result<GrayMap> {
            let (orig_w, orig_h) = img.dimensions();
            let s = self.input_size;
            let resized = image::imageops::resize(
                img,
                s,
                s,
                image::imageops::FilterType::Triangle,
            );
            let input_data = imagenet_nchw(&resized);
            let input_tensor = Tensor::from_array(([1usize, 3, s as usize, s as usize], input_data))
                .map_err(|e| anyhow::anyhow!("failed to create ONNX input tensor: {e}"))?;
            let outputs = self
                .session
                .run(ort::inputs![input_tensor])
                .map_err(|e| anyhow::anyhow!("ONNX inference failed: {e}"))?;
            let (shape, raw) = outputs[0]
                .try_extract_tensor::<f32>()
                .map_err(|e| anyhow::anyhow!("ONNX output is not float32 tensor: {e}"))?;

            let dims: Vec<usize> = shape.iter().map(|&d| d as usize).collect();
            let (out_h, out_w) = match dims.as_slice() {
                [_, _, h, w] => (*h, *w),
                [_, h, w] => (*h, *w),
                [h, w] => (*h, *w),
                _ => bail!("unexpected ONNX output shape: {dims:?}"),
            };
            let plane_len = out_h * out_w;
            if raw.len() < plane_len {
                bail!("ONNX output buffer shorter than spatial dimensions");
            }
            let mut vals: Vec<f32> = raw[..plane_len]
                .iter()
                .map(|&v| {
                    if self.sigmoid {
                        1.0 / (1.0 + (-v).exp())
                    } else {
                        v
                    }
                })
                .collect();
            if self.normalize_minmax {
                let mut min_v = f32::INFINITY;
                let mut max_v = f32::NEG_INFINITY;
                for &v in &vals {
                    if v.is_finite() {
                        min_v = min_v.min(v);
                        max_v = max_v.max(v);
                    }
                }
                let span = (max_v - min_v).max(1e-6);
                for v in &mut vals {
                    *v = ((*v - min_v) / span).clamp(0.0, 1.0);
                }
            } else {
                for v in &mut vals {
                    *v = v.clamp(0.0, 1.0);
                }
            }

            if self.invert_output {
                for v in &mut vals {
                    *v = 1.0 - *v;
                }
            }

            let map = GrayMap::new(out_w as u32, out_h as u32, vals);
            Ok(map.resize_bilinear(orig_w, orig_h))
        }
    }

    impl MattingModel for OnnxGrayRunner {
        fn id(&self) -> &str {
            &self.id
        }

        fn predict_matte(&mut self, img: &RgbImage) -> Result<GrayMap> {
            self.run_gray(img)
        }
    }

    impl DepthModel for OnnxGrayRunner {
        fn id(&self) -> &str {
            &self.id
        }

        fn predict_depth(&mut self, img: &RgbImage) -> Result<GrayMap> {
            self.run_gray(img)
        }
    }

    pub struct OnnxSceneRunner {
        id: String,
        input_size: u32,
        session: Session,
    }

    impl OnnxSceneRunner {
        pub fn open(spec: &ModelSpec, path: &Path, budget: &ResourceBudget) -> Result<Self> {
            let session = build_session(path, budget)?;
            Ok(Self {
                id: spec.id.to_string(),
                input_size: spec.input_size,
                session,
            })
        }
    }

    impl SceneModel for OnnxSceneRunner {
        fn id(&self) -> &str {
            &self.id
        }

        fn embed(&mut self, img: &RgbImage) -> Result<Vec<f32>> {
            let s = self.input_size;
            let pre = downscale_rgb(img, s);
            let resized = image::imageops::resize(&pre, s, s, image::imageops::FilterType::Triangle);
            let input_data = imagenet_nchw(&resized);
            let input_tensor = Tensor::from_array(([1usize, 3, s as usize, s as usize], input_data))
                .map_err(|e| anyhow::anyhow!("failed to create ONNX scene input tensor: {e}"))?;
            let outputs = self
                .session
                .run(ort::inputs![input_tensor])
                .map_err(|e| anyhow::anyhow!("ONNX scene inference failed: {e}"))?;
            let (_, raw) = outputs[0]
                .try_extract_tensor::<f32>()
                .map_err(|e| anyhow::anyhow!("ONNX scene output is not float32: {e}"))?;
            let mut emb: Vec<f32> = raw.to_vec();
            let norm = emb.iter().map(|v| v * v).sum::<f32>().sqrt().max(1e-8);
            for v in &mut emb {
                *v /= norm;
            }
            Ok(emb)
        }
    }

    pub struct OnnxParseRunner {
        id: String,
        input_size: u32,
        session: Session,
    }

    impl OnnxParseRunner {
        pub fn open(spec: &ModelSpec, path: &Path, budget: &ResourceBudget) -> Result<Self> {
            let session = build_session(path, budget)?;
            Ok(Self {
                id: spec.id.to_string(),
                input_size: spec.input_size,
                session,
            })
        }
    }

    impl ParseModel for OnnxParseRunner {
        fn id(&self) -> &str {
            &self.id
        }

        fn predict_groups(
            &mut self,
            img: &RgbImage,
            groups: &[(&str, &[usize])],
        ) -> Result<BTreeMap<String, GrayMap>> {
            let (orig_w, orig_h) = img.dimensions();
            let s = self.input_size;
            let resized = image::imageops::resize(img, s, s, image::imageops::FilterType::Triangle);
            let input_data = imagenet_nchw(&resized);
            let input_tensor = Tensor::from_array(([1usize, 3, s as usize, s as usize], input_data))
                .map_err(|e| anyhow::anyhow!("failed to create ONNX parse input tensor: {e}"))?;
            let outputs = self
                .session
                .run(ort::inputs![input_tensor])
                .map_err(|e| anyhow::anyhow!("ONNX parse inference failed: {e}"))?;
            let (shape, raw) = outputs[0]
                .try_extract_tensor::<f32>()
                .map_err(|e| anyhow::anyhow!("ONNX parse output is not float32 tensor: {e}"))?;

            let dims: Vec<usize> = shape.iter().map(|&d| d as usize).collect();
            let (classes, out_h, out_w) = match dims.as_slice() {
                [_, c, h, w] => (*c, *h, *w),
                _ => bail!("unexpected ONNX parse logits shape: {dims:?}"),
            };
            let plane = out_h * out_w;
            if raw.len() < classes * plane {
                bail!("ONNX parse output buffer shorter than logits dimensions");
            }

            // Compute softmax per spatial pixel and accumulate requested class groups.
            let mut group_bufs: Vec<Vec<f32>> =
                groups.iter().map(|_| vec![0.0f32; plane]).collect();
            let mut exps = vec![0.0f32; classes];
            for p in 0..plane {
                let mut max_v = f32::NEG_INFINITY;
                for c in 0..classes {
                    let v = raw[c * plane + p];
                    if v > max_v {
                        max_v = v;
                    }
                }
                let mut sum = 0.0f32;
                for c in 0..classes {
                    let e = (raw[c * plane + p] - max_v).exp();
                    exps[c] = e;
                    sum += e;
                }
                let inv = if sum > 1e-8 { 1.0 / sum } else { 0.0 };
                for (gi, &(_, class_ids)) in groups.iter().enumerate() {
                    let mut acc = 0.0f32;
                    for &cid in class_ids {
                        if cid < classes {
                            acc += exps[cid] * inv;
                        }
                    }
                    group_bufs[gi][p] = acc.clamp(0.0, 1.0);
                }
            }

            let mut out = BTreeMap::new();
            for ((key, _), buf) in groups.iter().zip(group_bufs.into_iter()) {
                let map = GrayMap::new(out_w as u32, out_h as u32, buf);
                out.insert((*key).to_string(), map.resize_bilinear(orig_w, orig_h));
            }
            Ok(out)
        }
    }

    pub struct OnnxFaceDetectRunner {
        id: String,
        input_size: u32,
        session: Session,
    }

    impl OnnxFaceDetectRunner {
        pub fn open(spec: &ModelSpec, path: &Path, budget: &ResourceBudget) -> Result<Self> {
            let session = build_session(path, budget)?;
            Ok(Self {
                id: spec.id.to_string(),
                input_size: spec.input_size,
                session,
            })
        }
    }

    impl FaceDetectModel for OnnxFaceDetectRunner {
        fn id(&self) -> &str {
            &self.id
        }

        fn detect_faces(&mut self, img: &RgbImage) -> Result<Vec<DetectedFace>> {
            let (orig_w, orig_h) = (img.width() as f32, img.height() as f32);
            let s = self.input_size as usize;
            let scale = s as f32 / orig_w.max(orig_h).max(1.0);
            let new_w = ((orig_w * scale).round() as usize).clamp(1, s);
            let new_h = ((orig_h * scale).round() as usize).clamp(1, s);
            let resized = image::imageops::resize(
                img,
                new_w as u32,
                new_h as u32,
                image::imageops::FilterType::Triangle,
            );
            // OpenCV YuNet expects NCHW BGR in [0.0, 255.0], zero-padded on bottom/right.
            let plane = s * s;
            let mut input_data = vec![0.0f32; 3 * plane];
            for y in 0..new_h {
                for x in 0..new_w {
                    let px = resized.get_pixel(x as u32, y as u32);
                    let idx = y * s + x;
                    input_data[idx] = px[2] as f32;
                    input_data[plane + idx] = px[1] as f32;
                    input_data[2 * plane + idx] = px[0] as f32;
                }
            }

            let input_tensor = Tensor::from_array(([1usize, 3, s, s], input_data))
                .map_err(|e| anyhow::anyhow!("failed to create YuNet input tensor: {e}"))?;
            let outputs = self
                .session
                .run(ort::inputs![input_tensor])
                .map_err(|e| anyhow::anyhow!("YuNet inference failed: {e}"))?;

            let score_thresh = 0.55f32;
            let mut cands: Vec<DetectedFace> = Vec::new();
            for stride in [8usize, 16, 32] {
                let cols = s / stride;
                let rows = s / stride;
                let n = cols * rows;
                let Some(cls_v) = outputs.get(&format!("cls_{stride}")) else {
                    continue;
                };
                let Some(obj_v) = outputs.get(&format!("obj_{stride}")) else {
                    continue;
                };
                let Some(bbox_v) = outputs.get(&format!("bbox_{stride}")) else {
                    continue;
                };
                let Some(kps_v) = outputs.get(&format!("kps_{stride}")) else {
                    continue;
                };
                let (_, cls) = cls_v
                    .try_extract_tensor::<f32>()
                    .map_err(|e| anyhow::anyhow!("YuNet cls_{stride} extract failed: {e}"))?;
                let (_, obj) = obj_v
                    .try_extract_tensor::<f32>()
                    .map_err(|e| anyhow::anyhow!("YuNet obj_{stride} extract failed: {e}"))?;
                let (_, bbox) = bbox_v
                    .try_extract_tensor::<f32>()
                    .map_err(|e| anyhow::anyhow!("YuNet bbox_{stride} extract failed: {e}"))?;
                let (_, kps) = kps_v
                    .try_extract_tensor::<f32>()
                    .map_err(|e| anyhow::anyhow!("YuNet kps_{stride} extract failed: {e}"))?;
                if cls.len() < n || obj.len() < n || bbox.len() < n * 4 || kps.len() < n * 10 {
                    continue;
                }
                let st = stride as f32;
                let inv_scale = 1.0 / scale.max(1e-6);
                for row in 0..rows {
                    for col in 0..cols {
                        let i = row * cols + col;
                        let score = (cls[i].clamp(0.0, 1.0) * obj[i].clamp(0.0, 1.0)).sqrt();
                        if score < score_thresh {
                            continue;
                        }
                        let cx = (col as f32 + bbox[i * 4]) * st;
                        let cy = (row as f32 + bbox[i * 4 + 1]) * st;
                        let bw = bbox[i * 4 + 2].clamp(-10.0, 10.0).exp() * st;
                        let bh = bbox[i * 4 + 3].clamp(-10.0, 10.0).exp() * st;
                        let x0 = ((cx - bw * 0.5) * inv_scale).clamp(0.0, orig_w);
                        let y0 = ((cy - bh * 0.5) * inv_scale).clamp(0.0, orig_h);
                        let x1 = ((cx + bw * 0.5) * inv_scale).clamp(0.0, orig_w);
                        let y1 = ((cy + bh * 0.5) * inv_scale).clamp(0.0, orig_h);
                        if x1 - x0 < 8.0 || y1 - y0 < 8.0 {
                            continue;
                        }
                        let mut pts = [(0.0f32, 0.0f32); 5];
                        for k in 0..5 {
                            pts[k] = (
                                ((col as f32 + kps[i * 10 + k * 2]) * st * inv_scale)
                                    .clamp(0.0, orig_w),
                                ((row as f32 + kps[i * 10 + k * 2 + 1]) * st * inv_scale)
                                    .clamp(0.0, orig_h),
                            );
                        }
                        cands.push(DetectedFace {
                            x0,
                            y0,
                            x1,
                            y1,
                            score,
                            kps: pts,
                        });
                    }
                }
            }

            // Greedy NMS sorted by descending confidence, then return largest faces first.
            cands.sort_by(|a, b| b.score.total_cmp(&a.score));
            let mut kept: Vec<DetectedFace> = Vec::new();
            for c in cands {
                let overlaps = kept.iter().any(|k| face_iou(&c, k) > 0.30);
                if !overlaps {
                    kept.push(c);
                    if kept.len() >= 16 {
                        break;
                    }
                }
            }
            kept.sort_by(|a, b| {
                let area_a = (a.x1 - a.x0) * (a.y1 - a.y0);
                let area_b = (b.x1 - b.x0) * (b.y1 - b.y0);
                area_b.total_cmp(&area_a)
            });
            Ok(kept)
        }
    }

    fn face_iou(a: &DetectedFace, b: &DetectedFace) -> f32 {
        let ix0 = a.x0.max(b.x0);
        let iy0 = a.y0.max(b.y0);
        let ix1 = a.x1.min(b.x1);
        let iy1 = a.y1.min(b.y1);
        let iw = (ix1 - ix0).max(0.0);
        let ih = (iy1 - iy0).max(0.0);
        let inter = iw * ih;
        let area_a = (a.x1 - a.x0).max(0.0) * (a.y1 - a.y0).max(0.0);
        let area_b = (b.x1 - b.x0).max(0.0) * (b.y1 - b.y0).max(0.0);
        inter / (area_a + area_b - inter).max(1e-6)
    }

    pub struct OnnxFaceLandmarkRunner {
        id: String,
        input_size: u32,
        session: Session,
    }

    impl OnnxFaceLandmarkRunner {
        pub fn open(spec: &ModelSpec, path: &Path, budget: &ResourceBudget) -> Result<Self> {
            let session = build_session(path, budget)?;
            Ok(Self {
                id: spec.id.to_string(),
                input_size: spec.input_size,
                session,
            })
        }
    }

    impl FaceLandmarkModel for OnnxFaceLandmarkRunner {
        fn id(&self) -> &str {
            &self.id
        }

        fn predict_landmarks(
            &mut self,
            img: &RgbImage,
            face: &DetectedFace,
        ) -> Result<FaceLandmarkSet> {
            let (orig_w, orig_h) = (img.width() as f32, img.height() as f32);
            let s = self.input_size as usize;
            let sf = s as f32;

            // Compute roll angle from YuNet eye keypoints so tilted heads are aligned upright.
            let dx_eye = face.kps[1].0 - face.kps[0].0;
            let dy_eye = face.kps[1].1 - face.kps[0].1;
            let eye_dist = (dx_eye * dx_eye + dy_eye * dy_eye).sqrt();
            let roll = if eye_dist > 4.0 {
                dy_eye.atan2(dx_eye)
            } else {
                0.0
            };
            let cos_r = roll.cos();
            let sin_r = roll.sin();

            let cx = 0.5 * (face.x0 + face.x1);
            let cy = 0.5 * (face.y0 + face.y1);
            let bw = (face.x1 - face.x0).max(1.0);
            let bh = (face.y1 - face.y0).max(1.0);
            // Generous square crop keeps chin, brows, and side-profile landmarks inside frame.
            let side = (bw.max(bh) * 1.55).max(32.0);
            let half = side * 0.5;
            let inv_s = side / sf;

            // Sample rotated NHWC RGB [0.0, 1.0] patch with bilinear interpolation.
            let mut input_data = vec![0.0f32; s * s * 3];
            let max_x = (img.width().saturating_sub(1)) as f32;
            let max_y = (img.height().saturating_sub(1)) as f32;
            for py in 0..s {
                let ly = (py as f32 + 0.5) * inv_s - half;
                for px in 0..s {
                    let lx = (px as f32 + 0.5) * inv_s - half;
                    let sx = cx + lx * cos_r - ly * sin_r;
                    let sy = cy + lx * sin_r + ly * cos_r;
                    let sx_c = sx.clamp(0.0, max_x);
                    let sy_c = sy.clamp(0.0, max_y);
                    let x0 = sx_c.floor() as u32;
                    let y0 = sy_c.floor() as u32;
                    let x1 = (x0 + 1).min(img.width().saturating_sub(1));
                    let y1 = (y0 + 1).min(img.height().saturating_sub(1));
                    let fx = sx_c - x0 as f32;
                    let fy = sy_c - y0 as f32;
                    let p00 = img.get_pixel(x0, y0);
                    let p10 = img.get_pixel(x1, y0);
                    let p01 = img.get_pixel(x0, y1);
                    let p11 = img.get_pixel(x1, y1);
                    let off = (py * s + px) * 3;
                    for c in 0..3 {
                        let v0 = p00[c] as f32 * (1.0 - fx) + p10[c] as f32 * fx;
                        let v1 = p01[c] as f32 * (1.0 - fx) + p11[c] as f32 * fx;
                        input_data[off + c] = (v0 * (1.0 - fy) + v1 * fy) / 255.0;
                    }
                }
            }

            let input_tensor = Tensor::from_array(([1usize, s, s, 3], input_data))
                .map_err(|e| anyhow::anyhow!("failed to create FaceLandmarker input: {e}"))?;
            let outputs = self
                .session
                .run(ort::inputs![input_tensor])
                .map_err(|e| anyhow::anyhow!("FaceLandmarker inference failed: {e}"))?;

            let (_, raw_lm) = outputs[0]
                .try_extract_tensor::<f32>()
                .map_err(|e| anyhow::anyhow!("FaceLandmarker landmarks extract failed: {e}"))?;
            if raw_lm.len() < 478 * 3 {
                bail!("unexpected FaceLandmarker output length: {}", raw_lm.len());
            }
            let presence = if let Some(pres_v) = outputs.get("Identity_1") {
                if let Ok((_, raw_p)) = pres_v.try_extract_tensor::<f32>() {
                    let v = raw_p.first().copied().unwrap_or(0.0);
                    1.0 / (1.0 + (-v).exp())
                } else {
                    0.0
                }
            } else {
                0.0
            };

            // Auto-detect pixel ([0, 256]) vs normalized ([0, 1]) coordinates.
            let mut max_xy = 0.0f32;
            for i in 0..478 {
                max_xy = max_xy.max(raw_lm[i * 3].abs()).max(raw_lm[i * 3 + 1].abs());
            }
            let coord_scale = if max_xy > 2.0 { 1.0 / sf } else { 1.0 };

            let mut points = Vec::with_capacity(478);
            let inv_w = 1.0 / orig_w.max(1.0);
            let inv_h = 1.0 / orig_h.max(1.0);
            for i in 0..478 {
                let lx = (raw_lm[i * 3] * coord_scale - 0.5) * side;
                let ly = (raw_lm[i * 3 + 1] * coord_scale - 0.5) * side;
                let lz = raw_lm[i * 3 + 2] * coord_scale * side;
                let ox = cx + lx * cos_r - ly * sin_r;
                let oy = cy + lx * sin_r + ly * cos_r;
                points.push([
                    (ox * inv_w).clamp(0.0, 1.0),
                    (oy * inv_h).clamp(0.0, 1.0),
                    lz * inv_w,
                ]);
            }
            Ok(FaceLandmarkSet { presence, points })
        }
    }

    pub struct OnnxIrisRefineRunner {
        id: String,
        input_size: u32,
        session: Session,
    }

    impl OnnxIrisRefineRunner {
        pub fn open(spec: &ModelSpec, path: &Path, budget: &ResourceBudget) -> Result<Self> {
            let session = build_session(path, budget)?;
            Ok(Self {
                id: spec.id.to_string(),
                input_size: spec.input_size,
                session,
            })
        }
    }

    impl IrisRefineModel for OnnxIrisRefineRunner {
        fn id(&self) -> &str {
            &self.id
        }

        fn refine_eyes(&mut self, img: &RgbImage, landmarks: &mut FaceLandmarkSet) -> Result<()> {
            if landmarks.points.len() < 478 {
                return Ok(());
            }
            const EYE_RIGHT: &[usize] = &[
                33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246,
            ];
            const EYE_LEFT: &[usize] = &[
                362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398,
            ];
            const IRIS_RIGHT: [usize; 5] = [468, 469, 470, 471, 472];
            const IRIS_LEFT: [usize; 5] = [473, 474, 475, 476, 477];
            // Closed CCW contour order verified on iris_landmark_64 outputs:
            // pts 0..=8 = lower lid left->right; pts 9..=15 = upper lid left->right.
            const EYE_LOOP: [usize; 16] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 15, 14, 13, 12, 11, 10, 9];

            let (w, h) = (img.width() as f32, img.height() as f32);
            let s = self.input_size as usize;
            let sf = s as f32;
            let plane = s * s;
            let max_x = (img.width().saturating_sub(1)) as f32;
            let max_y = (img.height().saturating_sub(1)) as f32;

            for (contour, iris_ids, (c_left, c_right), flip_x) in [
                (EYE_RIGHT, IRIS_RIGHT, (33usize, 133usize), false),
                (EYE_LEFT, IRIS_LEFT, (362usize, 263usize), true),
            ] {
                let p_l = landmarks.points[c_left];
                let p_r = landmarks.points[c_right];
                let dx = (p_r[0] - p_l[0]) * w;
                let dy = (p_r[1] - p_l[1]) * h;
                let corner_dist = (dx * dx + dy * dy).sqrt();
                if corner_dist < 6.0 {
                    continue;
                }
                let roll = dy.atan2(dx);
                let cos_r = roll.cos();
                let sin_r = roll.sin();
                let mut cx = 0.0f32;
                let mut cy = 0.0f32;
                for &idx in contour {
                    cx += landmarks.points[idx][0] * w;
                    cy += landmarks.points[idx][1] * h;
                }
                cx /= contour.len() as f32;
                cy /= contour.len() as f32;
                let side = (corner_dist * 2.0).max(16.0);

                // Sample roll-aligned NCHW RGB [0.0, 1.0] single-eye crop.
                let mut input_data = vec![0.0f32; 3 * plane];
                for py in 0..s {
                    let ly = ((py as f32 + 0.5) / sf - 0.5) * side;
                    for px in 0..s {
                        let u = (px as f32 + 0.5) / sf;
                        let uf = if flip_x { 1.0 - u } else { u };
                        let lx = (uf - 0.5) * side;
                        let sx = (cx + lx * cos_r - ly * sin_r).clamp(0.0, max_x);
                        let sy = (cy + lx * sin_r + ly * cos_r).clamp(0.0, max_y);
                        let x0 = sx.floor() as u32;
                        let y0 = sy.floor() as u32;
                        let x1 = (x0 + 1).min(img.width().saturating_sub(1));
                        let y1 = (y0 + 1).min(img.height().saturating_sub(1));
                        let fx = sx - x0 as f32;
                        let fy = sy - y0 as f32;
                        let p00 = img.get_pixel(x0, y0);
                        let p10 = img.get_pixel(x1, y0);
                        let p01 = img.get_pixel(x0, y1);
                        let p11 = img.get_pixel(x1, y1);
                        let off = py * s + px;
                        for c in 0..3 {
                            let v0 = p00[c] as f32 * (1.0 - fx) + p10[c] as f32 * fx;
                            let v1 = p01[c] as f32 * (1.0 - fx) + p11[c] as f32 * fx;
                            input_data[c * plane + off] = (v0 * (1.0 - fy) + v1 * fy) / 255.0;
                        }
                    }
                }

                let tensor = Tensor::from_array(([1usize, 3, s, s], input_data))
                    .map_err(|e| anyhow::anyhow!("failed to create iris refiner input: {e}"))?;
                let outputs = self
                    .session
                    .run(ort::inputs![tensor])
                    .map_err(|e| anyhow::anyhow!("iris refiner inference failed: {e}"))?;
                let Some(eye_v) = outputs.get("output_eyes_contours_and_brows") else {
                    continue;
                };
                let Some(iris_v) = outputs.get("output_iris") else {
                    continue;
                };
                let (_, eye_raw) = eye_v
                    .try_extract_tensor::<f32>()
                    .map_err(|e| anyhow::anyhow!("iris refiner eye contour extract failed: {e}"))?;
                let (_, iris_raw) = iris_v
                    .try_extract_tensor::<f32>()
                    .map_err(|e| anyhow::anyhow!("iris refiner iris extract failed: {e}"))?;
                if eye_raw.len() < 16 * 3 || iris_raw.len() < 5 * 3 {
                    continue;
                }

                let map_back = |mx: f32, my: f32| -> [f32; 3] {
                    let u = mx / sf;
                    let uf = if flip_x { 1.0 - u } else { u };
                    let lx = (uf - 0.5) * side;
                    let ly = (my / sf - 0.5) * side;
                    let ox = cx + lx * cos_r - ly * sin_r;
                    let oy = cy + lx * sin_r + ly * cos_r;
                    [(ox / w).clamp(0.0, 1.0), (oy / h).clamp(0.0, 1.0), 0.0]
                };

                for (slot_i, &src_i) in EYE_LOOP.iter().enumerate() {
                    let mx = eye_raw[src_i * 3];
                    let my = eye_raw[src_i * 3 + 1];
                    landmarks.points[contour[slot_i]] = map_back(mx, my);
                }
                for k in 0..5 {
                    let mx = iris_raw[k * 3];
                    let my = iris_raw[k * 3 + 1];
                    landmarks.points[iris_ids[k]] = map_back(mx, my);
                }
            }
            Ok(())
        }
    }

    fn imagenet_nchw(img: &RgbImage) -> Vec<f32> {
        let (w, h) = (img.width() as usize, img.height() as usize);
        let plane = w * h;
        let mean = [0.485f32, 0.456, 0.406];
        let std = [0.229f32, 0.224, 0.225];
        let mut out = vec![0.0f32; 3 * plane];
        for (i, px) in img.pixels().enumerate() {
            out[i] = (px[0] as f32 / 255.0 - mean[0]) / std[0];
            out[plane + i] = (px[1] as f32 / 255.0 - mean[1]) / std[1];
            out[2 * plane + i] = (px[2] as f32 / 255.0 - mean[2]) / std[2];
        }
        out
    }
}

#[cfg(feature = "onnx")]
fn build_onnx_matting(
    spec: &ModelSpec,
    path: &Path,
    budget: &ResourceBudget,
) -> Result<Box<dyn MattingModel>> {
    Ok(Box::new(onnx_impl::OnnxGrayRunner::open(
        spec, path, true, true, false, budget,
    )?))
}

#[cfg(feature = "onnx")]
fn build_onnx_depth(
    spec: &ModelSpec,
    path: &Path,
    budget: &ResourceBudget,
) -> Result<Box<dyn DepthModel>> {
    // Depth Anything V2 / DA3 output disparity (near = high); invert so 0.0 = near, 1.0 = far.
    let invert = spec.id.starts_with("depth-anything");
    Ok(Box::new(onnx_impl::OnnxGrayRunner::open(
        spec, path, false, true, invert, budget,
    )?))
}

#[cfg(feature = "onnx")]
fn build_onnx_scene(
    spec: &ModelSpec,
    path: &Path,
    budget: &ResourceBudget,
) -> Result<Box<dyn SceneModel>> {
    Ok(Box::new(onnx_impl::OnnxSceneRunner::open(
        spec, path, budget,
    )?))
}

#[cfg(feature = "onnx")]
fn build_onnx_face_detect(
    spec: &ModelSpec,
    path: &Path,
    budget: &ResourceBudget,
) -> Result<Box<dyn FaceDetectModel>> {
    Ok(Box::new(onnx_impl::OnnxFaceDetectRunner::open(
        spec, path, budget,
    )?))
}

#[cfg(feature = "onnx")]
fn build_onnx_face_landmark(
    spec: &ModelSpec,
    path: &Path,
    budget: &ResourceBudget,
) -> Result<Box<dyn FaceLandmarkModel>> {
    Ok(Box::new(onnx_impl::OnnxFaceLandmarkRunner::open(
        spec, path, budget,
    )?))
}

#[cfg(feature = "onnx")]
fn build_onnx_iris_refine(
    spec: &ModelSpec,
    path: &Path,
    budget: &ResourceBudget,
) -> Result<Box<dyn IrisRefineModel>> {
    Ok(Box::new(onnx_impl::OnnxIrisRefineRunner::open(
        spec, path, budget,
    )?))
}

#[cfg(feature = "onnx")]
fn build_onnx_parse(
    spec: &ModelSpec,
    path: &Path,
    budget: &ResourceBudget,
) -> Result<Box<dyn ParseModel>> {
    Ok(Box::new(onnx_impl::OnnxParseRunner::open(
        spec, path, budget,
    )?))
}

#[cfg(not(feature = "onnx"))]
fn build_onnx_matting(
    spec: &ModelSpec,
    _path: &Path,
    _budget: &ResourceBudget,
) -> Result<Box<dyn MattingModel>> {
    bail!(
        "Model `{}` is present, but `dynfilm` was compiled without the `onnx` feature.",
        spec.id
    )
}

#[cfg(not(feature = "onnx"))]
fn build_onnx_depth(
    spec: &ModelSpec,
    _path: &Path,
    _budget: &ResourceBudget,
) -> Result<Box<dyn DepthModel>> {
    bail!(
        "Model `{}` is present, but `dynfilm` was compiled without the `onnx` feature.",
        spec.id
    )
}

#[cfg(not(feature = "onnx"))]
fn build_onnx_scene(
    spec: &ModelSpec,
    _path: &Path,
    _budget: &ResourceBudget,
) -> Result<Box<dyn SceneModel>> {
    bail!(
        "Model `{}` is present, but `dynfilm` was compiled without the `onnx` feature.",
        spec.id
    )
}

#[cfg(not(feature = "onnx"))]
fn build_onnx_face_detect(
    spec: &ModelSpec,
    _path: &Path,
    _budget: &ResourceBudget,
) -> Result<Box<dyn FaceDetectModel>> {
    bail!(
        "Model `{}` is present, but `dynfilm` was compiled without the `onnx` feature.",
        spec.id
    )
}

#[cfg(not(feature = "onnx"))]
fn build_onnx_face_landmark(
    spec: &ModelSpec,
    _path: &Path,
    _budget: &ResourceBudget,
) -> Result<Box<dyn FaceLandmarkModel>> {
    bail!(
        "Model `{}` is present, but `dynfilm` was compiled without the `onnx` feature.",
        spec.id
    )
}

#[cfg(not(feature = "onnx"))]
fn build_onnx_iris_refine(
    spec: &ModelSpec,
    _path: &Path,
    _budget: &ResourceBudget,
) -> Result<Box<dyn IrisRefineModel>> {
    bail!(
        "Model `{}` is present, but `dynfilm` was compiled without the `onnx` feature.",
        spec.id
    )
}

#[cfg(not(feature = "onnx"))]
fn build_onnx_parse(
    spec: &ModelSpec,
    _path: &Path,
    _budget: &ResourceBudget,
) -> Result<Box<dyn ParseModel>> {
    bail!(
        "Model `{}` is present, but `dynfilm` was compiled without the `onnx` feature.",
        spec.id
    )
}
