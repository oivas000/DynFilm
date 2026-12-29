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
