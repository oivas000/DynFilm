use std::path::PathBuf;

pub const DEFAULT_LLM_URL: &str = "http://127.0.0.1:8080";
pub const LLM_URL_ENV: &str = "DYNFILM_LLM_URL";
pub const LLM_MODEL_ENV: &str = "DYNFILM_LLM_MODEL";
pub const DATA_DIR_ENV: &str = "DYNFILM_DATA_DIR";

pub const MIN_LIGHTCRAFT_VERSION: (u32, u32, u32) = (0, 24, 0);
pub const MIN_PHOTOCRAFT_VERSION: (u32, u32, u32) = (0, 23, 1);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModelSlot {
    Matting,
    Depth,
    Scene,
    SceneParse,
    BodyParse,
    FaceParse,
    FaceDetect,
    FaceLandmark,
    IrisRefine,
}

impl ModelSlot {
    pub fn label(&self) -> &'static str {
        match self {
            ModelSlot::Matting => "matting",
            ModelSlot::Depth => "depth",
            ModelSlot::Scene => "scene",
            ModelSlot::SceneParse => "scene-parse",
            ModelSlot::BodyParse => "body-parse",
            ModelSlot::FaceParse => "face-parse",
            ModelSlot::FaceDetect => "face-detect",
            ModelSlot::FaceLandmark => "face-landmark",
            ModelSlot::IrisRefine => "iris-refine",
        }
    }
}

#[derive(Debug, Clone)]
pub struct ModelSpec {
    pub id: &'static str,
    pub slot: ModelSlot,
    pub filename: &'static str,
    pub license: &'static str,
    pub input_size: u32,
    pub description: &'static str,
    /// Optional upstream download URL; left blank if manual placement is expected.
    pub download_url: Option<&'static str>,
    /// Expected SHA-256 hex digest when pinned. None means skip exact match until pinned.
    pub sha256: Option<&'static str>,
    pub recommended: bool,
}

pub const MODEL_REGISTRY: &[ModelSpec] = &[
    ModelSpec {
        id: "birefnet-general",
        slot: ModelSlot::Matting,
        filename: "birefnet-general.onnx",
        license: "MIT",
        input_size: 1024,
        description: "BiRefNet general subject matting (hair, dark clothing, complex edges)",
        download_url: Some(
            "https://huggingface.co/onnx-community/BiRefNet-ONNX/resolve/main/onnx/model.onnx",
        ),
        sha256: Some("58f621f00f5d756097615970a88a791584600dcf7c45b18a0a6267535a1ebd3c"),
        recommended: true,
    },
    ModelSpec {
        id: "ben2",
        slot: ModelSlot::Matting,
        filename: "ben2.onnx",
        license: "MIT",
        input_size: 1024,
        description: "BEN2 base subject matting alternative",
        download_url: None,
        sha256: None,
        recommended: false,
    },
    ModelSpec {
        id: "rmbg-2.0",
        slot: ModelSlot::Matting,
        filename: "rmbg-2.0.onnx",
        license: "CC BY-NC 4.0",
        input_size: 1024,
        description: "RMBG-2.0 non-commercial matting alternative",
        download_url: None,
        sha256: None,
        recommended: false,
    },
    ModelSpec {
        id: "depth-anything-v2-small",
        slot: ModelSlot::Depth,
        filename: "depth-anything-v2-small.onnx",
        license: "Apache 2.0",
        input_size: 518,
        description: "Depth Anything V2 Small monocular depth estimator",
        download_url: Some(
            "https://huggingface.co/onnx-community/depth-anything-v2-small/resolve/main/onnx/model.onnx",
        ),
        sha256: Some("afb6a5c28f3b6bf1618c6e43f02073ef9dfdc70e937502d51603e57b0a1df10c"),
        recommended: true,
    },
    ModelSpec {
        id: "depth-anything-3",
        slot: ModelSlot::Depth,
        filename: "depth-anything-3.onnx",
        license: "Check variant",
        input_size: 518,
        description: "Depth Anything 3 monocular depth estimator (optional drop-in)",
        download_url: None,
        sha256: None,
        recommended: false,
    },
    ModelSpec {
        id: "depth-pro",
        slot: ModelSlot::Depth,
        filename: "depth-pro.onnx",
        license: "Apple",
        input_size: 1536,
        description: "Depth Pro metric depth estimator alternative",
        download_url: None,
        sha256: None,
        recommended: false,
    },
    ModelSpec {
        id: "siglip2-base-384",
        slot: ModelSlot::Scene,
        filename: "siglip2-base-384-vision-int8.onnx",
        license: "Apache 2.0",
        input_size: 384,
        description: "SigLIP 2 Base 384 INT8 vision encoder for --auto-scene matching",
        download_url: Some(
            "https://huggingface.co/onnx-community/siglip2-base-patch16-384-ONNX/resolve/main/onnx/vision_model_int8.onnx",
        ),
        sha256: Some("ef04b4da38291ee770a401b6b86786393490b2aeda799c2a979afeb92ee7a6e9"),
        recommended: true,
    },
    ModelSpec {
        id: "siglip2-naflex",
        slot: ModelSlot::Scene,
        filename: "siglip2-naflex.onnx",
        license: "Apache 2.0",
        input_size: 384,
        description: "SigLIP 2 NaFlex image encoder alternative for --auto-scene matching",
        download_url: None,
        sha256: None,
        recommended: false,
    },
    ModelSpec {
        id: "mobileclip2-int8",
        slot: ModelSlot::Scene,
        filename: "mobileclip2-int8.onnx",
        license: "Apple",
        input_size: 256,
        description: "MobileCLIP2 INT8 lightweight scene encoder for batch folders",
        download_url: None,
        sha256: None,
        recommended: false,
    },
    ModelSpec {
        id: "segformer-b5-ade-640",
        slot: ModelSlot::SceneParse,
        filename: "segformer-b5-ade-640.onnx",
        license: "NVIDIA MIT/Non-commercial",
        input_size: 640,
        description: "SegFormer-B5 ADE20K 150-class scene parser (sky, night_sky, water, foliage, buildings, etc.)",
        download_url: Some(
            "https://huggingface.co/Xenova/segformer-b5-finetuned-ade-640-640/resolve/main/onnx/model.onnx",
        ),
        sha256: Some("ea8305f7c32e7d5ccdaa24d97161e4246e027cfef5835c90d0f63454d7fbfb41"),
        recommended: true,
    },
    ModelSpec {
        id: "segformer-b3-ade-512",
        slot: ModelSlot::SceneParse,
        filename: "segformer-b3-ade-512.onnx",
        license: "NVIDIA MIT/Non-commercial",
        input_size: 512,
        description: "SegFormer-B3 ADE20K lighter scene parser alternative",
        download_url: Some(
            "https://huggingface.co/onnx-community/segformer-b3-finetuned-ade-512-512-ONNX/resolve/main/onnx/model.onnx",
        ),
        sha256: None,
        recommended: false,
    },
    ModelSpec {
        id: "birefnet-portrait",
        slot: ModelSlot::Matting,
        filename: "birefnet-portrait.onnx",
        license: "MIT",
        input_size: 1024,
        description: "BiRefNet portrait-specialized subject matting alternative",
        download_url: Some(
            "https://huggingface.co/onnx-community/BiRefNet-portrait-ONNX/resolve/main/onnx/model.onnx",
        ),
        sha256: None,
        recommended: false,
    },
    ModelSpec {
        id: "segformer-b2-clothes",
        slot: ModelSlot::BodyParse,
        filename: "segformer-b2-clothes.onnx",
        license: "MIT",
        input_size: 512,
        description: "SegFormer-B2 full-body clothes/body parser (clothing, dress, pants, arms, legs, face, hair, bag)",
        download_url: Some(
            "https://huggingface.co/Xenova/segformer_b2_clothes/resolve/main/onnx/model.onnx",
        ),
        sha256: Some("12aee5578c95cd43706062d9a37e7359b320c147c92c437681c730a580716ef4"),
        recommended: true,
    },
    ModelSpec {
        id: "face-parsing-b5",
        slot: ModelSlot::FaceParse,
        filename: "face-parsing-b5.onnx",
        license: "MIT / Non-commercial",
        input_size: 512,
        description: "SegFormer-B5 19-class face/part parser (face, skin, eyes, brows, lips, mouth/teeth, hair, clothes)",
        download_url: Some(
            "https://huggingface.co/Xenova/face-parsing/resolve/main/onnx/model.onnx",
        ),
        sha256: Some("6d4e67af60ff78184745ebf74cc15163c0adc27d45cdeba31e3a03d1096fb8c3"),
        recommended: true,
    },
    ModelSpec {
        id: "yunet-2023mar",
        slot: ModelSlot::FaceDetect,
        filename: "yunet-2023mar.onnx",
        license: "MIT",
        input_size: 640,
        description: "YuNet fast multi-face detector with 5 keypoints (228 KB, MIT)",
        download_url: Some(
            "https://huggingface.co/opencv/face_detection_yunet/resolve/main/face_detection_yunet_2023mar.onnx",
        ),
        sha256: Some("8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4"),
        recommended: true,
    },
    ModelSpec {
        id: "face-landmarker-478",
        slot: ModelSlot::FaceLandmark,
        filename: "face-landmarker-478.onnx",
        license: "Apache 2.0",
        input_size: 256,
        description: "MediaPipe 478-point face & iris landmarker (4.7 MB, Apache 2.0)",
        download_url: Some(
            "https://huggingface.co/naklitechie/face-landmarks-onnx/resolve/main/face_landmarks.onnx",
        ),
        sha256: Some("f38c3321ceffbc9e95103480ad38cc3f52e7e1bde2bcee7cd9355d0b9138ac0c"),
        recommended: true,
    },
    ModelSpec {
        id: "iris-landmark-64",
        slot: ModelSlot::IrisRefine,
        filename: "iris-landmark-64.onnx",
        license: "Apache 2.0",
        input_size: 64,
        description: "MediaPipe Stage-2 tight per-eye iris & eyelid refiner (2.6 MB, Apache 2.0; extract from PINTO_model_zoo 049_iris_landmark)",
        download_url: None,
        sha256: Some("e3c8ae73a21415e396688d655d5f1d9e1cb5a01b7ed19962de76c06458bfddcb"),
        recommended: true,
    },
];

#[derive(Debug, Clone)]
pub struct AppConfig {
    pub data_dir: PathBuf,
    pub models_dir: PathBuf,
    pub cache_dir: PathBuf,
    pub llm_url: String,
    pub llm_model: Option<String>,
}

impl AppConfig {
    pub fn load(llm_url_override: Option<&str>, llm_model_override: Option<&str>) -> Self {
        let data_dir = std::env::var_os(DATA_DIR_ENV)
            .map(PathBuf::from)
            .unwrap_or_else(default_data_dir);
        let models_dir = data_dir.join("models");
        let cache_dir = data_dir.join("cache");
        let llm_url = llm_url_override
            .map(str::to_string)
            .or_else(|| std::env::var(LLM_URL_ENV).ok())
            .filter(|s| !s.trim().is_empty())
            .unwrap_or_else(|| DEFAULT_LLM_URL.to_string())
            .trim_end_matches('/')
            .to_string();
        let llm_model = llm_model_override
            .map(str::to_string)
            .or_else(|| std::env::var(LLM_MODEL_ENV).ok())
            .filter(|s| !s.trim().is_empty());

        Self {
            data_dir,
            models_dir,
            cache_dir,
            llm_url,
            llm_model,
        }
    }

    pub fn model_path(&self, spec: &ModelSpec) -> PathBuf {
        self.models_dir.join(spec.filename)
    }

    pub fn find_installed_model(&self, slot: ModelSlot) -> Option<&'static ModelSpec> {
        // Prefer recommended model first, then any other installed model for that slot.
        if let Some(spec) = MODEL_REGISTRY
            .iter()
            .find(|m| m.slot == slot && m.recommended && self.model_path(m).is_file())
        {
            return Some(spec);
        }
        MODEL_REGISTRY
            .iter()
            .find(|m| m.slot == slot && self.model_path(m).is_file())
    }
}

pub fn find_model_spec(id: &str) -> Option<&'static ModelSpec> {
    MODEL_REGISTRY.iter().find(|m| m.id == id)
}

fn default_data_dir() -> PathBuf {
    #[cfg(target_os = "windows")]
    {
        if let Some(local) = std::env::var_os("LOCALAPPDATA") {
            let p = PathBuf::from(local);
            if !p.as_os_str().is_empty() {
                return p.join("dynfilm");
            }
        }
        if let Some(roaming) = std::env::var_os("APPDATA") {
            let p = PathBuf::from(roaming);
            if !p.as_os_str().is_empty() {
                return p.join("dynfilm");
            }
        }
    }
    #[cfg(target_os = "macos")]
    {
        if let Some(home) = std::env::var_os("HOME") {
            return PathBuf::from(home).join("Library/Application Support/dynfilm");
        }
    }
    if let Some(xdg) = std::env::var_os("XDG_DATA_HOME") {
        let p = PathBuf::from(xdg);
        if !p.as_os_str().is_empty() {
            return p.join("dynfilm");
        }
    }
    if let Some(home) = std::env::var_os("HOME") {
        return PathBuf::from(home).join(".local/share/dynfilm");
    }
    PathBuf::from(".dynfilm")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn registry_contains_all_slots() {
        assert!(MODEL_REGISTRY.iter().any(|m| m.slot == ModelSlot::Matting));
        assert!(MODEL_REGISTRY.iter().any(|m| m.slot == ModelSlot::Depth));
        assert!(MODEL_REGISTRY.iter().any(|m| m.slot == ModelSlot::Scene));
        assert!(MODEL_REGISTRY.iter().any(|m| m.slot == ModelSlot::SceneParse));
        assert!(MODEL_REGISTRY.iter().any(|m| m.slot == ModelSlot::BodyParse));
        assert!(MODEL_REGISTRY.iter().any(|m| m.slot == ModelSlot::FaceParse));
    }

    #[test]
    fn config_strips_trailing_slash_from_llm_url() {
        let cfg = AppConfig::load(Some("http://127.0.0.1:8080/"), None);
        assert_eq!(cfg.llm_url, "http://127.0.0.1:8080");
    }
}
