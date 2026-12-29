use anyhow::{Context, Result, bail};
use clap::{Parser, Subcommand};
use dynfilm::analyze::{SceneStats, analyze_image, downscale_rgb, load_oriented_rgb};
use dynfilm::backends::RenderBackend;
use dynfilm::backends::artcraft::ArtCraftBackend;
use dynfilm::backends::native::{grade_image_in_memory, lens_blur_in_memory};
use dynfilm::cache::{DiskCache, sha256_file};
use dynfilm::composite::{F32Image, accumulate_depth_band, composite_subject_over_bg, premultiply_fg};
use dynfilm::config::{AppConfig, ModelSlot, find_model_spec};
use dynfilm::designer::{
    design_from_image_stats, design_from_keywords, design_with_llm, load_recipe_dir,
    refine_with_llm, select_auto_recipe,
};
use dynfilm::matte::{
    GrayMap, build_anti_halo_plate, cleanup_matte_morphology, guided_filter_color,
};
use dynfilm::perceive::{
    FaceLandmarkSet, fetch_model, load_body_parse_model, load_depth_model,
    load_face_detect_model, load_face_landmark_model, load_face_parse_model,
    load_iris_refine_model, load_matting_model, load_scene_model, load_scene_parse_model,
    print_model_status, verify_models,
};
use dynfilm::qa::{collect_warnings, write_debug_contact_sheet};
use dynfilm::recipe::{Recipe, recipe_name_from_path};
use dynfilm::regions::{
    apply_region_adjustments_with_guide, build_region_masks, collect_needed_regions,
    ensure_body_parse_cached, ensure_face_parse_cached, ensure_landmarks_cached,
    ensure_scene_parse_cached, landmarks_model_key, load_cached_landmarks, needs_body_parse,
    needs_face_parse, needs_scene_parse, print_supported_regions,
};
use dynfilm::resources::ResourceBudget;
use dynfilm::solver::{DepthStats, MatteStats, ResolvedPlan, solve};
use image::RgbImage;
use std::fs;
use std::path::{Path, PathBuf};

const SUPPORTED_EXTS: &[&str] = &["jpg", "jpeg", "png", "tif", "tiff", "webp"];
const DEFAULT_JPEG_QUALITY: u8 = 95;

#[derive(Parser)]
#[command(
    name = "dynfilm",
    version,
    about = "Offline adaptive photo grading and optical bokeh CLI"
)]
struct Cli {
    /// Override the OpenAI-compatible local LLM server URL (default: http://127.0.0.1:8080)
    #[arg(long, global = true)]
    llm_url: Option<String>,

    /// Optional model identifier sent to the local LLM server
    #[arg(long, global = true)]
    llm_model: Option<String>,

    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Design or refine an intent-based .dynfilm recipe
    Design {
        /// Text prompt describing the desired photographic look
        prompt: Option<String>,
        /// Existing recipe file to refine with --refine
        #[arg(short = 'f', long = "recipe")]
        recipe: Option<PathBuf>,
        /// Refinement instruction applied as a JSON patch to -f
        #[arg(long)]
        refine: Option<String>,
        /// Reference photo to extract a starter recipe from (no LLM needed)
        #[arg(long)]
        from_image: Option<PathBuf>,
        /// Use deterministic keyword rules instead of calling the LLM server
        #[arg(long)]
        no_llm: bool,
        /// Output recipe path (.dynfilm, .json, or .toml)
        #[arg(short = 'o', long = "output")]
        output: PathBuf,
    },
    /// Apply a recipe to a photo or folder of photos
    Apply {
        /// Source photo or directory
        input: PathBuf,
        /// Recipe file (.dynfilm, .json, or .toml)
        #[arg(short = 'f', long = "recipe")]
        recipe: Option<PathBuf>,
        /// Automatically match/blend recipes from this directory
        #[arg(long)]
        auto_scene: Option<PathBuf>,
        /// Output file (for single image) or output directory (for batch folder)
        #[arg(short = 'o', long = "output")]
        output: Option<PathBuf>,
        /// Save resolved LightCraft settings JSON next to each output
        #[arg(long)]
        save_grade: bool,
        /// Save QA contact sheet and print warnings
        #[arg(long)]
        debug: bool,
        /// Skip optical lens blur even if enabled in the recipe
        #[arg(long)]
        no_blur: bool,
        /// JPEG output quality (1..100, default 95 with 4:4:4 subsampling)
        #[arg(long, default_value_t = DEFAULT_JPEG_QUALITY)]
        quality: u8,
        /// Rendering backend: native (pure Rust, zero external CLIs) or artcraft (lightcraft/photocraft)
        #[arg(long, default_value = "native")]
        backend: String,
    },
    /// Analyze a photo and print resolved parameters without rendering
    Inspect {
        /// Source photo
        input: PathBuf,
        /// Recipe file (.dynfilm, .json, or .toml)
        #[arg(short = 'f', long = "recipe")]
        recipe: Option<PathBuf>,
        /// Automatically pick a recipe from this directory
        #[arg(long)]
        auto_scene: Option<PathBuf>,
        /// Print full JSON output
        #[arg(long)]
        json: bool,
    },
    /// Manage offline ONNX model weights
    Models {
        #[command(subcommand)]
        action: ModelsAction,
    },
    /// List supported region keys for per-object/part recipe adjustments
    Regions,
}

#[derive(Subcommand)]
enum ModelsAction {
    /// List installed and missing models
    List,
    /// Download a model from the registry and verify SHA-256
    Fetch { model: String },
    /// Verify checksums of installed models
    Verify,
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    let cfg = AppConfig::load(cli.llm_url.as_deref(), cli.llm_model.as_deref());

    match cli.command {
        Commands::Design {
            prompt,
            recipe,
            refine,
            from_image,
            no_llm,
            output,
        } => cmd_design(&cfg, prompt, recipe, refine, from_image, no_llm, &output),
        Commands::Apply {
            input,
            recipe,
            auto_scene,
            output,
            save_grade,
            debug,
            no_blur,
            quality,
            backend,
        } => cmd_apply(
            &cfg,
            &input,
            recipe.as_deref(),
            auto_scene.as_deref(),
            output.as_deref(),
            save_grade,
            debug,
            no_blur,
            quality,
            &backend,
        ),
        Commands::Inspect {
            input,
            recipe,
            auto_scene,
            json,
        } => cmd_inspect(&cfg, &input, recipe.as_deref(), auto_scene.as_deref(), json),
        Commands::Models { action } => match action {
            ModelsAction::List => {
                print_model_status(&cfg);
                Ok(())
            }
            ModelsAction::Fetch { model } => {
                let spec = find_model_spec(&model)
                    .with_context(|| format!("unknown model `{model}` — run `dynfilm models list`"))?;
                fetch_model(&cfg, spec)
            }
            ModelsAction::Verify => {
                verify_models(&cfg)?;
                Ok(())
            }
        },
        Commands::Regions => {
            print_supported_regions();
            Ok(())
        }
    }
}

fn cmd_design(
    cfg: &AppConfig,
    prompt: Option<String>,
    recipe_path: Option<PathBuf>,
    refine: Option<String>,
    from_image: Option<PathBuf>,
    no_llm: bool,
    output: &Path,
) -> Result<()> {
    // Auto-append `.dynfilm` when the caller omits a file extension (e.g. `-o ./rare-view`).
    let output_path = ensure_recipe_extension(output);
    let (mut result_recipe, warnings) = if let Some(ref img_path) = from_image {
        let rgb = load_oriented_rgb(img_path)?;
        let stats = analyze_image(&rgb);
        let name = recipe_name_from_path(&output_path).unwrap_or_else(|| "reference".to_string());
        (design_from_image_stats(&name, &stats), Vec::new())
    } else if let Some(change) = refine {
        let base_path =
            recipe_path.context("--refine requires -f <existing.dynfilm>")?;
        let (base, load_notes) = Recipe::load_with_notes(&base_path)?;
        for n in load_notes {
            eprintln!("[recipe] {n}");
        }
        if no_llm {
            bail!("--refine requires a local LLM server (omit --no-llm)");
        }
        refine_with_llm(cfg, &base, &change)?
    } else if let Some(text) = prompt {
        if no_llm {
            (design_from_keywords(&text), Vec::new())
        } else {
            design_with_llm(cfg, &text)?
        }
    } else {
        bail!("provide a prompt, --refine with -f, or --from-image");
    };

    if let Some(stem) = recipe_name_from_path(&output_path) {
        result_recipe.name = stem;
    }
    for w in &warnings {
        eprintln!("[design-warn] {w}");
    }
    result_recipe.save(&output_path)?;
    let region_keys: Vec<&str> = result_recipe.regions.keys().map(String::as_str).collect();
    println!(
        "Saved recipe \"{}\" (schema v{}) to {} (optics={:?}, bg_sat_shift={:+.2}, regions=[{}])",
        result_recipe.name,
        result_recipe.schema_version,
        output_path.display(),
        result_recipe.optics.mode,
        result_recipe.separation.bg_sat_shift,
        region_keys.join(", ")
    );
    Ok(())
}

fn ensure_recipe_extension(path: &Path) -> PathBuf {
    if path.extension().is_none() {
        let mut s = path.as_os_str().to_os_string();
        s.push(".dynfilm");
        PathBuf::from(s)
    } else {
        path.to_path_buf()
    }
}

fn cmd_inspect(
    cfg: &AppConfig,
    input: &Path,
    recipe_path: Option<&Path>,
    auto_scene_dir: Option<&Path>,
    as_json: bool,
) -> Result<()> {
    let rgb = load_oriented_rgb(input)?;
    let stats = analyze_image(&rgb);
    let (recipe, match_note) = resolve_recipe(cfg, &rgb, &stats, recipe_path, auto_scene_dir)?;
    let plan = solve(&recipe, &stats, None, None, false);

    if as_json {
        let out = serde_json::json!({
            "file": input,
            "recipe": recipe.name,
            "match": match_note,
            "stats": stats,
            "plan": plan,
        });
        println!("{}", serde_json::to_string_pretty(&out)?);
        return Ok(());
    }

    println!("File: {}", input.display());
    println!("Size: {}x{} (analyzed at {}x{})", stats.width, stats.height, stats.analysis_width, stats.analysis_height);
    println!("Recipe: {} ({})", recipe.name, match_note);
    println!(
        "Luminance: p0.5={:.3}  p5={:.3}  p50={:.3}  p95={:.3}  p99.5={:.3}  haze={:.3}",
        stats.luma.p005, stats.luma.p05, stats.luma.p50, stats.luma.p95, stats.luma.p995, stats.lifted_shadow_haze
    );
    println!(
        "Color cast: R/G={:.3}  B/G={:.3}  suggested={:+.0}K / {:+.1} tint  neutral={:.1}%",
        stats.color_cast.r_over_g,
        stats.color_cast.b_over_g,
        stats.color_cast.suggested_shift_k,
        stats.color_cast.suggested_tint,
        stats.color_cast.neutral_fraction * 100.0
    );
    println!(
        "Features: skin={:.1}%  yellow-white={:.1}%  hotspots={} ({:.2}%)  low_key={}",
        stats.skin_fraction * 100.0,
        stats.yellow_white_fraction * 100.0,
        stats.hotspot_count,
        stats.hotspot_fraction * 100.0,
        stats.is_low_key
    );
    println!(
        "Resolved LightCraft JSON:\n{}",
        serde_json::to_string_pretty(&plan.lightcraft_settings)?
    );
    if !plan.notes.is_empty() {
        println!("Notes:");
        for n in &plan.notes {
            println!("  - {n}");
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn cmd_apply(
    cfg: &AppConfig,
    input: &Path,
    recipe_path: Option<&Path>,
    auto_scene_dir: Option<&Path>,
    output: Option<&Path>,
    save_grade: bool,
    debug: bool,
    no_blur: bool,
    quality: u8,
    backend_name: &str,
) -> Result<()> {
    let use_native = match backend_name.to_ascii_lowercase().as_str() {
        "native" | "rust" => true,
        "artcraft" => false,
        other => bail!("unknown backend `{other}` (use `native` or `artcraft`)"),
    };
    let artcraft = ArtCraftBackend::default();
    if !use_native {
        for w in artcraft.check_versions()? {
            eprintln!("[warn] {w}");
        }
    }

    let files = collect_input_images(input)?;
    let is_batch = input.is_dir();
    if is_batch {
        let out_dir = output.context("batch mode requires -o <output_dir>")?;
        fs::create_dir_all(out_dir)?;
    }

    let budget = ResourceBudget::detect();
    eprintln!("[resources] {}", budget.summary());

    let cache = DiskCache::new(cfg.cache_dir.clone());
    let auto_recipes = match auto_scene_dir {
        Some(dir) => Some(load_recipe_dir(dir)?),
        None => None,
    };
    let single_recipe = match (recipe_path, auto_recipes.is_some()) {
        (Some(p), _) => {
            let (r, notes) = Recipe::load_with_notes(p)?;
            for n in notes {
                eprintln!("[recipe] {}: {n}", p.display());
            }
            Some(r)
        }
        (None, true) => None,
        (None, false) => Some(Recipe::default()),
    };

    // Pass 0: gather image metadata + hashes + resolve recipes (loads/drops SceneModel alone).
    struct JobItem {
        src: PathBuf,
        hash: String,
        stats: SceneStats,
        recipe: Recipe,
        match_note: String,
        out_path: PathBuf,
    }
    let mut jobs: Vec<JobItem> = Vec::with_capacity(files.len());
    let mut scene_model = if auto_recipes.is_some() {
        load_scene_model(cfg, &budget)?
    } else {
        None
    };
    for src in &files {
        let rgb = load_oriented_rgb(src)?;
        let stats = analyze_image(&rgb);
        let (recipe, match_note) = if let Some(ref r) = single_recipe {
            (r.clone(), "explicit".to_string())
        } else if let Some(ref recipes) = auto_recipes {
            let emb = scene_model
                .as_mut()
                .and_then(|m| m.embed(&rgb).ok());
            select_auto_recipe(recipes, &stats, emb.as_deref())
        } else {
            (Recipe::default(), "default".to_string())
        };
        let out_path = if is_batch {
            derive_output_path(src, &recipe.name, output)
        } else {
            let default_out = derive_output_path(src, &recipe.name, None);
            let target = output.unwrap_or(default_out.as_path());
            if target.is_dir() {
                derive_output_path(src, &recipe.name, Some(target))
            } else {
                target.to_path_buf()
            }
        };
        ensure_not_overwriting_source(src, &out_path)?;
        let hash = sha256_file(src)?;
        jobs.push(JobItem {
            src: src.clone(),
            hash,
            stats,
            recipe,
            match_note,
            out_path,
        });
        drop(rgb);
    }
    // Free SceneModel before loading the next ONNX model.
    drop(scene_model);

    // Pass 1: Matting model ONLY (skip entirely if no photo's recipe requests blur or subject/bg masks).
    let wants_matte = |r: &Recipe| {
        (!no_blur && r.optics.mode != dynfilm::recipe::OpticsMode::None && r.optics.strength > 0.01)
            || needs_face_parse(&collect_needed_regions(&r.regions))
            || collect_needed_regions(&r.regions)
                .iter()
                .any(|k| matches!(k.as_str(), "subject" | "background" | "near_bg" | "far_bg" | "hair"))
    };
    let matting_id = cfg.find_installed_model(ModelSlot::Matting).map(|s| s.id);
    if let Some(mid) = matting_id {
        let uncached: Vec<usize> = jobs
            .iter()
            .enumerate()
            .filter(|(_, j)| wants_matte(&j.recipe) && cache.load_map(&j.hash, "matte", mid).is_none())
            .map(|(i, _)| i)
            .collect();
        if !uncached.is_empty() {
            let b = ResourceBudget::detect();
            if let Some(mut model) = load_matting_model(cfg, &b)? {
                for idx in uncached {
                    let j = &jobs[idx];
                    let rgb = load_oriented_rgb(&j.src)?;
                    let work = downscale_rgb(&rgb, b.matting_max_dim);
                    drop(rgb);
                    let raw = model.predict_matte(&work)?;
                    let _ = cache.save_map(&j.hash, "matte", mid, raw.width, raw.height, &raw.data);
                }
            }
        }
    }

    // Pass 2: Depth model ONLY (only when a photo's recipe actually requests depth_bokeh or depth bands).
    let wants_depth = |r: &Recipe| {
        (!no_blur && r.optics.mode == dynfilm::recipe::OpticsMode::DepthBokeh && r.optics.strength > 0.01)
            || collect_needed_regions(&r.regions)
                .iter()
                .any(|k| matches!(k.as_str(), "near_bg" | "far_bg"))
    };
    let depth_id = cfg.find_installed_model(ModelSlot::Depth).map(|s| s.id);
    if let (Some(mid), Some(did)) = (matting_id, depth_id) {
        let uncached: Vec<usize> = jobs
            .iter()
            .enumerate()
            .filter(|(_, j)| {
                wants_depth(&j.recipe)
                    && cache.load_map(&j.hash, "matte", mid).is_some()
                    && cache.load_map(&j.hash, "depth", did).is_none()
            })
            .map(|(i, _)| i)
            .collect();
        if !uncached.is_empty() {
            let b = ResourceBudget::detect();
            if let Some(mut model) = load_depth_model(cfg, &b)? {
                for idx in uncached {
                    let j = &jobs[idx];
                    let rgb = load_oriented_rgb(&j.src)?;
                    let work = downscale_rgb(&rgb, b.depth_max_dim);
                    drop(rgb);
                    let raw = model.predict_depth(&work)?;
                    let _ = cache.save_map(&j.hash, "depth", did, raw.width, raw.height, &raw.data);
                }
            }
        }
    }

    // Pass 3: Scene parsing model ONLY (drops session before loading FaceParse).
    let need_scene_jobs: Vec<usize> = jobs
        .iter()
        .enumerate()
        .filter(|(_, j)| needs_scene_parse(&collect_needed_regions(&j.recipe.regions)))
        .map(|(i, _)| i)
        .collect();
    if !need_scene_jobs.is_empty() {
        let b = ResourceBudget::detect();
        if let Some(mut parser) = load_scene_parse_model(cfg, &b)? {
            for idx in need_scene_jobs {
                let j = &jobs[idx];
                let needed = collect_needed_regions(&j.recipe.regions);
                let rgb = load_oriented_rgb(&j.src)?;
                ensure_scene_parse_cached(&rgb, &j.hash, &needed, &cache, parser.as_mut(), b.scene_parse_max_dim)?;
            }
        }
    }

    // Pass 3b: Full-body clothes/skin/face-box parser ONLY (`segformer-b2-clothes`).
    let body_parse_id = cfg.find_installed_model(ModelSlot::BodyParse).map(|s| s.id);
    let need_body_jobs: Vec<usize> = jobs
        .iter()
        .enumerate()
        .filter(|(_, j)| needs_body_parse(&collect_needed_regions(&j.recipe.regions)))
        .map(|(i, _)| i)
        .collect();
    if !need_body_jobs.is_empty() {
        let b = ResourceBudget::detect();
        if let Some(mut parser) = load_body_parse_model(cfg, &b)? {
            for idx in need_body_jobs {
                let j = &jobs[idx];
                let needed = collect_needed_regions(&j.recipe.regions);
                let rgb = load_oriented_rgb(&j.src)?;
                ensure_body_parse_cached(&rgb, &j.hash, &needed, &cache, parser.as_mut())?;
            }
        }
    }

    // Pass 4: Tight-crop face/part parsing model ONLY (drops session before rendering!).
    let need_face_jobs: Vec<usize> = jobs
        .iter()
        .enumerate()
        .filter(|(_, j)| needs_face_parse(&collect_needed_regions(&j.recipe.regions)))
        .map(|(i, _)| i)
        .collect();
    if !need_face_jobs.is_empty() {
        let b = ResourceBudget::detect();
        if let Some(mut parser) = load_face_parse_model(cfg, &b)? {
            for &idx in &need_face_jobs {
                let j = &jobs[idx];
                let needed = collect_needed_regions(&j.recipe.regions);
                let rgb = load_oriented_rgb(&j.src)?;
                let matte = matting_id
                    .and_then(|mid| cache.load_map(&j.hash, "matte", mid))
                    .map(|(w, h, d)| GrayMap::new(w, h, d));
                let body_face_box = body_parse_id
                    .and_then(|bid| cache.load_map(&j.hash, "body_face_box", bid))
                    .map(|(w, h, d)| GrayMap::new(w, h, d));
                ensure_face_parse_cached(
                    &rgb,
                    &j.hash,
                    &needed,
                    matte.as_ref(),
                    body_face_box.as_ref(),
                    &cache,
                    parser.as_mut(),
                )?;
            }
        }
    }

    // Pass 4b: Tiny YuNet face detector + MediaPipe 478-point landmarker + Stage-2 per-eye iris
    // refiner (~7.5 MB total). Drops all three ONNX sessions immediately before Pass 5 rendering!
    let face_detect_id = cfg.find_installed_model(ModelSlot::FaceDetect).map(|s| s.id);
    let face_landmark_id = cfg.find_installed_model(ModelSlot::FaceLandmark).map(|s| s.id);
    let iris_refine_id = cfg.find_installed_model(ModelSlot::IrisRefine).map(|s| s.id);
    let landmarks_key = match (face_detect_id, face_landmark_id) {
        (Some(d), Some(l)) => Some(landmarks_model_key(d, l, iris_refine_id)),
        _ => None,
    };
    if !need_face_jobs.is_empty() && landmarks_key.is_some() {
        let b = ResourceBudget::detect();
        if let (Some(mut detector), Some(mut landmarker)) = (
            load_face_detect_model(cfg, &b)?,
            load_face_landmark_model(cfg, &b)?,
        ) {
            let mut iris_refiner = load_iris_refine_model(cfg, &b)?;
            for idx in &need_face_jobs {
                let j = &jobs[*idx];
                let rgb = load_oriented_rgb(&j.src)?;
                ensure_landmarks_cached(
                    &rgb,
                    &j.hash,
                    &cache,
                    detector.as_mut(),
                    landmarker.as_mut(),
                    iris_refiner.as_deref_mut(),
                )?;
            }
        }
    }

    // Pass 5: Zero ONNX models in RAM — render, stream-composite, apply regions, and export!
    let scene_parse_id = cfg.find_installed_model(ModelSlot::SceneParse).map(|s| s.id);
    let face_parse_id = cfg.find_installed_model(ModelSlot::FaceParse).map(|s| s.id);
    let mut errs = Vec::new();
    for j in &jobs {
        if let Err(err) = render_cached_job(
            &j.src,
            &j.out_path,
            &j.hash,
            &j.stats,
            &j.recipe,
            &j.match_note,
            &artcraft,
            use_native,
            &cache,
            matting_id,
            depth_id,
            scene_parse_id,
            body_parse_id,
            face_parse_id,
            landmarks_key.as_deref(),
            save_grade,
            debug,
            no_blur,
            quality,
        ) {
            errs.push(format!("{}: {err:#}", j.src.display()));
        }
    }
    if !errs.is_empty() {
        for e in &errs {
            eprintln!("[error] {e}");
        }
        bail!("{} file(s) failed during batch apply", errs.len());
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn render_cached_job(
    src_path: &Path,
    out_path: &Path,
    src_hash: &str,
    stats: &SceneStats,
    recipe: &Recipe,
    match_note: &str,
    backend: &ArtCraftBackend,
    use_native: bool,
    cache: &DiskCache,
    matting_id: Option<&str>,
    depth_id: Option<&str>,
    scene_parse_id: Option<&str>,
    body_parse_id: Option<&str>,
    face_parse_id: Option<&str>,
    landmarks_key: Option<&str>,
    save_grade: bool,
    debug: bool,
    no_blur: bool,
    quality: u8,
) -> Result<()> {
    let live_budget = ResourceBudget::detect();
    if let Some(warn) = live_budget.image_warning(stats.width, stats.height) {
        eprintln!("[resources] {}: {warn}", src_path.display());
    }

    let rgb = load_oriented_rgb(src_path)?;

    let refined_matte = if no_blur {
        None
    } else {
        matting_id
            .and_then(|mid| cache.load_map(src_hash, "matte", mid))
            .map(|(w, h, data)| {
                let raw = GrayMap::new(w, h, data);
                let guide = downscale_rgb(&rgb, 1024);
                let small_m = raw.resize_bilinear(guide.width(), guide.height());
                let cleaned = cleanup_matte_morphology(&small_m, 0.001, 0.0004);
                let gf = guided_filter_color(&guide, &cleaned, 3, 5e-4);
                let mut blended = Vec::with_capacity(gf.data.len());
                for (&r, &g) in cleaned.data.iter().zip(gf.data.iter()) {
                    let edge_w = (4.0 * r * (1.0 - r)).clamp(0.0, 1.0);
                    blended.push((r * (1.0 - 0.55 * edge_w) + g * (0.55 * edge_w)).clamp(0.0, 1.0));
                }
                GrayMap::new(gf.width, gf.height, blended)
            })
    };

    let depth_map = if no_blur || refined_matte.is_none() {
        None
    } else {
        depth_id
            .and_then(|did| cache.load_map(src_hash, "depth", did))
            .map(|(w, h, data)| GrayMap::new(w, h, data))
    };

    let matte_stats = refined_matte.as_ref().map(|m| MatteStats {
        subject_fraction: m.subject_fraction(0.5),
    });
    let depth_stats = depth_map.as_ref().map(|d| {
        let near = d.percentile(0.10);
        let mid = d.percentile(0.50);
        let far = d.percentile(0.90);
        let (fg_mean_depth, bg_mean_depth) = if let Some(ref m) = refined_matte {
            let (mut fs, mut fw, mut bs, mut bw) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
            let dw = d.width as usize;
            let inv_w = if d.width > 1 { 1.0 / (d.width - 1) as f32 } else { 0.0 };
            let inv_h = if d.height > 1 { 1.0 / (d.height - 1) as f32 } else { 0.0 };
            for i in 0..d.data.len() {
                let u = (i % dw) as f32 * inv_w;
                let v = (i / dw) as f32 * inv_h;
                let mv = m.sample_bilinear(u, v).clamp(0.0, 1.0) as f64;
                let dv = d.data[i].clamp(0.0, 1.0) as f64;
                fs += dv * mv;
                fw += mv;
                bs += dv * (1.0 - mv);
                bw += 1.0 - mv;
            }
            (
                if fw > 1.0 { (fs / fw) as f32 } else { 0.5 },
                if bw > 1.0 { (bs / bw) as f32 } else { 0.5 },
            )
        } else {
            (0.3, 0.7)
        };
        DepthStats {
            near_p10: near,
            mid_p50: mid,
            far_p90: far,
            depth_span: (far - near).max(0.0),
            fg_mean_depth,
            bg_mean_depth,
        }
    });

    let mut plan: ResolvedPlan = solve(
        recipe,
        stats,
        matte_stats.as_ref(),
        depth_stats.as_ref(),
        no_blur,
    );
    if plan.lens_blur.use_depth_bands && !live_budget.allow_depth_bands(stats.width, stats.height) {
        plan.lens_blur.use_depth_bands = false;
        eprintln!(
            "[resources] {}: switched to single-band bokeh (free RAM: {} MiB)",
            src_path.display(),
            live_budget.available_ram_mb
        );
    }

    if !plan.lens_blur.enabled && recipe.optics.mode != dynfilm::recipe::OpticsMode::None {
        for note in &plan.notes {
            if note.starts_with("Optical blur skipped") {
                eprintln!("[qa] {}: {note}", src_path.display());
            }
        }
    }

    if save_grade {
        let grade_path = out_path.with_extension("lightcraft.json");
        fs::write(
            &grade_path,
            serde_json::to_vec_pretty(&plan.lightcraft_settings)?,
        )?;
    }

    // Build compact region masks from cached parse maps (no ONNX session needed here!)
    let needed_regions = collect_needed_regions(&recipe.regions);
    let cached_landmarks: Option<Vec<FaceLandmarkSet>> = if needs_face_parse(&needed_regions) {
        landmarks_key.and_then(|k| load_cached_landmarks(cache, src_hash, k))
    } else {
        None
    };
    let region_masks = if !needed_regions.is_empty() {
        Some(build_region_masks(
            &rgb,
            src_hash,
            &needed_regions,
            refined_matte.as_ref(),
            depth_map.as_ref(),
            cache,
            scene_parse_id,
            body_parse_id,
            face_parse_id,
            cached_landmarks.as_deref(),
            None,
            None,
        )?)
    } else {
        None
    };
    // Keep an ungraded linear guide ONLY when eye/hair region detection needs recipe-independent pixels.
    let needs_ungraded_guide =
        needed_regions.contains("eyes") || needed_regions.contains("hair");
    let ungraded_guide = if needs_ungraded_guide {
        Some(F32Image::from_rgb8_linear(&rgb))
    } else {
        None
    };
    let debug_source = if debug {
        Some(downscale_rgb(&rgb, 512))
    } else {
        None
    };

    let mut anti_halo_debug: Option<RgbImage> = None;

    if use_native {
        // Pure-Rust in-memory path: zero external CLIs, zero intermediate PNG disk round-trips.
        let mut final_f32 = grade_image_in_memory(&rgb, &plan.lightcraft_settings);
        drop(rgb);

        if plan.lens_blur.enabled
            && let Some(ref m) = refined_matte
        {
            let plate_f32 = if plan.lens_blur.anti_halo {
                let graded_rgb8 = final_f32.to_rgb8();
                let m_full = m.resize_bilinear(graded_rgb8.width(), graded_rgb8.height());
                let plate_rgb =
                    build_anti_halo_plate(&graded_rgb8, &m_full, plan.lens_blur.hotspot_attenuation);
                if debug {
                    anti_halo_debug = Some(downscale_rgb(&plate_rgb, 512));
                }
                F32Image::from_rgb8_linear(&plate_rgb)
            } else {
                final_f32.clone()
            };

            if plan.lens_blur.use_depth_bands
                && let Some(ref dm) = depth_map
            {
                premultiply_fg(&mut final_f32, m);
                let radii = [
                    plan.lens_blur.radius * 0.35,
                    plan.lens_blur.radius * 0.70,
                    plan.lens_blur.radius,
                ];
                for (band_idx, r) in radii.into_iter().enumerate() {
                    let band_img = lens_blur_in_memory(&plate_f32, &plan.lens_blur, r);
                    accumulate_depth_band(&mut final_f32, &band_img, band_idx, m, dm, &plan.separation);
                }
            } else {
                let bg = lens_blur_in_memory(&plate_f32, &plan.lens_blur, plan.lens_blur.radius);
                final_f32 = composite_subject_over_bg(
                    &final_f32,
                    &bg,
                    None,
                    None,
                    m,
                    depth_map.as_ref(),
                    &plan.separation,
                );
            }
        }

        finish_job_output(
            src_path,
            out_path,
            stats,
            recipe,
            match_note,
            refined_matte.as_ref(),
            depth_map.as_ref(),
            region_masks.as_ref(),
            ungraded_guide.as_ref(),
            cached_landmarks.as_deref(),
            &plan,
            &mut final_f32,
            debug_source.as_ref(),
            anti_halo_debug.as_ref(),
            quality,
        )
    } else {
        drop(rgb);
        let tmp_dir = tempfile::tempdir().context("failed to create temp working directory")?;
        let graded_png = tmp_dir.path().join("graded_16bit.png");
        backend.render_grade(src_path, &graded_png, &plan.lightcraft_settings)?;

        let mut final_f32 = F32Image::load_linear(&graded_png)?;
        let _ = fs::remove_file(&graded_png);

        if plan.lens_blur.enabled
            && let Some(ref m) = refined_matte
        {
            let graded_rgb8 = final_f32.to_rgb8();
            let plate_rgb = if plan.lens_blur.anti_halo {
                let m_full = m.resize_bilinear(graded_rgb8.width(), graded_rgb8.height());
                build_anti_halo_plate(&graded_rgb8, &m_full, plan.lens_blur.hotspot_attenuation)
            } else {
                graded_rgb8
            };
            let plate_path = tmp_dir.path().join("plate.png");
            plate_rgb.save(&plate_path)?;
            if debug {
                anti_halo_debug = Some(downscale_rgb(&plate_rgb, 512));
            }
            drop(plate_rgb);

            if plan.lens_blur.use_depth_bands
                && let Some(ref dm) = depth_map
            {
                premultiply_fg(&mut final_f32, m);
                let radii = [
                    plan.lens_blur.radius * 0.35,
                    plan.lens_blur.radius * 0.70,
                    plan.lens_blur.radius,
                ];
                for (band_idx, r) in radii.into_iter().enumerate() {
                    let bp = tmp_dir.path().join(format!("blur_{band_idx}.png"));
                    backend.render_lens_blur(&plate_path, &bp, &plan.lens_blur, r)?;
                    let band_img = F32Image::load_linear(&bp)?;
                    let _ = fs::remove_file(&bp);
                    accumulate_depth_band(&mut final_f32, &band_img, band_idx, m, dm, &plan.separation);
                }
            } else {
                let p_blur = tmp_dir.path().join("blur_uniform.png");
                backend.render_lens_blur(&plate_path, &p_blur, &plan.lens_blur, plan.lens_blur.radius)?;
                let bg = F32Image::load_linear(&p_blur)?;
                let _ = fs::remove_file(&p_blur);
                final_f32 = composite_subject_over_bg(
                    &final_f32,
                    &bg,
                    None,
                    None,
                    m,
                    depth_map.as_ref(),
                    &plan.separation,
                );
            }
        }

        finish_job_output(
            src_path,
            out_path,
            stats,
            recipe,
            match_note,
            refined_matte.as_ref(),
            depth_map.as_ref(),
            region_masks.as_ref(),
            ungraded_guide.as_ref(),
            cached_landmarks.as_deref(),
            &plan,
            &mut final_f32,
            debug_source.as_ref(),
            anti_halo_debug.as_ref(),
            quality,
        )
    }
}

#[allow(clippy::too_many_arguments)]
fn finish_job_output(
    src_path: &Path,
    out_path: &Path,
    stats: &SceneStats,
    recipe: &Recipe,
    match_note: &str,
    refined_matte: Option<&GrayMap>,
    depth_map: Option<&GrayMap>,
    region_masks: Option<&std::collections::BTreeMap<String, GrayMap>>,
    ungraded_guide: Option<&F32Image>,
    landmarks: Option<&[FaceLandmarkSet]>,
    plan: &ResolvedPlan,
    final_f32: &mut F32Image,
    debug_source: Option<&RgbImage>,
    anti_halo_debug: Option<&RgbImage>,
    quality: u8,
) -> Result<()> {
    let mut region_report = Vec::new();
    if let Some(masks) = region_masks {
        region_report = apply_region_adjustments_with_guide(
            final_f32,
            ungraded_guide,
            &recipe.regions,
            masks,
            landmarks,
        );
    }

    final_f32.save_with_format(out_path, quality)?;

    let warnings = collect_warnings(stats, refined_matte, plan);
    for w in &warnings {
        eprintln!("[qa] {}: {w}", src_path.display());
    }
    if !region_report.is_empty() {
        let summary = region_report
            .iter()
            .map(|(k, pct)| format!("{k}={pct:.2}%"))
            .collect::<Vec<_>>()
            .join(", ");
        println!("Applied regions: {summary}");
    }

    if let Some(dbg_src) = debug_source {
        let debug_path = out_path.with_extension("debug.png");
        let final_rgb8 = downscale_rgb(&final_f32.to_rgb8(), 512);
        write_debug_contact_sheet(
            &debug_path,
            dbg_src,
            refined_matte,
            depth_map,
            anti_halo_debug,
            &final_rgb8,
        )?;
        println!("Saved debug contact sheet: {}", debug_path.display());
    }

    println!(
        "Processed {} -> {} [{} | {}]",
        src_path.display(),
        out_path.display(),
        recipe.name,
        match_note
    );
    Ok(())
}

fn resolve_recipe(
    cfg: &AppConfig,
    rgb: &RgbImage,
    stats: &SceneStats,
    recipe_path: Option<&Path>,
    auto_scene_dir: Option<&Path>,
) -> Result<(Recipe, String)> {
    if let Some(p) = recipe_path {
        let (r, notes) = Recipe::load_with_notes(p)?;
        for n in notes {
            eprintln!("[recipe] {}: {n}", p.display());
        }
        Ok((r, format!("file: {}", p.display())))
    } else if let Some(dir) = auto_scene_dir {
        let recipes = load_recipe_dir(dir)?;
        let budget = ResourceBudget::detect();
        let emb = load_scene_model(cfg, &budget)?.and_then(|mut m| m.embed(rgb).ok());
        Ok(select_auto_recipe(&recipes, stats, emb.as_deref()))
    } else {
        Ok((Recipe::default(), "default".to_string()))
    }
}

fn collect_input_images(input: &Path) -> Result<Vec<PathBuf>> {
    if input.is_file() {
        return Ok(vec![input.to_path_buf()]);
    }
    if !input.is_dir() {
        bail!("input path does not exist: {}", input.display());
    }
    let mut files = Vec::new();
    for entry in fs::read_dir(input)? {
        let p = entry?.path();
        if p.is_file()
            && p.extension()
                .and_then(|e| e.to_str())
                .is_some_and(|e| SUPPORTED_EXTS.contains(&e.to_ascii_lowercase().as_str()))
        {
            files.push(p);
        }
    }
    files.sort();
    if files.is_empty() {
        bail!("no supported image files found in {}", input.display());
    }
    Ok(files)
}

pub fn ensure_not_overwriting_source(src: &Path, dst: &Path) -> Result<()> {
    if src == dst {
        bail!(
            "refusing to overwrite source photo: {}",
            src.display()
        );
    }
    if let (Ok(cs), Ok(cd)) = (fs::canonicalize(src), fs::canonicalize(dst))
        && cs == cd
    {
        bail!(
            "refusing to overwrite source photo: {}",
            src.display()
        );
    }
    Ok(())
}

fn derive_output_path(src: &Path, recipe_name: &str, out_dir: Option<&Path>) -> PathBuf {
    let stem = src.file_stem().and_then(|s| s.to_str()).unwrap_or("photo");
    let slug: String = recipe_name
        .to_lowercase()
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() { c } else { '_' })
        .collect::<String>()
        .split('_')
        .filter(|s| !s.is_empty())
        .collect::<Vec<_>>()
        .join("_");
    let suffix = if slug.is_empty() {
        "dynfilm".to_string()
    } else {
        slug
    };
    let filename = format!("{stem}_{suffix}.jpg");
    match out_dir {
        Some(dir) => dir.join(filename),
        None => src.with_file_name(filename),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn refuses_source_overwrite() {
        let dir = tempfile::tempdir().unwrap();
        let src = dir.path().join("photo.jpg");
        fs::write(&src, b"dummy").unwrap();
        assert!(ensure_not_overwriting_source(&src, &src).is_err());
        let dst = dir.path().join("photo_out.jpg");
        assert!(ensure_not_overwriting_source(&src, &dst).is_ok());
    }

    #[test]
    fn appends_dynfilm_extension_when_missing() {
        assert_eq!(
            ensure_recipe_extension(Path::new("./rare-view")),
            PathBuf::from("./rare-view.dynfilm")
        );
        assert_eq!(
            ensure_recipe_extension(Path::new("looks/night.toml")),
            PathBuf::from("looks/night.toml")
        );
        assert_eq!(
            ensure_recipe_extension(Path::new("looks/night.dynfilm")),
            PathBuf::from("looks/night.dynfilm")
        );
    }
}
