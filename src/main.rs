use anyhow::{Context, Result, bail};
use clap::{Parser, Subcommand};
use dynfilm::analyze::{SceneStats, analyze_image, downscale_rgb, load_oriented_rgb};
use dynfilm::backends::RenderBackend;
use dynfilm::backends::artcraft::ArtCraftBackend;
use dynfilm::cache::{DiskCache, sha256_file};
use dynfilm::composite::{F32Image, composite_subject_over_bg};
use dynfilm::config::{AppConfig, find_model_spec};
use dynfilm::designer::{
    design_from_image_stats, design_from_keywords, design_with_llm, load_recipe_dir,
    refine_with_llm, select_auto_recipe,
};
use dynfilm::matte::{
    GrayMap, build_anti_halo_plate, cleanup_matte_morphology, guided_filter_color,
};
use dynfilm::perceive::{
    ParseModel, fetch_model, load_depth_model, load_face_parse_model, load_matting_model,
    load_scene_model, load_scene_parse_model, print_model_status, verify_models,
};
use dynfilm::qa::{collect_warnings, write_debug_contact_sheet};
use dynfilm::recipe::Recipe;
use dynfilm::regions::{
    apply_region_adjustments, build_region_masks, collect_needed_regions, needs_face_parse,
    needs_scene_parse, print_supported_regions,
};
use dynfilm::solver::{DepthStats, MatteStats, ResolvedPlan, solve};
use image::RgbImage;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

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
    let result_recipe = if let Some(ref img_path) = from_image {
        let rgb = load_oriented_rgb(img_path)?;
        let stats = analyze_image(&rgb);
        let name = img_path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("Reference Look");
        design_from_image_stats(name, &stats)
    } else if let Some(change) = refine {
        let base_path =
            recipe_path.context("--refine requires -f <existing.dynfilm>")?;
        let base = Recipe::load(&base_path)?;
        if no_llm {
            bail!("--refine requires a local LLM server (omit --no-llm)");
        }
        refine_with_llm(cfg, &base, &change)?
    } else if let Some(text) = prompt {
        if no_llm {
            design_from_keywords(&text)
        } else {
            design_with_llm(cfg, &text)?
        }
    } else {
        bail!("provide a prompt, --refine with -f, or --from-image");
    };

    result_recipe.save(output)?;
    println!("Saved recipe \"{}\" to {}", result_recipe.name, output.display());
    Ok(())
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
) -> Result<()> {
    let backend = ArtCraftBackend::default();
    for w in backend.check_versions()? {
        eprintln!("[warn] {w}");
    }

    let files = collect_input_images(input)?;
    let is_batch = input.is_dir();

    let cache = DiskCache::new(cfg.cache_dir.clone());
    let matting = load_matting_model(cfg)?.map(|m| Arc::new(Mutex::new(m)));
    let depth = load_depth_model(cfg)?.map(|m| Arc::new(Mutex::new(m)));
    let scene_model = load_scene_model(cfg)?.map(|m| Arc::new(Mutex::new(m)));
    let auto_recipes = match auto_scene_dir {
        Some(dir) => Some(load_recipe_dir(dir)?),
        None => None,
    };
    let single_recipe = match (recipe_path, auto_recipes.is_some()) {
        (Some(p), _) => Some(Recipe::load(p)?),
        (None, true) => None,
        (None, false) => Some(Recipe::default()),
    };

    // Only load heavy semantic/face parsers when at least one active recipe requests them.
    let mut want_scene_parse = false;
    let mut want_face_parse = false;
    let mut check_recipe = |r: &Recipe| {
        let needed = collect_needed_regions(&r.regions);
        want_scene_parse |= needs_scene_parse(&needed);
        want_face_parse |= needs_face_parse(&needed);
    };
    if let Some(ref r) = single_recipe {
        check_recipe(r);
    }
    if let Some(ref list) = auto_recipes {
        for (_, r) in list {
            check_recipe(r);
        }
    }
    let scene_parser: Option<Arc<Mutex<Box<dyn ParseModel>>>> = if want_scene_parse {
        load_scene_parse_model(cfg)?.map(|m| Arc::new(Mutex::new(m)))
    } else {
        None
    };
    let face_parser: Option<Arc<Mutex<Box<dyn ParseModel>>>> = if want_face_parse {
        load_face_parse_model(cfg)?.map(|m| Arc::new(Mutex::new(m)))
    } else {
        None
    };

    if is_batch {
        let out_dir = output.context("batch mode requires -o <output_dir>")?;
        fs::create_dir_all(out_dir)?;
        // Process photos sequentially in batch mode: ONNX Runtime, lightcraft-cli, and
        // photocraft-cli already parallelize internally across all CPU cores, so running
        // multiple 24-33 MP photos concurrently only multiplies RAM into OOM kills.
        let mut errs = Vec::new();
        for src in &files {
            if let Err(err) = process_single(
                src,
                out_dir,
                true,
                single_recipe.as_ref(),
                auto_recipes.as_deref(),
                &backend,
                &cache,
                matting.as_ref(),
                depth.as_ref(),
                scene_model.as_ref(),
                scene_parser.as_ref(),
                face_parser.as_ref(),
                save_grade,
                debug,
                no_blur,
                quality,
            ) {
                errs.push(format!("{}: {err:#}", src.display()));
            }
        }
        if !errs.is_empty() {
            for e in &errs {
                eprintln!("[error] {e}");
            }
            bail!("{} file(s) failed during batch apply", errs.len());
        }
    } else {
        let src = &files[0];
        let default_out = derive_output_path(
            src,
            single_recipe
                .as_ref()
                .map(|r| r.name.as_str())
                .unwrap_or("dynfilm"),
            None,
        );
        let out_target = output.unwrap_or(default_out.as_path());
        process_single(
            src,
            out_target,
            false,
            single_recipe.as_ref(),
            auto_recipes.as_deref(),
            &backend,
            &cache,
            matting.as_ref(),
            depth.as_ref(),
            scene_model.as_ref(),
            scene_parser.as_ref(),
            face_parser.as_ref(),
            save_grade,
            debug,
            no_blur,
            quality,
        )?;
    }

    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn process_single(
    src_path: &Path,
    out_target: &Path,
    target_is_dir: bool,
    single_recipe: Option<&Recipe>,
    auto_recipes: Option<&[(String, Recipe)]>,
    backend: &ArtCraftBackend,
    cache: &DiskCache,
    matting: Option<&Arc<Mutex<Box<dyn dynfilm::perceive::MattingModel>>>>,
    depth: Option<&Arc<Mutex<Box<dyn dynfilm::perceive::DepthModel>>>>,
    scene_model: Option<&Arc<Mutex<Box<dyn dynfilm::perceive::SceneModel>>>>,
    scene_parser: Option<&Arc<Mutex<Box<dyn ParseModel>>>>,
    face_parser: Option<&Arc<Mutex<Box<dyn ParseModel>>>>,
    save_grade: bool,
    debug: bool,
    no_blur: bool,
    quality: u8,
) -> Result<()> {
    let rgb = load_oriented_rgb(src_path)?;
    let stats = analyze_image(&rgb);

    let (recipe, match_note) = if let Some(r) = single_recipe {
        (r.clone(), "explicit".to_string())
    } else if let Some(recipes) = auto_recipes {
        let emb = match scene_model {
            Some(m) => m.lock().unwrap().embed(&rgb).ok(),
            None => None,
        };
        select_auto_recipe(recipes, &stats, emb.as_deref())
    } else {
        (Recipe::default(), "default".to_string())
    };

    let out_path = if target_is_dir || out_target.is_dir() {
        derive_output_path(src_path, &recipe.name, Some(out_target))
    } else {
        out_target.to_path_buf()
    };

    ensure_not_overwriting_source(src_path, &out_path)?;

    let src_hash = sha256_file(src_path)?;

    // Optional matting + caching (kept at compact working resolution <= 1024 px long edge!)
    let matte_map: Option<GrayMap> = if no_blur || matting.is_none() {
        None
    } else if let Some(m_arc) = matting {
        let model_id = m_arc.lock().unwrap().id().to_string();
        if let Some((w, h, data)) = cache.load_map(&src_hash, "matte", &model_id) {
            Some(GrayMap::new(w, h, data))
        } else {
            let work = downscale_rgb(&rgb, 1024);
            let raw = m_arc.lock().unwrap().predict_matte(&work)?;
            let _ = cache.save_map(&src_hash, "matte", &model_id, raw.width, raw.height, &raw.data);
            Some(raw)
        }
    } else {
        None
    };

    // Optional depth + caching (kept at compact working resolution <= 768 px long edge!)
    let depth_map: Option<GrayMap> = if no_blur || depth.is_none() || matte_map.is_none() {
        None
    } else if let Some(d_arc) = depth {
        let model_id = d_arc.lock().unwrap().id().to_string();
        if let Some((w, h, data)) = cache.load_map(&src_hash, "depth", &model_id) {
            Some(GrayMap::new(w, h, data))
        } else {
            let work = downscale_rgb(&rgb, 768);
            let raw = d_arc.lock().unwrap().predict_depth(&work)?;
            let _ = cache.save_map(&src_hash, "depth", &model_id, raw.width, raw.height, &raw.data);
            Some(raw)
        }
    } else {
        None
    };

    // Refine matte lightly via integral-image color Guided Filter at compact guide resolution.
    let refined_matte = matte_map.map(|raw| {
        let guide = downscale_rgb(&rgb, 1024);
        let small_m = raw.resize_bilinear(guide.width(), guide.height());
        let cleaned = cleanup_matte_morphology(&small_m, 0.002, 0.004);
        let radius = 3usize;
        let gf = guided_filter_color(&guide, &cleaned, radius, 5e-4);
        let mut blended = Vec::with_capacity(gf.data.len());
        for (&r, &g) in cleaned.data.iter().zip(gf.data.iter()) {
            let edge_w = (4.0 * r * (1.0 - r)).clamp(0.0, 1.0);
            blended.push((r * (1.0 - 0.55 * edge_w) + g * (0.55 * edge_w)).clamp(0.0, 1.0));
        }
        GrayMap::new(gf.width, gf.height, blended)
    });

    let matte_stats = refined_matte.as_ref().map(|m| MatteStats {
        subject_fraction: m.subject_fraction(0.5),
    });
    let depth_stats = depth_map.as_ref().map(|d| {
        let near = d.percentile(0.10);
        let mid = d.percentile(0.50);
        let far = d.percentile(0.90);
        DepthStats {
            near_p10: near,
            mid_p50: mid,
            far_p90: far,
            depth_span: (far - near).max(0.0),
        }
    });

    let plan: ResolvedPlan = solve(
        &recipe,
        &stats,
        matte_stats.as_ref(),
        depth_stats.as_ref(),
        no_blur,
    );

    if save_grade {
        let grade_path = out_path.with_extension("lightcraft.json");
        fs::write(
            &grade_path,
            serde_json::to_vec_pretty(&plan.lightcraft_settings)?,
        )?;
    }

    // Precompute compact region masks BEFORE dropping the full-res source buffer.
    let needed_regions = collect_needed_regions(&recipe.regions);
    let region_masks = if !needed_regions.is_empty() {
        Some(build_region_masks(
            &rgb,
            &src_hash,
            &needed_regions,
            refined_matte.as_ref(),
            depth_map.as_ref(),
            cache,
            scene_parser,
            face_parser,
        )?)
    } else {
        None
    };
    let debug_source = if debug {
        Some(downscale_rgb(&rgb, 512))
    } else {
        None
    };
    drop(rgb);

    let tmp_dir = tempfile::tempdir().context("failed to create temp working directory")?;
    let graded_png = tmp_dir.path().join("graded_16bit.png");
    backend.render_grade(src_path, &graded_png, &plan.lightcraft_settings)?;

    let mut final_f32 = F32Image::load_linear(&graded_png)?;
    let mut anti_halo_debug: Option<RgbImage> = None;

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

        if plan.lens_blur.use_depth_bands && depth_map.is_some() {
            let p_near = tmp_dir.path().join("blur_near.png");
            let p_mid = tmp_dir.path().join("blur_mid.png");
            let p_far = tmp_dir.path().join("blur_far.png");
            backend.render_lens_blur(&plate_path, &p_near, &plan.lens_blur, plan.lens_blur.radius * 0.35)?;
            backend.render_lens_blur(&plate_path, &p_mid, &plan.lens_blur, plan.lens_blur.radius * 0.70)?;
            backend.render_lens_blur(&plate_path, &p_far, &plan.lens_blur, plan.lens_blur.radius)?;

            let bg_near = F32Image::load_linear(&p_near)?;
            let bg_mid = F32Image::load_linear(&p_mid)?;
            let bg_far = F32Image::load_linear(&p_far)?;
            final_f32 = composite_subject_over_bg(
                &final_f32,
                &bg_near,
                Some(&bg_mid),
                Some(&bg_far),
                m,
                depth_map.as_ref(),
                &plan.separation,
            );
        } else {
            let p_blur = tmp_dir.path().join("blur_uniform.png");
            backend.render_lens_blur(&plate_path, &p_blur, &plan.lens_blur, plan.lens_blur.radius)?;
            let bg = F32Image::load_linear(&p_blur)?;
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

    // Optional per-region adjustments (sampled bilinearly from compact masks)
    let mut region_report = Vec::new();
    if let Some(ref masks) = region_masks {
        region_report = apply_region_adjustments(&mut final_f32, &recipe.regions, masks);
    }

    final_f32.save_with_format(&out_path, quality)?;

    let warnings = collect_warnings(&stats, refined_matte.as_ref(), &plan);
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

    if let Some(ref dbg_src) = debug_source {
        let debug_path = out_path.with_extension("debug.png");
        let final_rgb8 = downscale_rgb(&final_f32.to_rgb8(), 512);
        write_debug_contact_sheet(
            &debug_path,
            dbg_src,
            refined_matte.as_ref(),
            depth_map.as_ref(),
            anti_halo_debug.as_ref(),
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
        Ok((Recipe::load(p)?, format!("file: {}", p.display())))
    } else if let Some(dir) = auto_scene_dir {
        let recipes = load_recipe_dir(dir)?;
        let emb = load_scene_model(cfg)?
            .and_then(|mut m| m.embed(rgb).ok());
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
}
