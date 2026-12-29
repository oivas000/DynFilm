use crate::analyze::SceneStats;
use crate::config::AppConfig;
use crate::recipe::{ContrastFeel, OpticsMode, Recipe, SplitTone, WbStrategy};
use anyhow::{Context, Result, bail};
use serde_json::{Value, json};
use std::fs;
use std::path::Path;
use std::time::Duration;

/// Single source of truth shared between `dynfilm design`, `dynfilm design --refine`,
/// and external AI assistants.
const RECIPE_GUIDE: &str = include_str!("../dynfilm-recipe.md");

fn design_system_prompt() -> String {
    format!(
        "You are a colorist designing intent-based photography recipes for `dynfilm`.\n\
Return ONLY a single JSON object conforming strictly to the provided schema. No prose, no markdown fences.\n\n\
{RECIPE_GUIDE}"
    )
}

fn refine_system_prompt() -> String {
    format!(
        "You are a colorist editing an existing `dynfilm` recipe.\n\
Return ONLY a minimal RFC 7396 JSON merge-patch object containing ONLY the fields that change.\n\
Do not return prose, markdown fences, or unchanged fields.\n\
Follow every unit, solver, parameter-meaning, and canonical region-key rule below:\n\n\
{RECIPE_GUIDE}"
    )
}

/// Calls an OpenAI-compatible HTTP server at `cfg.llm_url` to design a recipe from text.
pub fn design_with_llm(cfg: &AppConfig, prompt: &str) -> Result<(Recipe, Vec<String>)> {
    let sys = design_system_prompt();
    let payload = build_chat_payload(
        cfg.llm_model.as_deref(),
        &sys,
        prompt,
        Some(Recipe::json_schema()),
    );
    let content = post_chat_completions(cfg, &payload)?;
    let json_val = extract_json_object(&content)
        .with_context(|| "LLM response did not contain a valid JSON recipe object")?;
    let (recipe, mut warnings) = Recipe::from_value_with_notes(json_val)
        .with_context(|| "LLM response JSON failed recipe deserialization")?;
    warnings.extend(audit_recipe_for_prompt(&recipe, prompt));
    Ok((recipe, warnings))
}

/// Calls an OpenAI-compatible HTTP server to produce a JSON patch refining `base`.
pub fn refine_with_llm(
    cfg: &AppConfig,
    base: &Recipe,
    change: &str,
) -> Result<(Recipe, Vec<String>)> {
    let user_msg = format!(
        "Current recipe:\n{}\n\nRequested change:\n{}\n\nReturn only the JSON merge patch.",
        serde_json::to_string_pretty(base)?,
        change
    );
    let sys = refine_system_prompt();
    let payload = build_chat_payload(cfg.llm_model.as_deref(), &sys, &user_msg, None);
    let content = post_chat_completions(cfg, &payload)?;
    let patch = extract_json_object(&content)
        .with_context(|| "LLM response did not contain a valid JSON patch object")?;
    let mut updated = base.apply_json_patch(&patch)?;
    let mut warnings = updated.validate_and_report();
    warnings.extend(audit_recipe_for_prompt(&updated, change));
    Ok((updated, warnings))
}

/// Checks generated or refined recipes for common semantic contradictions against the prompt.
pub fn audit_recipe_for_prompt(recipe: &Recipe, prompt: &str) -> Vec<String> {
    let p = prompt.to_lowercase();
    let mut warnings = Vec::new();

    if recipe.tone.black_p05_target < 0.03 {
        warnings.push(format!(
            "tone.black_p05_target={:.3} is very low and may crush dark areas into black patches",
            recipe.tone.black_p05_target
        ));
    }

    let wants_vivid_bg = p.contains("background")
        || p.contains("sky")
        || p.contains("greenery")
        || p.contains("greenary")
        || p.contains("foliage")
        || p.contains("nature");
    let wants_saturated =
        p.contains("saturat") || p.contains("vivid") || p.contains("vibrant") || p.contains("pop");
    let wants_dull_bg = p.contains("muted background")
        || p.contains("desaturat")
        || p.contains("dark background")
        || p.contains("darker background");
    if wants_vivid_bg && wants_saturated && !wants_dull_bg && recipe.separation.bg_sat_shift < -0.05 {
        warnings.push(format!(
            "separation.bg_sat_shift={:.2} desaturates the background despite a vivid/saturated prompt",
            recipe.separation.bg_sat_shift
        ));
    }

    if let Some(skin) = recipe.regions.get("skin")
        && skin.exposure_ev < -0.10
        && !p.contains("darker skin")
        && !p.contains("darken skin")
    {
        warnings.push(format!(
            "regions.skin.exposure_ev={:.2} darkens skin; keep 0.0 if you only wanted milder saturation",
            skin.exposure_ev
        ));
    }

    if let Some(eyes) = recipe.regions.get("eyes")
        && (p.contains("blue eye") || p.contains("cool eye"))
    {
        if eyes.tint_shift.abs() > 5.0 {
            warnings.push(format!(
                "regions.eyes.tint_shift={:.1} shifts green/magenta instead of blue; use negative temp_shift_k or target_color",
                eyes.tint_shift
            ));
        }
        if eyes.hue_shift.abs() > 5.0 {
            warnings.push(format!(
                "regions.eyes.hue_shift={:+.1} rotates brown/hazel eyes toward red/yellow instead of blue! Omit hue_shift and use target_color (e.g. \"#2f7ee8\") or negative temp_shift_k",
                eyes.hue_shift
            ));
        }
    }

    if let Some(lips) = recipe.regions.get("lips")
        && (p.contains("pink lip") || p.contains("rose lip") || p.contains("magenta lip"))
        && lips.hue_shift > 15.0
    {
        warnings.push(format!(
            "regions.lips.hue_shift={:+.1} rotates red lips toward yellow/green! Use negative hue_shift (-20..-35) and/or positive tint_shift for pink",
            lips.hue_shift
        ));
    }

    if let Some(hair) = recipe.regions.get("hair")
        && p.contains("black hair")
        && hair.temp_shift_k < -800.0
    {
        warnings.push(format!(
            "regions.hair.temp_shift_k={:.0} tints hair blue instead of black; use sat_shift=-1.0 and negative exposure_ev",
            hair.temp_shift_k
        ));
    }

    let wants_blur = p.contains("bokeh")
        || p.contains("blur")
        || p.contains("depth of field")
        || p.contains("dof")
        || p.contains("shallow");
    if recipe.optics.mode != OpticsMode::None && !wants_blur {
        warnings.push(format!(
            "optics.mode={:?} enables bokeh even though the prompt did not request blur",
            recipe.optics.mode
        ));
    }

    warnings
}

fn build_chat_payload(
    model: Option<&str>,
    system: &str,
    user: &str,
    schema: Option<Value>,
) -> Value {
    let mut body = json!({
        "temperature": 0.25,
        "messages": [
            { "role": "system", "content": system },
            { "role": "user", "content": user }
        ]
    });
    if let Some(m) = model {
        body["model"] = json!(m);
    }
    if let Some(s) = schema {
        body["response_format"] = json!({
            "type": "json_schema",
            "json_schema": {
                "name": "dynfilm_recipe",
                "strict": true,
                "schema": s
            }
        });
    } else {
        body["response_format"] = json!({ "type": "json_object" });
    }
    body
}

fn post_chat_completions(cfg: &AppConfig, payload: &Value) -> Result<String> {
    let url = format!("{}/v1/chat/completions", cfg.llm_url);
    let agent = ureq::Agent::config_builder()
        .timeout_global(Some(Duration::from_secs(180)))
        .build()
        .new_agent();

    let mut resp = agent
        .post(&url)
        .send_json(payload)
        .map_err(|err| match err {
            ureq::Error::Io(_) | ureq::Error::HostNotFound | ureq::Error::ConnectionFailed => {
                anyhow::anyhow!(
                    "Could not connect to local LLM server at {}. Start an OpenAI-compatible server at that address (or set DYNFILM_LLM_URL / --llm-url), or pass --no-llm / --from-image.",
                    cfg.llm_url
                )
            }
            other => anyhow::anyhow!("LLM server request to {url} failed: {other}"),
        })?;

    let body: Value = resp
        .body_mut()
        .read_json()
        .context("failed to parse JSON response from LLM server")?;
    let content = body
        .pointer("/choices/0/message/content")
        .and_then(Value::as_str)
        .context("LLM server response missing choices[0].message.content")?;
    Ok(content.to_string())
}

fn extract_json_object(raw: &str) -> Result<Value> {
    let trimmed = raw.trim();
    // Strip optional <think>...</think> reasoning blocks if returned by a model.
    let without_think = if let Some(end) = trimmed.rfind("</think>") {
        trimmed[end + "</think>".len()..].trim()
    } else {
        trimmed
    };
    let unfenced = without_think
        .strip_prefix("```json")
        .or_else(|| without_think.strip_prefix("```"))
        .map(|s| s.trim_start())
        .and_then(|s| s.strip_suffix("```"))
        .unwrap_or(without_think)
        .trim();

    if let Ok(v) = serde_json::from_str::<Value>(unfenced)
        && v.is_object()
    {
        return Ok(v);
    }
    let start = unfenced
        .find('{')
        .context("no opening `{` found in response")?;
    let end = unfenced
        .rfind('}')
        .context("no closing `}` found in response")?;
    if end < start {
        bail!("malformed JSON braces in response");
    }
    let slice = &unfenced[start..=end];
    let v: Value = serde_json::from_str(slice).context("invalid JSON object in response")?;
    if !v.is_object() {
        bail!("extracted JSON value is not an object");
    }
    Ok(v)
}

/// Deterministic keyword-based recipe designer (`--no-llm`).
pub fn design_from_keywords(prompt: &str) -> Recipe {
    let p = prompt.to_lowercase();
    let mut r = Recipe::default();
    r.name = title_from_prompt(prompt);
    r.scene.description = prompt.trim().to_string();
    r.scene.tags.clear();

    if p.contains("night") || p.contains("dark") || p.contains("noir") {
        r.scene.tags.push("night".to_string());
        r.tone.black_p05_target = 0.03;
        r.tone.mid_p50_target = Some(0.32);
        r.tone.highlight_p995_ceiling = 0.88;
        r.tone.contrast_feel = ContrastFeel::Punchy;
        r.separation.bg_exposure_ev = -0.18;
        r.color.vignette = -12.0;
    }
    if p.contains("editorial") || p.contains("slate") || p.contains("cinematic") {
        r.scene.tags.push("editorial".to_string());
        r.color.shadow_split = SplitTone {
            hue: 215.0,
            strength: 0.35,
            lum: 0.0,
        };
        r.color.highlight_split = SplitTone {
            hue: 38.0,
            strength: 0.16,
            lum: 0.0,
        };
        r.tone.contrast_feel = ContrastFeel::Punchy;
    }
    if p.contains("warm") || p.contains("golden") || p.contains("sunset") || p.contains("amber") {
        r.scene.tags.push("warm".to_string());
        r.wb.strategy = WbStrategy::PreserveMood;
        r.wb.bias_k = 350.0;
        r.wb.strength = 0.35;
        r.color.clean_yellow_whites = 0.10;
        r.color.highlight_split = SplitTone {
            hue: 40.0,
            strength: 0.28,
            lum: 0.0,
        };
    }
    if p.contains("cool") || p.contains("crisp") || p.contains("blue") || p.contains("clean") {
        r.scene.tags.push("cool".to_string());
        r.wb.bias_k = -220.0;
        r.color.clean_yellow_whites = 0.50;
        r.color.shadow_split = SplitTone {
            hue: 210.0,
            strength: 0.26,
            lum: 0.0,
        };
        r.separation.bg_temp_shift_k = -220.0;
    }
    if p.contains("film") || p.contains("analog") || p.contains("kodak") || p.contains("vintage") {
        r.scene.tags.push("film".to_string());
        r.detail.grain_amount = 14.0;
        r.tone.black_p05_target = 0.06;
        r.tone.contrast_feel = ContrastFeel::Soft;
    }
    if p.contains("moody") || p.contains("dramatic") {
        r.scene.tags.push("moody".to_string());
        r.tone.contrast_feel = ContrastFeel::Dramatic;
        r.color.saturation_bias = -10.0;
        r.color.vignette = -18.0;
        r.separation.bg_exposure_ev = -0.25;
    }
    if p.contains("pastel") || p.contains("airy") || p.contains("soft") || p.contains("matte") {
        r.scene.tags.push("soft".to_string());
        r.tone.contrast_feel = ContrastFeel::Soft;
        r.tone.black_p05_target = 0.08;
        r.tone.mid_p50_target = Some(0.55);
        r.color.vibrance_boost = 10.0;
    }
    if p.contains("bokeh") || p.contains("portrait") {
        r.scene.tags.push("portrait".to_string());
        r.optics.mode = OpticsMode::DepthBokeh;
        r.optics.strength = 0.78;
        r.color.protect_skin = true;
    }
    if p.contains("sharp") || p.contains("landscape") || p.contains("no blur") {
        r.scene.tags.push("landscape".to_string());
        r.optics.mode = OpticsMode::None;
        r.optics.strength = 0.0;
        r.detail.clarity = 16.0;
    }
    if p.contains("bw") || p.contains("black and white") || p.contains("monochrome") {
        r.scene.tags.push("monochrome".to_string());
        r.color.saturation_bias = -100.0;
        r.color.vibrance_boost = 0.0;
        r.tone.contrast_feel = ContrastFeel::Dramatic;
    }

    r.validate_and_clamp();
    r
}

/// Pure-Rust starter recipe extracted from a reference image's measured statistics.
pub fn design_from_image_stats(name: &str, stats: &SceneStats) -> Recipe {
    let mut r = Recipe::default();
    r.name = name.to_string();
    r.scene.description = format!(
        "Extracted from reference ({}x{}, p50={:.2}, sat={:.2})",
        stats.width, stats.height, stats.luma.p50, stats.mean_saturation
    );
    r.scene.tags = vec![if stats.is_low_key { "night" } else { "daylight" }.to_string()];

    r.tone.black_p05_target = stats.luma.p05.clamp(0.01, 0.16);
    r.tone.mid_p50_target = Some(stats.luma.p50.clamp(0.24, 0.68));
    r.tone.highlight_p995_ceiling = stats.luma.p995.clamp(0.78, 0.98);
    let span = stats.luma.p95 - stats.luma.p05;
    r.tone.contrast_feel = if span < 0.45 {
        ContrastFeel::Soft
    } else if span > 0.78 {
        ContrastFeel::Punchy
    } else {
        ContrastFeel::Balanced
    };

    // Preserve the reference photo's overall temperature mood gently.
    let warmth = stats.color_cast.r_over_g - stats.color_cast.b_over_g;
    if warmth.abs() > 0.06 {
        r.wb.strategy = WbStrategy::PreserveMood;
        r.wb.bias_k = (warmth * 900.0).clamp(-700.0, 700.0);
        if warmth > 0.08 {
            r.color.highlight_split = SplitTone {
                hue: 38.0,
                strength: (warmth * 0.6).clamp(0.10, 0.35),
                lum: 0.0,
            };
            r.color.clean_yellow_whites = 0.15;
            r.scene.tags.push("warm".to_string());
        } else {
            r.color.shadow_split = SplitTone {
                hue: 215.0,
                strength: ((-warmth) * 0.6).clamp(0.10, 0.35),
                lum: 0.0,
            };
            r.scene.tags.push("cool".to_string());
        }
    }

    r.color.vibrance_boost = ((stats.mean_saturation - 0.25) * 90.0).clamp(-20.0, 45.0);
    r.color.protect_skin = stats.skin_fraction > 0.02;
    r.validate_and_clamp();
    r
}

/// Loads all `.dynfilm`, `.json`, and `.toml` recipes inside `dir`.
pub fn load_recipe_dir(dir: &Path) -> Result<Vec<(String, Recipe)>> {
    let mut recipes = Vec::new();
    for entry in fs::read_dir(dir)
        .with_context(|| format!("failed to read recipes directory {}", dir.display()))?
    {
        let path = entry?.path();
        if !path.is_file() {
            continue;
        }
        let ext = path
            .extension()
            .and_then(|e| e.to_str())
            .map(|s| s.to_ascii_lowercase())
            .unwrap_or_default();
        if matches!(ext.as_str(), "dynfilm" | "json" | "toml") {
            let label = path
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("recipe")
                .to_string();
            let recipe = Recipe::load(&path)?;
            recipes.push((label, recipe));
        }
    }
    if recipes.is_empty() {
        bail!("no recipes (.dynfilm/.json/.toml) found in {}", dir.display());
    }
    recipes.sort_by(|a, b| a.0.cmp(&b.0));
    Ok(recipes)
}

/// Matches a photo to the best recipe(s) in `recipes` using scene embeddings if present,
/// otherwise falling back to deterministic tone/mood tag heuristics.
pub fn select_auto_recipe(
    recipes: &[(String, Recipe)],
    scene_stats: &SceneStats,
    photo_embedding: Option<&[f32]>,
) -> (Recipe, String) {
    // 1. Try embedding cosine similarity when both photo and at least one recipe have vectors.
    if let Some(emb) = photo_embedding {
        let mut scored: Vec<(f32, usize)> = recipes
            .iter()
            .enumerate()
            .filter_map(|(i, (_, r))| {
                let re = r.scene.embedding.as_ref()?;
                if re.len() == emb.len() && !emb.is_empty() {
                    Some((cosine_similarity(emb, re), i))
                } else {
                    None
                }
            })
            .collect();
        if !scored.is_empty() {
            scored.sort_by(|a, b| b.0.total_cmp(&a.0));
            let (s1, i1) = scored[0];
            if scored.len() >= 2 && (s1 - scored[1].0) < 0.06 {
                let (_, i2) = scored[1];
                let w = 0.65;
                let blended = recipes[i1].1.blend(&recipes[i2].1, w);
                return (
                    blended,
                    format!(
                        "embedding blend: {} ({:.2}) + {} ({:.2})",
                        recipes[i1].0, s1, recipes[i2].0, scored[1].0
                    ),
                );
            }
            return (
                recipes[i1].1.clone(),
                format!("embedding match: {} ({:.2})", recipes[i1].0, s1),
            );
        }
    }

    // 2. Deterministic heuristic fallback based on scene stats + recipe tags.
    let warmth = scene_stats.color_cast.r_over_g - scene_stats.color_cast.b_over_g;
    let mut best_idx = 0usize;
    let mut best_score = f32::NEG_INFINITY;
    for (i, (_, r)) in recipes.iter().enumerate() {
        let mut score = 0.0f32;
        for tag in &r.scene.tags {
            match tag.as_str() {
                "night" | "dark" | "low-key" if scene_stats.is_low_key => score += 2.2,
                "daylight" | "bright" | "outdoor" if !scene_stats.is_low_key => score += 1.8,
                "warm" | "golden" | "sunset" if warmth > 0.06 => score += 1.6,
                "cool" | "slate" | "crisp" if warmth < -0.02 || scene_stats.is_low_key => {
                    score += 1.2
                }
                "portrait" if scene_stats.skin_fraction > 0.04 => score += 1.4,
                "general" => score += 0.5,
                _ => {}
            }
        }
        // Prefer recipes whose target median sits near photo's measured median.
        if let Some(mid) = r.tone.mid_p50_target {
            score -= (mid - scene_stats.luma.p50).abs() * 2.0;
        }
        if score > best_score {
            best_score = score;
            best_idx = i;
        }
    }
    (
        recipes[best_idx].1.clone(),
        format!("scene heuristic match: {} (score {:.2})", recipes[best_idx].0, best_score),
    )
}

fn cosine_similarity(a: &[f32], b: &[f32]) -> f32 {
    let mut dot = 0.0f32;
    let mut na = 0.0f32;
    let mut nb = 0.0f32;
    for (&x, &y) in a.iter().zip(b.iter()) {
        dot += x * y;
        na += x * x;
        nb += y * y;
    }
    let denom = (na * nb).sqrt();
    if denom < 1e-8 { 0.0 } else { dot / denom }
}

fn title_from_prompt(prompt: &str) -> String {
    let words: Vec<String> = prompt
        .split_whitespace()
        .take(5)
        .map(|w| {
            let clean: String = w.chars().filter(|c| c.is_alphanumeric() || *c == '-').collect();
            let mut chars = clean.chars();
            match chars.next() {
                Some(first) => first.to_uppercase().collect::<String>() + chars.as_str(),
                None => String::new(),
            }
        })
        .filter(|w| !w.is_empty())
        .collect();
    if words.is_empty() {
        "Custom Look".to_string()
    } else {
        words.join(" ")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keyword_designer_sets_expected_night_editorial_intent() {
        let r = design_from_keywords("night editorial portrait with strong bokeh");
        assert!(r.scene.tags.contains(&"night".to_string()));
        assert!(r.scene.tags.contains(&"editorial".to_string()));
        assert!(r.scene.tags.contains(&"portrait".to_string()));
        assert_eq!(r.optics.mode, OpticsMode::DepthBokeh);
        assert!(r.optics.strength > 0.7);
    }

    #[test]
    fn extracts_json_from_thinking_and_fences() {
        let raw = "<think>planning...</think>\n```json\n{\"name\": \"Slate\"}\n```";
        let v = extract_json_object(raw).unwrap();
        assert_eq!(v["name"], "Slate");
    }

    #[test]
    fn unreachable_llm_returns_generic_error_without_specific_server_or_model_names() {
        let cfg = AppConfig::load(Some("http://127.0.0.1:1"), None);
        let err = design_with_llm(&cfg, "warm sunset").unwrap_err().to_string();
        assert!(err.contains("Could not connect to local LLM server"));
        assert!(!err.to_lowercase().contains("llama"));
        assert!(!err.to_lowercase().contains("qwen"));
    }

    #[test]
    fn audit_flags_semantic_contradictions() {
        let mut r = Recipe::default();
        r.tone.black_p05_target = 0.01;
        r.separation.bg_sat_shift = -0.2;
        r.optics.mode = OpticsMode::DepthBokeh;
        r.regions.insert(
            "skin".to_string(),
            crate::recipe::RegionRule {
                exposure_ev: -0.4,
                ..Default::default()
            },
        );
        r.regions.insert(
            "eyes".to_string(),
            crate::recipe::RegionRule {
                tint_shift: 20.0,
                ..Default::default()
            },
        );
        let warnings = audit_recipe_for_prompt(
            &r,
            "high saturated background and sky, natural skin tone, blue eyes",
        );
        assert!(warnings.len() >= 5, "got warnings: {warnings:?}");
    }
}
