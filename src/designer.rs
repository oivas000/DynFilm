use crate::analyze::SceneStats;
use crate::config::AppConfig;
use crate::recipe::{ContrastFeel, OpticsMode, Recipe, SplitTone, WbStrategy};
use anyhow::{Context, Result, bail};
use serde_json::{Value, json};
use std::fs;
use std::path::Path;
use std::time::Duration;

const DESIGN_SYSTEM_PROMPT: &str = "\
You are a colorist designing intent-based photography recipes for `dynfilm`.
Return ONLY a JSON object conforming strictly to the provided schema. No prose, no markdown fences.

Units and tasteful ranges (IMPORTANT):
- wb.max_shift_k is in KELVIN (typical 800 to 1800, NOT 1.2!).
- wb.bias_k is in KELVIN (typical -300 to +350, negative = cooler/blue, positive = warmer/amber).
- wb.strength is 0.0..1.0 (typical 0.35 to 0.75).
- tone.black_p05_target is 0.0..0.25 (typical 0.04 to 0.08; keep >= 0.04 to avoid crushed black patches!).
- tone.mid_p50_target is null or 0.15..0.80 (prefer null so each photo adapts automatically, or 0.42 to 0.55).
- tone.highlight_p995_ceiling is 0.65..1.0 (typical 0.88 to 0.94).
- tone.preserve_shadow_detail and dehaze_strength are 0.0..1.0 (typical 0.35 to 0.70 preserve_shadow_detail, 0.15 to 0.40 dehaze).
- color.clean_yellow_whites is 0.0..1.0 (typical 0.15 to 0.50).
- color.vibrance_boost is -50..80 (typical 15 to 45).
- color.shadow_split.hue / highlight_split.hue are degrees 0..360 (cool slate ~215, warm amber ~38).
- color.shadow_split.strength / highlight_split.strength are 0.0..1.0 (SUBTLE: typical 0.10 to 0.30).
- color.vignette is -60..20 (negative darkens edges, typical -12 to 0).
- separation.bg_exposure_ev is EV (0.0 unless the user explicitly asks for a darker/moodier background!).
- separation.bg_temp_shift_k is KELVIN (0.0 unless explicitly asked).
- separation.bg_sat_shift is -0.6..0.4 (MUST be >= 0.0 when user wants a vivid/saturated background, sky, or greenery; negative DESATURATES the background!).
- optics.mode: default to \"none\" (strength: 0.0) unless the user explicitly asks for bokeh, background blur, shallow depth of field, or portrait blur!
- optics.strength is 0.0..1.0 (soft bokeh ~0.45-0.60, strong ~0.70-0.85).
- optics.blades is 3..8 (natural round bokeh = 8).
- optics.blade_curvature is 0..100 (round = 85..95).
- optics.specular_threshold is 0.0..1.0 (typical 0.75 to 0.85).
- optics.specular_boost is 0.0..1.0 (typical 0.15 to 0.30).
- optics.hotspot_attenuation is 0.0..0.8 (typical 0.15 to 0.30).
- detail.grain_amount is 0..60 (subtle film = 4 to 12; 0 for clean digital).
- detail.clarity / texture are -40..60 (typical 0 to 15).
- detail.sharpen is 0..80 (typical 8 to 20).

Critical rules for `regions` (follow literally!):
- Use canonical keys ONLY: subject, background, near_bg, far_bg, sky, night_sky, clouds, water,
  foliage (use `foliage` for greenery/trees/grass/plants), mountain, sand, ground, buildings,
  vehicles, animals, food, lights, shadows, midtones, highlights, hotspots, whites,
  clothing, hat, hair, neck, face, skin, eyebrows, eyes, lips, mouth, teeth.
- Parameter MEANINGS (do NOT confuse them!):
  * `exposure_ev` (-2..2): brightness ONLY. NEVER set negative `exposure_ev` on `skin` just because the user asked for less saturation! Keep `skin.exposure_ev = 0.0` unless explicitly asked to darken skin.
  * `temp_shift_k` (-2000..2000): negative = COOLER/BLUE, positive = WARMER/YELLOW. (For bluer eyes or cooler sky use negative `temp_shift_k`, NEVER `tint_shift`!)
  * `tint_shift` (-60..60): negative = GREEN, positive = MAGENTA/PINK. Leave `0.0` unless fixing a green/magenta cast!
  * `sat_shift` (-1..1): positive = MORE saturated, negative = LESS saturated. Keep `skin.sat_shift` mild (`-0.08` to `0.0`) so skin never turns gray/dull!
  * `vibrance` (-1..1): selective saturation boost favoring muted tones (great for sky/foliage/clothing).
  * `whiten` (0..1): removes yellow cast and brightens (ideal for `teeth`: `0.35..0.60`).
  * Omit fields you don't need changed, or leave them at `0.0` (`strength: 1.0`).
- Match the user's intent directly! Do NOT copy negative `bg_sat_shift` or negative `bg_exposure_ev` when the user wants vibrant/saturated backgrounds, sky, or greenery.

Example (vivid colors, natural skin, bright teeth, crisp blue eyes):
{\"schema_version\":1,\"name\":\"Vivid Natural\",\"scene\":{\"tags\":[\"portrait\",\"outdoor\",\"vivid\"],\"description\":\"Vivid clothing, sky, and greenery with natural skin tones\"},\"wb\":{\"strategy\":\"auto_neutralize\",\"strength\":0.55,\"max_shift_k\":1200,\"bias_k\":0,\"bias_tint\":0},\"tone\":{\"black_p05_target\":0.05,\"mid_p50_target\":null,\"highlight_p995_ceiling\":0.92,\"contrast_feel\":\"balanced\",\"preserve_shadow_detail\":0.65,\"dehaze_strength\":0.25},\"color\":{\"protect_skin\":true,\"clean_yellow_whites\":0.35,\"vibrance_boost\":30,\"saturation_bias\":6,\"shadow_split\":{\"hue\":215,\"strength\":0.08,\"lum\":0},\"highlight_split\":{\"hue\":38,\"strength\":0.06,\"lum\":0},\"vignette\":-4},\"separation\":{\"bg_exposure_ev\":0.0,\"bg_temp_shift_k\":0,\"bg_sat_shift\":0.15},\"optics\":{\"mode\":\"none\",\"strength\":0.0,\"blades\":8,\"blade_curvature\":90,\"specular_threshold\":0.8,\"specular_boost\":0.2,\"hotspot_attenuation\":0.25,\"anti_halo\":true},\"detail\":{\"grain_amount\":0,\"clarity\":8,\"texture\":4,\"sharpen\":14},\"regions\":{\"clothing\":{\"sat_shift\":0.28,\"vibrance\":0.25},\"sky\":{\"temp_shift_k\":-260,\"sat_shift\":0.28,\"vibrance\":0.25,\"dehaze\":0.18},\"foliage\":{\"sat_shift\":0.32,\"vibrance\":0.25},\"skin\":{\"exposure_ev\":0.0,\"sat_shift\":-0.06,\"exclude\":\"teeth\"},\"teeth\":{\"whiten\":0.5,\"exposure_ev\":0.08},\"eyes\":{\"temp_shift_k\":-1200,\"sat_shift\":0.35,\"exposure_ev\":0.1,\"sharpen\":0.3}}}";

const REFINE_SYSTEM_PROMPT: &str = "\
You are a colorist editing an existing `dynfilm` recipe.
Return ONLY a minimal RFC 7396 JSON merge-patch object containing only the fields to change.
Do not return prose, markdown fences, or unchanged fields.";

/// Calls an OpenAI-compatible HTTP server at `cfg.llm_url` to design a recipe from text.
pub fn design_with_llm(cfg: &AppConfig, prompt: &str) -> Result<Recipe> {
    let payload = build_chat_payload(
        cfg.llm_model.as_deref(),
        DESIGN_SYSTEM_PROMPT,
        prompt,
        Some(Recipe::json_schema()),
    );
    let content = post_chat_completions(cfg, &payload)?;
    let json_val = extract_json_object(&content)
        .with_context(|| "LLM response did not contain a valid JSON recipe object")?;
    let mut recipe: Recipe = serde_json::from_value(json_val)
        .with_context(|| "LLM response JSON failed recipe deserialization")?;
    recipe.validate_and_clamp();
    Ok(recipe)
}

/// Calls an OpenAI-compatible HTTP server to produce a JSON patch refining `base`.
pub fn refine_with_llm(cfg: &AppConfig, base: &Recipe, change: &str) -> Result<Recipe> {
    let user_msg = format!(
        "Current recipe:\n{}\n\nRequested change:\n{}\n\nReturn only the JSON merge patch.",
        serde_json::to_string_pretty(base)?,
        change
    );
    let payload = build_chat_payload(
        cfg.llm_model.as_deref(),
        REFINE_SYSTEM_PROMPT,
        &user_msg,
        None,
    );
    let content = post_chat_completions(cfg, &payload)?;
    let patch = extract_json_object(&content)
        .with_context(|| "LLM response did not contain a valid JSON patch object")?;
    base.apply_json_patch(&patch)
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
}
