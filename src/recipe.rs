use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

pub const CURRENT_SCHEMA_VERSION: u32 = 1;

const KNOWN_TOP_LEVEL_KEYS: &[&str] = &[
    "schema_version",
    "name",
    "scene",
    "wb",
    "tone",
    "color",
    "separation",
    "optics",
    "detail",
    "regions",
];

/// Returns the recipe name derived from a file path's stem (filename without extension).
pub fn recipe_name_from_path(path: &Path) -> Option<String> {
    let stem = path.file_stem()?.to_str()?.trim();
    if stem.is_empty() {
        None
    } else {
        Some(stem.chars().take(80).collect())
    }
}

/// Migrates a raw recipe JSON object sequentially to `CURRENT_SCHEMA_VERSION`.
/// Returns `(original_version, notes)`.
///
/// Backward-compatibility contract:
/// - Recipes missing `schema_version` are treated as legacy `v0` and upgraded to `v1`.
/// - Future releases bump `CURRENT_SCHEMA_VERSION` and append a `vN -> v{N+1}` step here.
/// - Recipes declaring a version newer than `CURRENT_SCHEMA_VERSION` fail with an upgrade hint.
pub fn migrate_recipe_json(value: &mut Value) -> Result<(u32, Vec<String>)> {
    let obj = value
        .as_object_mut()
        .context("recipe root must be a JSON/TOML object")?;
    let orig_version = match obj.get("schema_version") {
        None | Some(Value::Null) => 0u32,
        Some(v) => {
            let num = v
                .as_u64()
                .context("`schema_version` must be a non-negative integer")?;
            u32::try_from(num).context("`schema_version` is out of supported range")?
        }
    };
    if orig_version > CURRENT_SCHEMA_VERSION {
        bail!(
            "recipe requires schema_version {orig_version}, but this version of dynfilm supports up to v{CURRENT_SCHEMA_VERSION} — please upgrade dynfilm"
        );
    }

    let mut notes = Vec::new();
    let mut version = orig_version;
    while version < CURRENT_SCHEMA_VERSION {
        match version {
            0 => {
                notes.push(format!(
                    "upgraded legacy unversioned recipe (schema v0) -> v{CURRENT_SCHEMA_VERSION}"
                ));
            }
            other => bail!("no migration path registered from schema v{other}"),
        }
        version += 1;
    }
    obj.insert("schema_version".to_string(), json!(CURRENT_SCHEMA_VERSION));
    Ok((orig_version, notes))
}

/// Reports unknown top-level keys so forward-compatible future fields warn instead of failing.
pub fn detect_unknown_top_level_keys(value: &Value) -> Vec<String> {
    let Some(obj) = value.as_object() else {
        return Vec::new();
    };
    let mut warnings = Vec::new();
    for key in obj.keys() {
        if !KNOWN_TOP_LEVEL_KEYS.contains(&key.as_str()) {
            warnings.push(format!(
                "ignoring unknown top-level field `{key}` (recipe may target a newer dynfilm version)"
            ));
        }
    }
    warnings
}

pub const CANONICAL_REGION_KEYS: &[&str] = &[
    "background",
    "far_bg",
    "near_bg",
    "sky",
    "night_sky",
    "clouds",
    "water",
    "foliage",
    "mountain",
    "sand",
    "ground",
    "buildings",
    "vehicles",
    "animals",
    "food",
    "lights",
    "shadows",
    "midtones",
    "highlights",
    "hotspots",
    "whites",
    "subject",
    "clothing",
    "hat",
    "hair",
    "neck",
    "face",
    "skin",
    "eyebrows",
    "eyes",
    "lips",
    "mouth",
    "teeth",
];

/// Normalizes a region key or common synonym into its canonical key, or `None` if unknown.
pub fn canonicalize_region_key(raw: &str) -> Option<&'static str> {
    let norm = raw.trim().to_ascii_lowercase().replace(['-', ' '], "_");
    let key = match norm.as_str() {
        "bg" | "back_ground" => "background",
        "fg" | "foreground" | "main_subject" | "person" => "subject",
        "far_background" | "distant_bg" => "far_bg",
        "near_background" => "near_bg",
        "nightsky" | "dark_sky" => "night_sky",
        "cloud" => "clouds",
        "greenery" | "greenary" | "trees" | "tree" | "plants" | "plant" | "grass" | "leaves"
        | "nature" | "vegetation" => "foliage",
        "mountains" | "hill" | "hills" | "rock" | "rocks" => "mountain",
        "beach" | "desert" => "sand",
        "road" | "street" | "sidewalk" | "path" | "earth" | "dirt" => "ground",
        "building" | "architecture" | "house" | "houses" => "buildings",
        "vehicle" | "car" | "cars" | "bus" | "truck" | "bike" | "boat" => "vehicles",
        "animal" | "pet" | "pets" | "dog" | "cat" => "animals",
        "light" | "lamp" | "lamps" | "streetlight" => "lights",
        "shadow" => "shadows",
        "midtone" => "midtones",
        "highlight" => "highlights",
        "hotspot" => "hotspots",
        "white" | "cream" | "creams" => "whites",
        "cloth" | "cloths" | "clothes" | "shirt" | "dress" | "jacket" | "coat" | "outfit"
        | "apparel" => "clothing",
        "hats" | "cap" | "headwear" => "hat",
        "hairs" => "hair",
        "faces" | "head" => "face",
        "skin_tone" | "skintone" | "skin_tones" => "skin",
        "eyebrow" | "brow" | "brows" => "eyebrows",
        "eye" | "iris" => "eyes",
        "lip" => "lips",
        "inner_mouth" => "mouth",
        "tooth" | "smile" => "teeth",
        other => other,
    };
    CANONICAL_REGION_KEYS.iter().copied().find(|&k| k == key)
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct Recipe {
    pub schema_version: u32,
    pub name: String,
    pub scene: SceneMeta,
    pub wb: WbRecipe,
    pub tone: ToneRecipe,
    pub color: ColorRecipe,
    pub separation: SeparationRecipe,
    pub optics: OpticsRecipe,
    pub detail: DetailRecipe,
    /// Optional region-specific adjustments keyed by semantic/tonal region name
    /// (e.g. `subject`, `face`, `skin`, `teeth`, `sky`, `night_sky`, `water`, `foliage`).
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub regions: BTreeMap<String, RegionRule>,
}

impl Default for Recipe {
    fn default() -> Self {
        Self {
            schema_version: CURRENT_SCHEMA_VERSION,
            name: "Balanced Adaptive".to_string(),
            scene: SceneMeta::default(),
            wb: WbRecipe::default(),
            tone: ToneRecipe::default(),
            color: ColorRecipe::default(),
            separation: SeparationRecipe::default(),
            optics: OpticsRecipe::default(),
            detail: DetailRecipe::default(),
            regions: BTreeMap::new(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct SceneMeta {
    pub tags: Vec<String>,
    pub description: String,
    /// Optional normalized embedding vector generated offline by a scene encoder.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub embedding: Option<Vec<f32>>,
}

impl Default for SceneMeta {
    fn default() -> Self {
        Self {
            tags: vec!["general".to_string()],
            description: "General adaptive photographic look".to_string(),
            embedding: None,
        }
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Default)]
#[serde(rename_all = "snake_case")]
pub enum WbStrategy {
    #[default]
    AutoNeutralize,
    PreserveMood,
    FixedOffset,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct WbRecipe {
    pub strategy: WbStrategy,
    /// How strongly to correct detected color cast (`0.0..=1.0`).
    pub strength: f32,
    /// Maximum allowed Kelvin shift (`0.0..=4000.0`).
    pub max_shift_k: f32,
    /// Deliberate warmth/coolness bias applied after neutralization (`-2000.0..=2000.0`).
    pub bias_k: f32,
    /// Deliberate tint bias (`-60.0..=60.0`).
    pub bias_tint: f32,
}

impl Default for WbRecipe {
    fn default() -> Self {
        Self {
            strategy: WbStrategy::AutoNeutralize,
            strength: 0.55,
            max_shift_k: 1400.0,
            bias_k: 0.0,
            bias_tint: 0.0,
        }
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Default)]
#[serde(rename_all = "snake_case")]
pub enum ContrastFeel {
    Flat,
    Soft,
    #[default]
    Balanced,
    Punchy,
    Dramatic,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct ToneRecipe {
    /// Target luminance at the 5th percentile (`0.0..=0.25`).
    pub black_p05_target: f32,
    /// Target median luminance (`0.15..=0.80`), optional override.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub mid_p50_target: Option<f32>,
    /// Ceiling luminance for the 99.5th percentile (`0.65..=1.0`).
    pub highlight_p995_ceiling: f32,
    pub contrast_feel: ContrastFeel,
    /// How aggressively to protect shadow detail (`0.0..=1.0`).
    pub preserve_shadow_detail: f32,
    /// Strength of haze/dehaze removal when lifted shadows are detected (`0.0..=1.0`).
    pub dehaze_strength: f32,
}

impl Default for ToneRecipe {
    fn default() -> Self {
        Self {
            black_p05_target: 0.04,
            mid_p50_target: None,
            highlight_p995_ceiling: 0.90,
            contrast_feel: ContrastFeel::Balanced,
            preserve_shadow_detail: 0.55,
            dehaze_strength: 0.35,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct SplitTone {
    /// Hue in degrees (`0.0..=360.0`).
    pub hue: f32,
    /// Normalized strength (`0.0..=1.0`).
    pub strength: f32,
    /// Optional luminance shift (`-100.0..=100.0`).
    pub lum: f32,
}

impl Default for SplitTone {
    fn default() -> Self {
        Self {
            hue: 0.0,
            strength: 0.0,
            lum: 0.0,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct ColorRecipe {
    pub protect_skin: bool,
    /// Reduces yellow-tinted white/cream cast (`0.0..=1.0`).
    pub clean_yellow_whites: f32,
    /// Vibrance boost (`-50.0..=80.0`).
    pub vibrance_boost: f32,
    /// Global saturation delta (`-100.0..=50.0`).
    pub saturation_bias: f32,
    pub shadow_split: SplitTone,
    pub highlight_split: SplitTone,
    /// Optional vignette strength (`-60.0..=20.0`, negative darkens edges).
    pub vignette: f32,
}

impl Default for ColorRecipe {
    fn default() -> Self {
        Self {
            protect_skin: true,
            clean_yellow_whites: 0.30,
            vibrance_boost: 18.0,
            saturation_bias: 0.0,
            shadow_split: SplitTone::default(),
            highlight_split: SplitTone::default(),
            vignette: 0.0,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct SeparationRecipe {
    /// Exposure shift on background relative to subject (`-2.0..=1.0` EV).
    pub bg_exposure_ev: f32,
    /// Temperature shift on background relative to subject (`-2000.0..=2000.0` K).
    pub bg_temp_shift_k: f32,
    /// Saturation multiplier delta for background (`-0.6..=0.4`).
    pub bg_sat_shift: f32,
}

impl Default for SeparationRecipe {
    fn default() -> Self {
        Self {
            bg_exposure_ev: 0.0,
            bg_temp_shift_k: 0.0,
            bg_sat_shift: 0.0,
        }
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Default)]
#[serde(rename_all = "snake_case")]
pub enum OpticsMode {
    #[default]
    None,
    UniformBokeh,
    DepthBokeh,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct OpticsRecipe {
    pub mode: OpticsMode,
    /// Normalized blur strength (`0.0..=1.0`).
    pub strength: f32,
    /// Aperture blade count (`3..=8`, mapped to PhotoCraft aperture shape).
    pub blades: u8,
    /// Aperture blade curvature (`0.0..=100.0`).
    pub blade_curvature: f32,
    /// Specular highlight threshold (`0.0..=1.0`).
    pub specular_threshold: f32,
    /// Specular highlight boost (`0.0..=1.0`).
    pub specular_boost: f32,
    /// Pre-blur hotspot attenuation on background plate (`0.0..=0.8`).
    pub hotspot_attenuation: f32,
    pub anti_halo: bool,
}

impl Default for OpticsRecipe {
    fn default() -> Self {
        Self {
            mode: OpticsMode::None,
            strength: 0.0,
            blades: 8,
            blade_curvature: 90.0,
            specular_threshold: 0.78,
            specular_boost: 0.22,
            hotspot_attenuation: 0.22,
            anti_halo: true,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct DetailRecipe {
    /// Mild film grain amount (`0.0..=60.0`).
    pub grain_amount: f32,
    /// Clarity / micro-contrast (`-40.0..=60.0`).
    pub clarity: f32,
    /// Texture adjustment (`-40.0..=60.0`).
    pub texture: f32,
    /// Output sharpening amount (`0.0..=80.0`).
    pub sharpen: f32,
}

impl Default for DetailRecipe {
    fn default() -> Self {
        Self {
            grain_amount: 0.0,
            clarity: 8.0,
            texture: 4.0,
            sharpen: 12.0,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct RegionRule {
    /// Relative exposure shift in EV (`-2.0..=2.0`).
    pub exposure_ev: f32,
    /// Color temperature shift in Kelvin (`-2000.0..=2000.0`).
    pub temp_shift_k: f32,
    /// Green/magenta tint shift (`-60.0..=60.0`).
    pub tint_shift: f32,
    /// Relative saturation delta (`-1.0..=1.0`, `-1.0` = grayscale).
    pub sat_shift: f32,
    /// Selective saturation boost favoring less-saturated pixels (`-1.0..=1.0`).
    pub vibrance: f32,
    /// Hue rotation in degrees (`-60.0..=60.0`).
    pub hue_shift: f32,
    /// Local linear contrast shift (`-0.6..=0.8`).
    pub contrast: f32,
    /// Gentle haze/black-floor tightening (`0.0..=0.8`).
    pub dehaze: f32,
    /// Mid-frequency micro-contrast (`-0.6..=0.8`).
    pub clarity: f32,
    /// Fine-detail unsharp sharpening (`0.0..=1.0`).
    pub sharpen: f32,
    /// Removes yellow cast and gently lifts luminance (`0.0..=1.0`, ideal for `teeth` and `whites`).
    pub whiten: f32,
    /// Edge-preserving surface smoothing (`0.0..=1.0`, ideal for natural `skin` smoothing).
    pub smooth: f32,
    /// Optional absolute target color as hex (`"#rrggbb"`) blended using luminance-preserving
    /// Color mode (works identically regardless of the photo's starting hue).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub target_color: Option<String>,
    /// Blend strength toward `target_color` (`0.0..=1.0`).
    pub color_blend: f32,
    /// Overall blend opacity for this region rule (`0.0..=1.0`).
    pub strength: f32,
    /// Optional extra mask feather radius in pixels (`0.0..=24.0`).
    pub feather: f32,
    /// Optional mask to intersect with (e.g. `"subject"`, `"background"`, `"face"`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub intersect: Option<String>,
    /// Optional mask to subtract/exclude (e.g. `"teeth"`, `"eyes"`, `"skin"`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub exclude: Option<String>,
}

impl Default for RegionRule {
    fn default() -> Self {
        Self {
            exposure_ev: 0.0,
            temp_shift_k: 0.0,
            tint_shift: 0.0,
            sat_shift: 0.0,
            vibrance: 0.0,
            hue_shift: 0.0,
            contrast: 0.0,
            dehaze: 0.0,
            clarity: 0.0,
            sharpen: 0.0,
            whiten: 0.0,
            smooth: 0.0,
            target_color: None,
            color_blend: 0.0,
            strength: 1.0,
            feather: 0.0,
            intersect: None,
            exclude: None,
        }
    }
}

impl RegionRule {
    pub fn clamp(&mut self) {
        self.exposure_ev = finite_clamp(self.exposure_ev, -2.0, 2.0, 0.0);
        self.temp_shift_k = finite_clamp(self.temp_shift_k, -2000.0, 2000.0, 0.0);
        self.tint_shift = finite_clamp(self.tint_shift, -60.0, 60.0, 0.0);
        self.sat_shift = finite_clamp(self.sat_shift, -1.0, 1.0, 0.0);
        self.vibrance = finite_clamp(self.vibrance, -1.0, 1.0, 0.0);
        self.hue_shift = finite_clamp(self.hue_shift, -60.0, 60.0, 0.0);
        self.contrast = finite_clamp(self.contrast, -0.6, 0.8, 0.0);
        self.dehaze = finite_clamp(self.dehaze, 0.0, 0.8, 0.0);
        self.clarity = finite_clamp(self.clarity, -0.6, 0.8, 0.0);
        self.sharpen = finite_clamp(self.sharpen, 0.0, 1.0, 0.0);
        self.whiten = finite_clamp(self.whiten, 0.0, 1.0, 0.0);
        self.smooth = finite_clamp(self.smooth, 0.0, 1.0, 0.0);
        self.color_blend = finite_clamp(self.color_blend, 0.0, 1.0, 0.0);
        self.target_color = self
            .target_color
            .as_deref()
            .and_then(normalize_hex_color);
        if self.target_color.is_none() {
            self.color_blend = 0.0;
        }
        self.strength = finite_clamp(self.strength, 0.0, 1.0, 1.0);
        self.feather = finite_clamp(self.feather, 0.0, 24.0, 0.0);
        self.intersect = self
            .intersect
            .as_deref()
            .map(|s| s.trim().to_ascii_lowercase())
            .filter(|s| !s.is_empty());
        self.exclude = self
            .exclude
            .as_deref()
            .map(|s| s.trim().to_ascii_lowercase())
            .filter(|s| !s.is_empty());
    }

    pub fn is_noop(&self) -> bool {
        self.strength < 1e-4
            || (self.exposure_ev.abs() < 1e-4
                && self.temp_shift_k.abs() < 1.0
                && self.tint_shift.abs() < 0.1
                && self.sat_shift.abs() < 1e-4
                && self.vibrance.abs() < 1e-4
                && self.hue_shift.abs() < 0.05
                && self.contrast.abs() < 1e-4
                && self.dehaze < 1e-4
                && self.clarity.abs() < 1e-4
                && self.sharpen < 1e-4
                && self.whiten < 1e-4
                && self.smooth < 1e-4
                && (self.target_color.is_none() || self.color_blend < 1e-4))
    }

    pub fn blend(&self, other: &RegionRule, weight_self: f32) -> RegionRule {
        let w = weight_self.clamp(0.0, 1.0);
        let iw = 1.0 - w;
        let lerp = |a: f32, b: f32| a * w + b * iw;
        let mut r = RegionRule {
            exposure_ev: lerp(self.exposure_ev, other.exposure_ev),
            temp_shift_k: lerp(self.temp_shift_k, other.temp_shift_k),
            tint_shift: lerp(self.tint_shift, other.tint_shift),
            sat_shift: lerp(self.sat_shift, other.sat_shift),
            vibrance: lerp(self.vibrance, other.vibrance),
            hue_shift: lerp(self.hue_shift, other.hue_shift),
            contrast: lerp(self.contrast, other.contrast),
            dehaze: lerp(self.dehaze, other.dehaze),
            clarity: lerp(self.clarity, other.clarity),
            sharpen: lerp(self.sharpen, other.sharpen),
            whiten: lerp(self.whiten, other.whiten),
            smooth: lerp(self.smooth, other.smooth),
            target_color: if w >= 0.5 {
                self.target_color.clone()
            } else {
                other.target_color.clone()
            },
            color_blend: lerp(self.color_blend, other.color_blend),
            strength: lerp(self.strength, other.strength),
            feather: lerp(self.feather, other.feather),
            intersect: if w >= 0.5 {
                self.intersect.clone()
            } else {
                other.intersect.clone()
            },
            exclude: if w >= 0.5 {
                self.exclude.clone()
            } else {
                other.exclude.clone()
            },
        };
        r.clamp();
        r
    }
}

impl Recipe {
    /// Parses, migrates, and validates a recipe from a raw JSON/TOML `Value`.
    pub fn from_value_with_notes(mut value: Value) -> Result<(Self, Vec<String>)> {
        let (_, mut notes) = migrate_recipe_json(&mut value)?;
        notes.extend(detect_unknown_top_level_keys(&value));
        let mut recipe: Recipe = serde_json::from_value(value)
            .context("recipe failed schema validation after migration")?;
        notes.extend(recipe.validate_and_report());
        Ok((recipe, notes))
    }

    /// Loads a recipe from disk, migrating older schema versions and syncing `name`
    /// to the file's stem (filename without extension). Returns `(recipe, notes)`.
    pub fn load_with_notes(path: &Path) -> Result<(Self, Vec<String>)> {
        let raw = fs::read_to_string(path)
            .with_context(|| format!("failed to read recipe file {}", path.display()))?;
        let trimmed = raw.trim_start();
        let value: Value = if trimmed.starts_with('{')
            || path
                .extension()
                .and_then(|e| e.to_str())
                .is_some_and(|e| e.eq_ignore_ascii_case("json"))
        {
            serde_json::from_str(&raw)
                .with_context(|| format!("failed to parse JSON recipe {}", path.display()))?
        } else {
            let toml_val: toml::Value = toml::from_str(&raw)
                .with_context(|| format!("failed to parse TOML recipe {}", path.display()))?;
            serde_json::to_value(toml_val)
                .with_context(|| format!("failed to convert TOML recipe {}", path.display()))?
        };
        let (mut recipe, notes) = Self::from_value_with_notes(value)?;
        if let Some(stem) = recipe_name_from_path(path) {
            recipe.name = stem;
        }
        Ok((recipe, notes))
    }

    pub fn load(path: &Path) -> Result<Self> {
        let (recipe, _) = Self::load_with_notes(path)?;
        Ok(recipe)
    }

    pub fn save(&self, path: &Path) -> Result<()> {
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent)
                .with_context(|| format!("failed to create directory {}", parent.display()))?;
        }
        let mut clean = self.clone();
        if let Some(stem) = recipe_name_from_path(path) {
            clean.name = stem;
        }
        clean.schema_version = CURRENT_SCHEMA_VERSION;
        clean.validate_and_clamp();
        let is_toml = path
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("toml"));
        let encoded = if is_toml {
            toml::to_string_pretty(&clean).context("failed to serialize recipe as TOML")?
        } else {
            serde_json::to_string_pretty(&clean).context("failed to serialize recipe as JSON")?
        };
        fs::write(path, encoded)
            .with_context(|| format!("failed to write recipe file {}", path.display()))?;
        Ok(())
    }

    /// Clamps every numerical parameter into safe bounds and repairs malformed fields.
    pub fn validate_and_clamp(&mut self) {
        let _ = self.validate_and_report();
    }

    /// Clamps values, canonicalizes region keys, drops no-op/unknown regions, and returns warnings.
    pub fn validate_and_report(&mut self) -> Vec<String> {
        let mut warnings = Vec::new();
        self.schema_version = CURRENT_SCHEMA_VERSION;
        let trimmed_name = self.name.trim();
        if trimmed_name.is_empty() {
            self.name = "Untitled Look".to_string();
        } else {
            self.name = trimmed_name.chars().take(80).collect();
        }
        self.scene.tags = self
            .scene
            .tags
            .iter()
            .map(|t| t.trim().to_lowercase())
            .filter(|t| !t.is_empty())
            .take(12)
            .collect();
        if self.scene.tags.is_empty() {
            self.scene.tags.push("general".to_string());
        }

        self.wb.strength = finite_clamp(self.wb.strength, 0.0, 1.0, 0.55);
        self.wb.max_shift_k = finite_clamp(self.wb.max_shift_k, 0.0, 4000.0, 1400.0);
        self.wb.bias_k = finite_clamp(self.wb.bias_k, -2000.0, 2000.0, 0.0);
        self.wb.bias_tint = finite_clamp(self.wb.bias_tint, -60.0, 60.0, 0.0);

        self.tone.black_p05_target = finite_clamp(self.tone.black_p05_target, 0.0, 0.25, 0.04);
        self.tone.mid_p50_target = self
            .tone
            .mid_p50_target
            .map(|v| finite_clamp(v, 0.15, 0.80, 0.45));
        self.tone.highlight_p995_ceiling =
            finite_clamp(self.tone.highlight_p995_ceiling, 0.65, 1.0, 0.90);
        if self.tone.highlight_p995_ceiling <= self.tone.black_p05_target + 0.25 {
            self.tone.highlight_p995_ceiling = (self.tone.black_p05_target + 0.40).min(1.0);
        }
        self.tone.preserve_shadow_detail =
            finite_clamp(self.tone.preserve_shadow_detail, 0.0, 1.0, 0.55);
        self.tone.dehaze_strength = finite_clamp(self.tone.dehaze_strength, 0.0, 1.0, 0.35);

        self.color.clean_yellow_whites =
            finite_clamp(self.color.clean_yellow_whites, 0.0, 1.0, 0.30);
        self.color.vibrance_boost = finite_clamp(self.color.vibrance_boost, -50.0, 80.0, 18.0);
        self.color.saturation_bias = finite_clamp(self.color.saturation_bias, -100.0, 50.0, 0.0);
        self.color.shadow_split.hue = wrap_hue(self.color.shadow_split.hue);
        self.color.shadow_split.strength =
            finite_clamp(self.color.shadow_split.strength, 0.0, 1.0, 0.0);
        self.color.shadow_split.lum = finite_clamp(self.color.shadow_split.lum, -100.0, 100.0, 0.0);
        self.color.highlight_split.hue = wrap_hue(self.color.highlight_split.hue);
        self.color.highlight_split.strength =
            finite_clamp(self.color.highlight_split.strength, 0.0, 1.0, 0.0);
        self.color.highlight_split.lum =
            finite_clamp(self.color.highlight_split.lum, -100.0, 100.0, 0.0);
        self.color.vignette = finite_clamp(self.color.vignette, -60.0, 20.0, 0.0);

        self.separation.bg_exposure_ev =
            finite_clamp(self.separation.bg_exposure_ev, -2.0, 1.0, 0.0);
        self.separation.bg_temp_shift_k =
            finite_clamp(self.separation.bg_temp_shift_k, -2000.0, 2000.0, 0.0);
        self.separation.bg_sat_shift = finite_clamp(self.separation.bg_sat_shift, -0.6, 0.4, 0.0);

        self.optics.strength = finite_clamp(self.optics.strength, 0.0, 1.0, 0.0);
        if self.optics.mode == OpticsMode::None {
            self.optics.strength = 0.0;
        }
        self.optics.blades = self.optics.blades.clamp(3, 8);
        self.optics.blade_curvature = finite_clamp(self.optics.blade_curvature, 0.0, 100.0, 90.0);
        self.optics.specular_threshold =
            finite_clamp(self.optics.specular_threshold, 0.0, 1.0, 0.78);
        self.optics.specular_boost = finite_clamp(self.optics.specular_boost, 0.0, 1.0, 0.22);
        self.optics.hotspot_attenuation =
            finite_clamp(self.optics.hotspot_attenuation, 0.0, 0.8, 0.22);

        self.detail.grain_amount = finite_clamp(self.detail.grain_amount, 0.0, 60.0, 0.0);
        self.detail.clarity = finite_clamp(self.detail.clarity, -40.0, 60.0, 8.0);
        self.detail.texture = finite_clamp(self.detail.texture, -40.0, 60.0, 4.0);
        self.detail.sharpen = finite_clamp(self.detail.sharpen, 0.0, 80.0, 12.0);

        let mut normalized_regions = BTreeMap::new();
        for (k, mut rule) in std::mem::take(&mut self.regions) {
            let Some(canon) = canonicalize_region_key(&k) else {
                warnings.push(format!("dropped unknown region key `{k}`"));
                continue;
            };
            rule.clamp();
            if let Some(ref inter) = rule.intersect {
                match canonicalize_region_key(inter) {
                    Some(c) => rule.intersect = Some(c.to_string()),
                    None => {
                        warnings.push(format!(
                            "dropped unknown intersect key `{inter}` on region `{canon}`"
                        ));
                        rule.intersect = None;
                    }
                }
            }
            if let Some(ref excl) = rule.exclude {
                match canonicalize_region_key(excl) {
                    Some(c) => rule.exclude = Some(c.to_string()),
                    None => {
                        warnings.push(format!(
                            "dropped unknown exclude key `{excl}` on region `{canon}`"
                        ));
                        rule.exclude = None;
                    }
                }
            }
            if rule.is_noop() {
                warnings.push(format!("pruned no-op region `{canon}`"));
                continue;
            }
            if k != canon {
                warnings.push(format!("normalized region key `{k}` -> `{canon}`"));
            }
            normalized_regions.insert(canon.to_string(), rule);
        }
        self.regions = normalized_regions;
        warnings
    }

    /// Deep-merges a JSON patch (RFC 7396 merge-patch semantics) into this recipe and validates.
    pub fn apply_json_patch(&self, patch: &Value) -> Result<Self> {
        let mut base = serde_json::to_value(self).context("failed to serialize base recipe")?;
        if !patch.is_object() {
            bail!("recipe patch must be a JSON object");
        }
        merge_json(&mut base, patch);
        let (updated, _) = Self::from_value_with_notes(base)
            .context("patched recipe failed schema validation")?;
        Ok(updated)
    }

    /// Linearly blends two recipes using `weight` for `self` and `1.0 - weight` for `other`.
    pub fn blend(&self, other: &Recipe, weight: f32) -> Recipe {
        let w = weight.clamp(0.0, 1.0);
        let iw = 1.0 - w;
        let lerp = |a: f32, b: f32| a * w + b * iw;
        let mut out = if w >= 0.5 {
            self.clone()
        } else {
            other.clone()
        };
        out.name = format!("{} + {}", self.name, other.name);
        out.wb.strength = lerp(self.wb.strength, other.wb.strength);
        out.wb.max_shift_k = lerp(self.wb.max_shift_k, other.wb.max_shift_k);
        out.wb.bias_k = lerp(self.wb.bias_k, other.wb.bias_k);
        out.wb.bias_tint = lerp(self.wb.bias_tint, other.wb.bias_tint);
        out.tone.black_p05_target = lerp(self.tone.black_p05_target, other.tone.black_p05_target);
        out.tone.highlight_p995_ceiling = lerp(
            self.tone.highlight_p995_ceiling,
            other.tone.highlight_p995_ceiling,
        );
        out.tone.preserve_shadow_detail = lerp(
            self.tone.preserve_shadow_detail,
            other.tone.preserve_shadow_detail,
        );
        out.tone.dehaze_strength = lerp(self.tone.dehaze_strength, other.tone.dehaze_strength);
        out.color.clean_yellow_whites =
            lerp(self.color.clean_yellow_whites, other.color.clean_yellow_whites);
        out.color.vibrance_boost = lerp(self.color.vibrance_boost, other.color.vibrance_boost);
        out.color.saturation_bias = lerp(self.color.saturation_bias, other.color.saturation_bias);
        out.color.shadow_split.hue =
            lerp_hue(self.color.shadow_split.hue, other.color.shadow_split.hue, w);
        out.color.shadow_split.strength = lerp(
            self.color.shadow_split.strength,
            other.color.shadow_split.strength,
        );
        out.color.highlight_split.hue = lerp_hue(
            self.color.highlight_split.hue,
            other.color.highlight_split.hue,
            w,
        );
        out.color.highlight_split.strength = lerp(
            self.color.highlight_split.strength,
            other.color.highlight_split.strength,
        );
        out.color.vignette = lerp(self.color.vignette, other.color.vignette);
        out.separation.bg_exposure_ev =
            lerp(self.separation.bg_exposure_ev, other.separation.bg_exposure_ev);
        out.separation.bg_temp_shift_k = lerp(
            self.separation.bg_temp_shift_k,
            other.separation.bg_temp_shift_k,
        );
        out.separation.bg_sat_shift =
            lerp(self.separation.bg_sat_shift, other.separation.bg_sat_shift);
        out.optics.strength = lerp(self.optics.strength, other.optics.strength);
        out.optics.blade_curvature = lerp(self.optics.blade_curvature, other.optics.blade_curvature);
        out.optics.specular_threshold = lerp(
            self.optics.specular_threshold,
            other.optics.specular_threshold,
        );
        out.optics.specular_boost = lerp(self.optics.specular_boost, other.optics.specular_boost);
        out.optics.hotspot_attenuation = lerp(
            self.optics.hotspot_attenuation,
            other.optics.hotspot_attenuation,
        );
        out.detail.grain_amount = lerp(self.detail.grain_amount, other.detail.grain_amount);
        out.detail.clarity = lerp(self.detail.clarity, other.detail.clarity);
        out.detail.texture = lerp(self.detail.texture, other.detail.texture);
        out.detail.sharpen = lerp(self.detail.sharpen, other.detail.sharpen);
        let mut merged_regions = BTreeMap::new();
        for (k, a) in &self.regions {
            let b = other.regions.get(k).cloned().unwrap_or_default();
            merged_regions.insert(k.clone(), a.blend(&b, w));
        }
        for (k, b) in &other.regions {
            if !merged_regions.contains_key(k) {
                merged_regions.insert(k.clone(), RegionRule::default().blend(b, w));
            }
        }
        out.regions = merged_regions;
        out.validate_and_clamp();
        out
    }

    pub fn json_schema() -> Value {
        let region_ref_schema = json!({
            "anyOf": [{ "type": "string", "enum": CANONICAL_REGION_KEYS }, { "type": "null" }]
        });
        let regions_schema = json!({
            "type": "object",
            "propertyNames": { "enum": CANONICAL_REGION_KEYS },
            "additionalProperties": {
                "type": "object",
                "additionalProperties": false,
                "properties": {
                    "exposure_ev": { "type": "number", "minimum": -2.0, "maximum": 2.0 },
                    "temp_shift_k": { "type": "number", "minimum": -2000.0, "maximum": 2000.0 },
                    "tint_shift": { "type": "number", "minimum": -60.0, "maximum": 60.0 },
                    "sat_shift": { "type": "number", "minimum": -1.0, "maximum": 1.0 },
                    "vibrance": { "type": "number", "minimum": -1.0, "maximum": 1.0 },
                    "hue_shift": { "type": "number", "minimum": -60.0, "maximum": 60.0 },
                    "contrast": { "type": "number", "minimum": -0.6, "maximum": 0.8 },
                    "dehaze": { "type": "number", "minimum": 0.0, "maximum": 0.8 },
                    "clarity": { "type": "number", "minimum": -0.6, "maximum": 0.8 },
                    "sharpen": { "type": "number", "minimum": 0.0, "maximum": 1.0 },
                    "whiten": { "type": "number", "minimum": 0.0, "maximum": 1.0 },
                    "smooth": { "type": "number", "minimum": 0.0, "maximum": 1.0 },
                    "target_color": { "type": ["string", "null"] },
                    "color_blend": { "type": "number", "minimum": 0.0, "maximum": 1.0 },
                    "strength": { "type": "number", "minimum": 0.0, "maximum": 1.0 },
                    "feather": { "type": "number", "minimum": 0.0, "maximum": 24.0 },
                    "intersect": region_ref_schema,
                    "exclude": region_ref_schema
                }
            }
        });
        json!({
            "type": "object",
            "required": ["name", "scene", "wb", "tone", "color", "separation", "optics", "detail"],
            "additionalProperties": false,
            "properties": {
                "schema_version": { "type": "integer", "enum": [1] },
                "name": { "type": "string" },
                "scene": {
                    "type": "object",
                    "required": ["tags", "description"],
                    "additionalProperties": false,
                    "properties": {
                        "tags": { "type": "array", "items": { "type": "string" } },
                        "description": { "type": "string" }
                    }
                },
                "wb": {
                    "type": "object",
                    "required": ["strategy", "strength", "max_shift_k", "bias_k"],
                    "additionalProperties": false,
                    "properties": {
                        "strategy": { "type": "string", "enum": ["auto_neutralize", "preserve_mood", "fixed_offset"] },
                        "strength": { "type": "number", "minimum": 0.0, "maximum": 1.0 },
                        "max_shift_k": { "type": "number", "minimum": 0.0, "maximum": 4000.0 },
                        "bias_k": { "type": "number", "minimum": -2000.0, "maximum": 2000.0 },
                        "bias_tint": { "type": "number", "minimum": -60.0, "maximum": 60.0 }
                    }
                },
                "tone": {
                    "type": "object",
                    "required": ["black_p05_target", "highlight_p995_ceiling", "contrast_feel", "preserve_shadow_detail"],
                    "additionalProperties": false,
                    "properties": {
                        "black_p05_target": { "type": "number", "minimum": 0.0, "maximum": 0.25 },
                        "mid_p50_target": { "type": ["number", "null"], "minimum": 0.15, "maximum": 0.80 },
                        "highlight_p995_ceiling": { "type": "number", "minimum": 0.65, "maximum": 1.0 },
                        "contrast_feel": { "type": "string", "enum": ["flat", "soft", "balanced", "punchy", "dramatic"] },
                        "preserve_shadow_detail": { "type": "number", "minimum": 0.0, "maximum": 1.0 },
                        "dehaze_strength": { "type": "number", "minimum": 0.0, "maximum": 1.0 }
                    }
                },
                "color": {
                    "type": "object",
                    "required": ["protect_skin", "clean_yellow_whites", "vibrance_boost", "shadow_split", "highlight_split"],
                    "additionalProperties": false,
                    "properties": {
                        "protect_skin": { "type": "boolean" },
                        "clean_yellow_whites": { "type": "number", "minimum": 0.0, "maximum": 1.0 },
                        "vibrance_boost": { "type": "number", "minimum": -50.0, "maximum": 80.0 },
                        "saturation_bias": { "type": "number", "minimum": -100.0, "maximum": 50.0 },
                        "shadow_split": {
                            "type": "object",
                            "required": ["hue", "strength"],
                            "additionalProperties": false,
                            "properties": {
                                "hue": { "type": "number", "minimum": 0.0, "maximum": 360.0 },
                                "strength": { "type": "number", "minimum": 0.0, "maximum": 1.0 },
                                "lum": { "type": "number", "minimum": -100.0, "maximum": 100.0 }
                            }
                        },
                        "highlight_split": {
                            "type": "object",
                            "required": ["hue", "strength"],
                            "additionalProperties": false,
                            "properties": {
                                "hue": { "type": "number", "minimum": 0.0, "maximum": 360.0 },
                                "strength": { "type": "number", "minimum": 0.0, "maximum": 1.0 },
                                "lum": { "type": "number", "minimum": -100.0, "maximum": 100.0 }
                            }
                        },
                        "vignette": { "type": "number", "minimum": -60.0, "maximum": 20.0 }
                    }
                },
                "separation": {
                    "type": "object",
                    "required": ["bg_exposure_ev", "bg_temp_shift_k"],
                    "additionalProperties": false,
                    "properties": {
                        "bg_exposure_ev": { "type": "number", "minimum": -2.0, "maximum": 1.0 },
                        "bg_temp_shift_k": { "type": "number", "minimum": -2000.0, "maximum": 2000.0 },
                        "bg_sat_shift": { "type": "number", "minimum": -0.6, "maximum": 0.4 }
                    }
                },
                "optics": {
                    "type": "object",
                    "required": ["mode", "strength", "blades", "blade_curvature", "specular_threshold", "specular_boost", "hotspot_attenuation", "anti_halo"],
                    "additionalProperties": false,
                    "properties": {
                        "mode": { "type": "string", "enum": ["none", "uniform_bokeh", "depth_bokeh"] },
                        "strength": { "type": "number", "minimum": 0.0, "maximum": 1.0 },
                        "blades": { "type": "integer", "minimum": 3, "maximum": 8 },
                        "blade_curvature": { "type": "number", "minimum": 0.0, "maximum": 100.0 },
                        "specular_threshold": { "type": "number", "minimum": 0.0, "maximum": 1.0 },
                        "specular_boost": { "type": "number", "minimum": 0.0, "maximum": 1.0 },
                        "hotspot_attenuation": { "type": "number", "minimum": 0.0, "maximum": 0.8 },
                        "anti_halo": { "type": "boolean" }
                    }
                },
                "detail": {
                    "type": "object",
                    "required": ["grain_amount", "clarity", "texture", "sharpen"],
                    "additionalProperties": false,
                    "properties": {
                        "grain_amount": { "type": "number", "minimum": 0.0, "maximum": 60.0 },
                        "clarity": { "type": "number", "minimum": -40.0, "maximum": 60.0 },
                        "texture": { "type": "number", "minimum": -40.0, "maximum": 60.0 },
                        "sharpen": { "type": "number", "minimum": 0.0, "maximum": 80.0 }
                    }
                },
                "regions": regions_schema
            }
        })
    }
}

/// Validates and normalizes `"#rrggbb"` / `"rrggbb"` hex color strings to lowercase `"#rrggbb"`.
pub fn normalize_hex_color(raw: &str) -> Option<String> {
    let s = raw.trim().strip_prefix('#').unwrap_or(raw.trim());
    if s.len() != 6 || !s.bytes().all(|b| b.is_ascii_hexdigit()) {
        return None;
    }
    Some(format!("#{}", s.to_ascii_lowercase()))
}

/// Parses a normalized `"#rrggbb"` hex color into sRGB floats in `[0.0, 1.0]`.
pub fn parse_hex_srgb(raw: &str) -> Option<[f32; 3]> {
    let norm = normalize_hex_color(raw)?;
    let h = &norm[1..];
    let r = u8::from_str_radix(&h[0..2], 16).ok()? as f32 / 255.0;
    let g = u8::from_str_radix(&h[2..4], 16).ok()? as f32 / 255.0;
    let b = u8::from_str_radix(&h[4..6], 16).ok()? as f32 / 255.0;
    Some([r, g, b])
}

fn finite_clamp(value: f32, min: f32, max: f32, fallback: f32) -> f32 {
    if value.is_finite() {
        value.clamp(min, max)
    } else {
        fallback
    }
}

fn wrap_hue(h: f32) -> f32 {
    if !h.is_finite() {
        return 0.0;
    }
    let m = h % 360.0;
    if m < 0.0 { m + 360.0 } else { m }
}

fn lerp_hue(a: f32, b: f32, weight_a: f32) -> f32 {
    let mut diff = a - b;
    if diff > 180.0 {
        diff -= 360.0;
    } else if diff < -180.0 {
        diff += 360.0;
    }
    wrap_hue(b + diff * weight_a)
}

fn merge_json(target: &mut Value, patch: &Value) {
    match (target, patch) {
        (Value::Object(t), Value::Object(p)) => {
            for (k, v) in p {
                if v.is_null() {
                    t.remove(k);
                } else {
                    match t.get_mut(k) {
                        Some(existing) => merge_json(existing, v),
                        None => {
                            t.insert(k.clone(), v.clone());
                        }
                    }
                }
            }
        }
        (t, p) => *t = p.clone(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clamps_extreme_values() {
        let mut r = Recipe::default();
        r.wb.strength = 5.0;
        r.wb.max_shift_k = -100.0;
        r.wb.bias_k = f32::NAN;
        r.tone.black_p05_target = 0.24;
        r.tone.highlight_p995_ceiling = 0.30;
        r.optics.blades = 12;
        r.color.shadow_split.hue = -30.0;
        r.validate_and_clamp();

        assert_eq!(r.wb.strength, 1.0);
        assert_eq!(r.wb.max_shift_k, 0.0);
        assert_eq!(r.wb.bias_k, 0.0);
        assert!(r.tone.highlight_p995_ceiling > r.tone.black_p05_target + 0.25);
        assert_eq!(r.optics.blades, 8);
        assert!((r.color.shadow_split.hue - 330.0).abs() < 1e-4);
    }

    #[test]
    fn json_patch_merges_nested_fields() {
        let base = Recipe::default();
        let patch = json!({
            "name": "Cooler Night",
            "wb": { "bias_k": -300.0 },
            "optics": { "mode": "depth_bokeh", "strength": 0.9 }
        });
        let patched = base.apply_json_patch(&patch).unwrap();
        assert_eq!(patched.name, "Cooler Night");
        assert_eq!(patched.wb.bias_k, -300.0);
        assert_eq!(patched.wb.strength, base.wb.strength);
        assert_eq!(patched.optics.strength, 0.9);
    }

    #[test]
    fn round_trips_json_and_toml_and_syncs_name_to_filename() {
        let dir = tempfile::tempdir().unwrap();
        let mut r = Recipe::default();
        r.name = "Different Internal Title".to_string();
        let json_path = dir.path().join("my-custom-look.dynfilm");
        let toml_path = dir.path().join("my-custom-look.toml");
        r.save(&json_path).unwrap();
        r.save(&toml_path).unwrap();

        let loaded_json = Recipe::load(&json_path).unwrap();
        let loaded_toml = Recipe::load(&toml_path).unwrap();
        assert_eq!(loaded_json.name, "my-custom-look");
        assert_eq!(loaded_toml.name, "my-custom-look");
        assert_eq!(loaded_json.schema_version, CURRENT_SCHEMA_VERSION);
        assert_eq!(loaded_json, loaded_toml);
    }

    #[test]
    fn migrates_legacy_unversioned_and_rejects_future_schema() {
        let legacy = json!({
            "name": "old",
            "scene": { "tags": ["general"], "description": "legacy recipe" }
        });
        let (r, notes) = Recipe::from_value_with_notes(legacy).unwrap();
        assert_eq!(r.schema_version, CURRENT_SCHEMA_VERSION);
        assert!(notes.iter().any(|n| n.contains("v0")));

        let future = json!({
            "schema_version": CURRENT_SCHEMA_VERSION + 99,
            "name": "future"
        });
        let err = Recipe::from_value_with_notes(future).unwrap_err().to_string();
        assert!(err.contains("upgrade dynfilm"), "unexpected error: {err}");
    }

    #[test]
    fn warns_and_tolerates_unknown_future_fields() {
        let val = json!({
            "schema_version": 1,
            "name": "forward-compat",
            "future_experimental_block": { "foo": true }
        });
        let (r, notes) = Recipe::from_value_with_notes(val).unwrap();
        assert_eq!(r.name, "forward-compat");
        assert!(
            notes.iter().any(|n| n.contains("future_experimental_block")),
            "expected warning for unknown key, got {notes:?}"
        );
    }

    #[test]
    fn canonicalizes_aliases_prunes_noop_and_drops_unknown_regions() {
        let mut r = Recipe::default();
        r.regions.insert(
            "greenery".to_string(),
            RegionRule {
                sat_shift: 0.25,
                ..Default::default()
            },
        );
        r.regions.insert("bogus_part".to_string(), RegionRule::default());
        r.regions.insert("eyes".to_string(), RegionRule::default());
        r.optics.mode = OpticsMode::None;
        r.optics.strength = 0.7;

        let warnings = r.validate_and_report();
        assert!(r.regions.contains_key("foliage"));
        assert!(!r.regions.contains_key("greenery"));
        assert!(!r.regions.contains_key("bogus_part"));
        assert!(!r.regions.contains_key("eyes"));
        assert_eq!(r.optics.strength, 0.0);
        assert!(warnings.len() >= 3);
    }

    #[test]
    fn normalizes_and_validates_target_color_hex() {
        assert_eq!(
            normalize_hex_color(" #8F2CFF "),
            Some("#8f2cff".to_string())
        );
        assert_eq!(normalize_hex_color("2a8cff"), Some("#2a8cff".to_string()));
        assert_eq!(normalize_hex_color("not-a-color"), None);
        assert_eq!(normalize_hex_color("#fff"), None);
        assert_eq!(parse_hex_srgb("#ff0080"), Some([1.0, 0.0, 128.0 / 255.0]));

        let mut r = Recipe::default();
        r.regions.insert(
            "lips".to_string(),
            RegionRule {
                target_color: Some("bad".to_string()),
                color_blend: 0.7,
                ..Default::default()
            },
        );
        r.validate_and_clamp();
        assert!(!r.regions.contains_key("lips"));
    }
}
