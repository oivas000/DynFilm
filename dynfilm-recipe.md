# DynFilm Recipe Design Guide (`.dynfilm` JSON)

Give this file to any AI assistant along with your desired photographic look. The AI must return **only** a valid `.dynfilm` JSON object (no prose, no markdown fences).

DynFilm is an **intent-based, offline, non-generative** photo pipeline. A `.dynfilm` recipe describes **targets and rules**, never fixed camera-specific presets. DynFilm measures each photo first (luminance percentiles, color cast, skin ratio, yellow-tinted whites, hotspots, depth, and semantic masks) and computes exact grading and optical parameters dynamically.

---

## 1. Hard Output Rules

1. Return **only** one JSON object matching Schema Version `1` (`"schema_version": 1`).
2. Omit empty/no-op entries from `regions`. If no region-specific rule is needed, use `"regions": {}`.
3. Use **canonical region keys only** (see Section 5). Never invent new keys.
4. Keep numbers strictly inside the documented bounds and in the documented units (**Kelvin**, **EV**, **degrees**, or normalized **0.0..1.0**).
5. Default `"optics": { "mode": "none", "strength": 0.0, ... }` **unless** the user explicitly asks for bokeh, background blur, shallow depth of field, or portrait blur.
6. Set `"tone.mid_p50_target": null` for general/multi-photo recipes so DynFilm adapts automatically to dark and bright scenes (`0.34` low-key, `0.46` normal). Only set a number when you explicitly want a forced brightness level.

---

## 2. How DynFilm Interprets Every Field (Units, Ranges, Solver Math)

### Top-level
- `schema_version`: integer, currently `1`. Required for forward/backward compatibility:
  - Older versions (and unversioned legacy files) are migrated automatically on load.
  - Additive optional fields are ignored with a warning on older DynFilm releases instead of failing.
  - Files declaring a newer `schema_version` than the binary supports fail cleanly with an upgrade message.
- `name`: **must match the `.dynfilm` filename stem** (without extension, e.g. `night-editorial-slate` for `night-editorial-slate.dynfilm`). DynFilm automatically syncs `name` to the filename stem on both save and load.
- `scene.tags`: lowercase tags (max 12), used by `--auto-scene` (e.g. `night`, `daylight`, `portrait`, `outdoor`, `landscape`, `warm`, `cool`, `editorial`, `vivid`, `film`, `low-key`, `street`).
- `scene.description`: one concise sentence explaining **exactly what this look does** (use this — not `name` — to describe the recipe).

### `wb` (White Balance)
- `strategy`:
  - `"auto_neutralize"` — removes detected color cast strongly (clean editorial/daylight).
  - `"preserve_mood"` — removes only 25% of detected cast (keeps golden hour, candle, or neon mood).
  - `"fixed_offset"` — skips auto-cast removal; applies only `bias_k` and `bias_tint`.
- `strength`: `0.0..1.0` (typical `0.35..0.75`). Scales auto-cast neutralization.
- `max_shift_k`: `0.0..4000.0` **in Kelvin** (typical `800..1800`, **never** `1.2`!). Hard clamp protecting mood.
- `bias_k`: `-2000.0..2000.0` **in Kelvin** (negative = cooler/blue, positive = warmer/amber; typical `-300..+350`).
- `bias_tint`: `-60.0..60.0` (negative = green, positive = magenta; usually `0.0` unless requested).

### `tone` (Exposure & Dynamic Range)
- `black_p05_target`: `0.0..0.25` (target 5th-percentile luminance; typical `0.04..0.08`). Keep `>= 0.04` to avoid crushed black patches.
- `mid_p50_target`: `null` or `0.15..0.80`. Prefer `null` so dark and bright photos both grade naturally.
- `highlight_p995_ceiling`: `0.65..1.0` (typical `0.88..0.94`; lowers harsh highlights and window blowouts).
- `contrast_feel`: `"flat"` (`-18`), `"soft"` (`-6`), `"balanced"` (`+8`), `"punchy"` (`+22`), or `"dramatic"` (`+38`). Solver adjusts slightly based on the photo's dynamic range.
- `preserve_shadow_detail`: `0.0..1.0` (typical `0.35..0.72`; higher keeps dark areas open and detailed).
- `dehaze_strength`: `0.0..1.0` (typical `0.15..0.40`, up to `0.90` for hazy/misty or punchy night scenes).

### `color` (Global Color & Split Toning)
- `protect_skin`: boolean (almost always `true` for people). When `skin > 3%`, the solver scales `saturation_bias` by `0.55×`, softens `vibrance` slightly, and protects orange hue saturation.
- `clean_yellow_whites`: `0.0..1.0` (typical `0.15..0.50`; reduces yellow/cream tint on whites without harming skin when `protect_skin` is `true`).
- `vibrance_boost`: `-50.0..80.0` (typical `15..45`; selective saturation favoring muted tones).
- `saturation_bias`: `-100.0..50.0` (typical `-5..+20`; remember `protect_skin` halves it on portraits; `-100` is monochrome).
- `shadow_split`: `{ "hue": 0..360, "strength": 0.0..1.0, "lum": -100..100 }`.
  - Solver maps `strength` (`0.0..1.0`) to LightCraft saturation (`0..42`). Keep subtle (`0.06..0.30`).
  - Common hues: cool slate/teal `210..220`, deep indigo `235`, warm sepia `32`.
- `highlight_split`: `{ "hue": 0..360, "strength": 0.0..1.0, "lum": -100..100 }`.
  - Solver maps `strength` (`0.0..1.0`) to LightCraft saturation (`0..38`). Keep subtle (`0.06..0.28`).
  - Common hues: warm amber/gold `36..44`, cool silver `210`.
- `vignette`: `-60.0..20.0` (negative darkens edges; typical `-20..0`).

### `separation` (Background Relative to Subject)
Applied **only** outside the main subject matte (weighted more heavily by far depth).
- `bg_exposure_ev`: `-2.0..1.0` **in EV** (`0.0` unless the user explicitly wants a darker/moodier background!).
- `bg_temp_shift_k`: `-2000.0..2000.0` **in Kelvin** (`0.0` unless requested; negative cools background).
- `bg_sat_shift`: `-0.6..0.4` (relative delta; **MUST be `>= 0.0`** when the user wants vivid/saturated backgrounds, sky, or greenery! Negative **desaturates** the background!).

### `optics` (Optical Aperture Bokeh — Opt-In)
DynFilm automatically skips blur if the photo lacks a valid subject matte (`5%..90%`) or if the depth map shows the "background" is not behind the subject (macro/flat scenes).
- `mode`: `"none"` (default), `"uniform_bokeh"`, or `"depth_bokeh"` (3-band depth falloff).
- `strength`: `0.0..1.0` (`0.0` when `mode` is `"none"`; soft `0.45..0.60`, strong `0.70..0.85`). Solver computes pixel radius as `strength * 22 * (min(w, h) / 1080)`.
- `blades`: integer `3..8` (`8` for smooth round bokeh).
- `blade_curvature`: `0.0..100.0` (`85..95` for natural rounded bokeh).
- `specular_threshold`: `0.0..1.0` (typical `0.76..0.85`).
- `specular_boost`: `0.0..1.0` (typical `0.15..0.28`).
- `hotspot_attenuation`: `0.0..0.8` (typical `0.18..0.30`; prevents bright lamps/windows from blooming across subject edges).
- `anti_halo`: boolean (almost always `true`).

### `detail` (Micro-Contrast, Grain, Sharpening)
- `grain_amount`: `0.0..60.0` (`0` clean digital, `4..12` subtle film).
- `clarity`: `-40.0..60.0` (typical `0..20`; mid-frequency local contrast).
- `texture`: `-40.0..60.0` (typical `0..18`; fine fabric/rock/foliage texture).
- `sharpen`: `0.0..80.0` (typical `10..20` natural, `30..56` crisp/vivid; radius scales automatically with image resolution).

---

## 3. Parameter Meaning Pitfalls (Do NOT Confuse These)

- **`exposure_ev` vs `sat_shift`:**
  - `exposure_ev` changes **brightness only**.
  - **NEVER** set negative `exposure_ev` on `skin` just because the user asks for *"less saturated skin"*! Use `skin.exposure_ev = 0.0` and mild `skin.sat_shift` (`-0.08` to `0.0`).
- **`temp_shift_k` vs `tint_shift`:**
  - `temp_shift_k` is **blue ↔ yellow/amber** (negative = **cooler/blue**, positive = warmer/yellow).
  - `tint_shift` is **green ↔ magenta/pink** (leave `0.0` unless explicitly shifting green/magenta).
  - For **bluer eyes**: **NEVER** use `hue_shift` (e.g. `hue_shift: -20` rotates brown/hazel irises straight toward **red/magenta**!) and **NEVER** use positive `tint_shift`. For already-blue eyes, negative `temp_shift_k` (`-1200` to `-2000`) gives a subtle cool enhancement; to visibly turn dark/brown eyes blue across any photo, use `"target_color": "#2f7ee8"` and `"color_blend": 0.65..0.85` (with optional `"exposure_ev": 0.12`).
  - For **cooler sky**, use negative `temp_shift_k` (`-260`).
- **`hue_shift` direction (CRITICAL — HSV color wheel!):**
  - Red/lips sit around `0°..15°`.
  - **Pink / rose / magenta lips:** use **negative** `hue_shift` (`-20` to `-38`) and/or positive `tint_shift` (`+18..+35`) + `sat_shift: +0.25`.
  - **NEVER** use positive `hue_shift: +60` on red lips — `+10° + 60° = 70°` turns lips **yellow-green**!
  - **Green foliage → emerald/teal:** positive `hue_shift` (`+8` to `+22`). **Yellow-green → golden:** negative `hue_shift` (`-12` to `-25`).
- **Color removal / monochrome / black:**
  - To make something **black** (e.g., black hair), use `sat_shift: -1.0` and negative `exposure_ev` (`-0.5` to `-0.9`), **NEVER** `temp_shift_k: -2000` (which turns hair blue)!
  - To turn everything **black & white except one region** (e.g. clothing), desaturate `background`, `skin`, `eyebrows`, `eyes`, `neck`, `mouth`, `lips`, `teeth`, and `hair` with `sat_shift: -1.0` (`eyebrows`, `eyes`, and inner `mouth` gums/tongue are separate from `skin` so normal edits never flatten them! Also remember: `color.saturation_bias: -100` strips color globally *before* region masks run, so region `sat_shift` cannot bring color back once stripped globally!).
- **Relative vs. Absolute color (`target_color`):**
  - Default controls (`exposure_ev`, `temp_shift_k`, `tint_shift`, `sat_shift`, `vibrance`, `hue_shift`) are **relative** — they shift whatever color is already in the photo. Use these for most natural looks.
  - When the user explicitly wants an **exact color regardless of starting hue** (e.g., *"turn every photo's lips purple"*, *"burgundy hair"*, *"deep emerald dress"*), set `"target_color": "#rrggbb"` and `"color_blend": 0.45..0.85`. It works on **every** canonical region (`lips`, `hair`, `eyes`, `clothing`, `skin`, `subject`, `sky`, `foliage`, etc.) and preserves the photo's real luminance, highlights, shadows, and texture.
- **`bg_sat_shift` / `bg_exposure_ev` vs vivid background requests:**
  - If the user asks for saturated background, sky, or greenery, keep `bg_exposure_ev >= 0.0` and `bg_sat_shift >= 0.0`!
- **`whiten`:**
  - Removes yellow cast and gently lifts luminance (`0.0..1.0`). Ideal for `teeth` (`0.60..0.90`) and `whites` (`0.35..0.60`).
- **`smooth`:**
  - Edge-preserving bilateral surface smoothing (`0.0..1.0`). Softens uneven skin tone and blemishes while preserving eyes, brows, lips, hair, jawline, and subtle micro-texture (typical natural `skin`: `0.25..0.55`).

---

## 4. `regions` Fields & Bounds

Every key inside `regions` maps to a `RegionRule` object (omit any field left at its default):

| Field | Range | Default | Purpose |
|---|---|---|---|
| `exposure_ev` | `-2.0..2.0` | `0.0` | Brightness shift in EV |
| `temp_shift_k` | `-2000.0..2000.0` | `0.0` | Cool/blue (`-`) vs warm/yellow (`+`) shift |
| `tint_shift` | `-60.0..60.0` | `0.0` | Green (`-`) vs magenta/pink (`+`) shift |
| `sat_shift` | `-1.0..1.0` | `0.0` | Relative saturation delta (`-1.0` = grayscale) |
| `vibrance` | `-1.0..1.0` | `0.0` | Selective saturation favoring muted tones |
| `hue_shift` | `-60.0..60.0` | `0.0` | Hue rotation in degrees |
| `contrast` | `-0.6..0.8` | `0.0` | Local linear contrast around mid-gray |
| `dehaze` | `0.0..0.8` | `0.0` | Gentle black-floor tightening |
| `clarity` | `-0.6..0.8` | `0.0` | Mid-frequency micro-contrast |
| `sharpen` | `0.0..1.0` | `0.0` | Crisp fine-detail unsharp mask |
| `whiten` | `0.0..1.0` | `0.0` | Desaturates yellow & lifts brightness |
| `smooth` | `0.0..1.0` | `0.0` | Edge-preserving surface smoothing (natural skin retouching; keeps edges & texture crisp) |
| `target_color` | `"#rrggbb"` or `null` | `null` | Optional absolute target color (luminance-preserving Color blend; overrides starting hue uniformly across photos!) |
| `color_blend` | `0.0..1.0` | `0.0` | Blend strength toward `target_color` (ignored if `target_color` is `null`) |
| `strength` | `0.0..1.0` | `1.0` | Overall rule opacity |
| `feather` | `0.0..24.0` | `0.0` | Extra mask blur radius (in working pixels) |
| `intersect` | canonical key or `null` | `null` | Restrict rule to overlap with another region |
| `exclude` | canonical key or `null` | `null` | Exclude another region (e.g. `"teeth"` from `"skin"`) |

---

## 5. Canonical Region Keys (Applied in Priority Order)

Environment & tonal masks apply first; portrait/detail masks apply last:

- **Scene / Environment:** `background`, `far_bg`, `near_bg`, `sky`, `night_sky`, `clouds`, `water`, `foliage` *(use this for greenery, trees, grass, plants)*, `mountain`, `sand`, `ground` *(roads, paths, sidewalks, earth)*, `buildings`, `vehicles`, `animals`, `food`, `lights`
- **Tonal / Color Math:** `shadows`, `midtones`, `highlights`, `hotspots`, `whites`
- **Subject / Portrait:** `subject`, `clothing`, `hat`, `hair`, `neck`, `face`, `skin`, `eyebrows`, `eyes`, `lips`, `mouth`, `teeth`

*(Note: `foliage` automatically applies a green hue guard so yellow teeth or warm walls are not boosted. `teeth` is detected inside the semantic inner mouth on portraits containing a recognizable face.)*

---

## 6. Contrasting Examples (Match the User's Intent — Do Not Blindly Copy One)

### Example A — Moody night street portrait with bokeh (no region rules needed)
```json
{
  "schema_version": 1,
  "name": "night-editorial-slate",
  "scene": {
    "tags": ["night", "portrait", "street", "editorial", "low-key"],
    "description": "Low-key night portrait with cool slate shadows, warm highlights, and smooth depth bokeh"
  },
  "wb": { "strategy": "auto_neutralize", "strength": 0.65, "max_shift_k": 1400.0, "bias_k": -180.0, "bias_tint": 2.0 },
  "tone": { "black_p05_target": 0.04, "mid_p50_target": null, "highlight_p995_ceiling": 0.88, "contrast_feel": "punchy", "preserve_shadow_detail": 0.5, "dehaze_strength": 0.45 },
  "color": { "protect_skin": true, "clean_yellow_whites": 0.4, "vibrance_boost": 28.0, "saturation_bias": 4.0, "shadow_split": { "hue": 218.0, "strength": 0.24, "lum": -3.0 }, "highlight_split": { "hue": 38.0, "strength": 0.16, "lum": 1.0 }, "vignette": -14.0 },
  "separation": { "bg_exposure_ev": -0.18, "bg_temp_shift_k": -200.0, "bg_sat_shift": -0.05 },
  "optics": { "mode": "depth_bokeh", "strength": 0.72, "blades": 8, "blade_curvature": 90.0, "specular_threshold": 0.78, "specular_boost": 0.22, "hotspot_attenuation": 0.24, "anti_halo": true },
  "detail": { "grain_amount": 8.0, "clarity": 10.0, "texture": 6.0, "sharpen": 18.0 },
  "regions": {}
}
```

### Example B — Vivid outdoor portrait with targeted regions (no blur requested)
```json
{
  "schema_version": 1,
  "name": "vivid-natural-portrait",
  "scene": {
    "tags": ["portrait", "outdoor", "vivid", "daylight"],
    "description": "High-saturation clothing, sky, and foliage with natural skin, whiter teeth, and cool blue eyes"
  },
  "wb": { "strategy": "auto_neutralize", "strength": 0.55, "max_shift_k": 1200.0, "bias_k": 0.0, "bias_tint": 0.0 },
  "tone": { "black_p05_target": 0.05, "mid_p50_target": null, "highlight_p995_ceiling": 0.92, "contrast_feel": "balanced", "preserve_shadow_detail": 0.68, "dehaze_strength": 0.22 },
  "color": { "protect_skin": true, "clean_yellow_whites": 0.35, "vibrance_boost": 30.0, "saturation_bias": 8.0, "shadow_split": { "hue": 215.0, "strength": 0.08, "lum": 0.0 }, "highlight_split": { "hue": 38.0, "strength": 0.06, "lum": 0.0 }, "vignette": -4.0 },
  "separation": { "bg_exposure_ev": 0.0, "bg_temp_shift_k": 0.0, "bg_sat_shift": 0.16 },
  "optics": { "mode": "none", "strength": 0.0, "blades": 8, "blade_curvature": 90.0, "specular_threshold": 0.8, "specular_boost": 0.2, "hotspot_attenuation": 0.25, "anti_halo": true },
  "detail": { "grain_amount": 0.0, "clarity": 8.0, "texture": 5.0, "sharpen": 16.0 },
  "regions": {
    "clothing": { "sat_shift": 0.3, "vibrance": 0.25 },
    "sky": { "temp_shift_k": -260.0, "sat_shift": 0.3, "vibrance": 0.25, "dehaze": 0.16 },
    "foliage": { "sat_shift": 0.34, "vibrance": 0.26 },
    "skin": { "exposure_ev": 0.0, "sat_shift": -0.06, "exclude": "teeth" },
    "teeth": { "whiten": 0.5, "exposure_ev": 0.08 },
    "eyes": { "temp_shift_k": -1300.0, "sat_shift": 0.35, "exposure_ev": 0.1, "sharpen": 0.3 }
  }
}
```

### Example C — Crisp daylight landscape (sharp front-to-back, no blur)
```json
{
  "schema_version": 1,
  "name": "crisp-alpine-daylight",
  "scene": {
    "tags": ["landscape", "daylight", "outdoor", "clean"],
    "description": "Sharp mountain landscape with deep blue sky, vibrant water and foliage, and open shadows"
  },
  "wb": { "strategy": "auto_neutralize", "strength": 0.65, "max_shift_k": 1400.0, "bias_k": -50.0, "bias_tint": 0.0 },
  "tone": { "black_p05_target": 0.05, "mid_p50_target": null, "highlight_p995_ceiling": 0.93, "contrast_feel": "balanced", "preserve_shadow_detail": 0.6, "dehaze_strength": 0.4 },
  "color": { "protect_skin": false, "clean_yellow_whites": 0.35, "vibrance_boost": 24.0, "saturation_bias": 6.0, "shadow_split": { "hue": 212.0, "strength": 0.08, "lum": 0.0 }, "highlight_split": { "hue": 40.0, "strength": 0.05, "lum": 0.0 }, "vignette": -6.0 },
  "separation": { "bg_exposure_ev": 0.0, "bg_temp_shift_k": 0.0, "bg_sat_shift": 0.0 },
  "optics": { "mode": "none", "strength": 0.0, "blades": 8, "blade_curvature": 90.0, "specular_threshold": 0.8, "specular_boost": 0.15, "hotspot_attenuation": 0.2, "anti_halo": true },
  "detail": { "grain_amount": 0.0, "clarity": 14.0, "texture": 10.0, "sharpen": 22.0 },
  "regions": {
    "sky": { "exposure_ev": -0.22, "temp_shift_k": -260.0, "sat_shift": 0.25, "dehaze": 0.2 },
    "water": { "temp_shift_k": -120.0, "sat_shift": 0.22, "clarity": 0.16 },
    "foliage": { "sat_shift": 0.24, "vibrance": 0.2 },
    "mountain": { "contrast": 0.12, "clarity": 0.22, "dehaze": 0.18 }
  }
}
```
