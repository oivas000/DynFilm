# dynfilm

**Intent-based, offline, non-generative photo grading and optical bokeh in pure Rust.**

Drop in a `.dynfilm` recipe describing *how a photo should feel* — not brittle camera-specific slider values — and `dynfilm` measures every image first (luminance percentiles, color cast, haze, skin ratio, hotspots, depth, and semantic masks), adapts the grade per photo, and exports full-resolution masters without touching your originals.

---

## Highlights

- **Standalone Pure-Rust Rendering (`--backend native`, default)** — fast in-memory linear float32 grading, clarity/texture/sharpening, and polygonal aperture lens blur with zero external CLI dependencies. Optional `--backend artcraft` supports `lightcraft-cli` / `photocraft-cli` when needed.
- **Intent-Based `.dynfilm` Recipes (Versioned & Future-Proof)** — JSON or TOML recipes carrying an explicit `schema_version`, automatic migration for older schemas, and forward tolerance for additive fields.
- **33 Semantic & Tonal Regions** — target `subject`, `clothing`, `skin`, `face`, `eyes`, `eyebrows`, `lips`, `teeth`, `hair`, `sky`, `night_sky`, `water`, `foliage`, `buildings`, `shadows`, `highlights`, and more. Supports both **relative** shifts and optional **absolute `target_color`** (luminance-preserving Color blend).
- **Opt-In Optical Depth Bokeh** — 3-band depth-weighted aperture blur with anti-halo pull-fill background plating and physical depth-sanity checks (skipped automatically on macro/flat scenes or when `optics.mode` is `"none"`).
- **Offline ONNX Perception with Smart Resource Management** — automatically adapts threads, working resolution, and bokeh memory budgets across Linux, macOS, Windows, and FreeBSD. Keeps **at most one ONNX model in RAM at a time**, skips unused models, and caches masks on disk by SHA-256.
- **Local-First & Non-Destructive** — zero cloud uploads, zero generative pixels, never overwrites source photos. Exports full-res **4:4:4 JPEG (`q95`)**, **16-bit PNG**, or **16-bit TIFF**.

---

## Quick Start

### 1. Build

```bash
# Default build (includes offline ONNX perception via ort)
cargo build --release

# Lightweight build without ONNX Runtime (global adaptive grading only)
cargo build --release --no-default-features
```

### 2. Download & Verify Recommended Models

Only needed when using semantic regions, `--auto-scene`, or optical depth bokeh:

```bash
./target/release/dynfilm models fetch birefnet-general
./target/release/dynfilm models fetch depth-anything-v2-small
./target/release/dynfilm models fetch siglip2-base-384
./target/release/dynfilm models fetch segformer-b5-ade-640
./target/release/dynfilm models fetch segformer-b2-clothes
./target/release/dynfilm models fetch face-parsing-b5

./target/release/dynfilm models verify
```

### 3. Grade Your First Photo

```bash
# Apply a starter recipe to one image (writes full-res 4:4:4 JPEG)
./target/release/dynfilm apply photo.jpg -f recipes/crisp-daylight.dynfilm -o out/photo_crisp.jpg

# Batch-process a folder with automatic scene matching
./target/release/dynfilm apply ./photos/ --auto-scene ./recipes/ -o ./out/

# Save resolved grading JSON and a visual QA contact sheet
./target/release/dynfilm apply photo.jpg -f recipes/night-editorial-slate.dynfilm -o out/photo_night.jpg --save-grade --debug

# Inspect measured stats and solved parameters without rendering
./target/release/dynfilm inspect photo.jpg -f recipes/golden-warm.dynfilm
```

---

## Models Used (Offline ONNX Registry)

`dynfilm` ships with **zero bundled weights**. Models are downloaded on demand into your local data directory and verified against pinned SHA-256 digests:

| Model ID | Slot | Approx. Size | Input | License | Purpose |
|---|---|---:|---:|---|---|
| `birefnet-general` | `matting` | ~928 MB | 1024 px | MIT | Subject matte extraction (hair, dark clothing, complex edges) |
| `depth-anything-v2-small` | `depth` | ~95 MB | 518 px | Apache 2.0 | Monocular depth map for 3-band depth bokeh & `near_bg`/`far_bg` |
| `siglip2-base-384` | `scene` | ~92 MB | 384 px | Apache 2.0 | INT8 vision embeddings for `--auto-scene` recipe matching |
| `segformer-b5-ade-640` | `scene-parse` | ~325 MB | 640 px | NVIDIA MIT/NC | 150-class scene parsing (`sky`, `night_sky`, `water`, `foliage`, `buildings`, etc.) |
| `segformer-b2-clothes` | `body-parse` | ~105 MB | 512 px | MIT | Full-body clothes & skin parsing (`clothing`, arms, legs, face box, hair, hat) |
| `face-parsing-b5` | `face-parse` | ~325 MB | 512 px | MIT / NC | 19-class tight-crop portrait parsing (`face`, `skin`, `neck`, fallback parts) |
| `yunet-2023mar` | `face-detect` | ~228 KB | 640 px | MIT | Fast multi-face detector with 5 alignment keypoints (tilted/small/multiple faces) |
| `face-landmarker-478` | `face-landmark` | ~4.7 MB | 256 px | Apache 2.0 | 478-point roll-aligned face landmarker (`lips`, `mouth`, `eyebrows`, eye boxes) |
| `iris-landmark-64` | `iris-refine` | ~2.6 MB | 64 px | Apache 2.0 | Stage-2 tight per-eye iris & eyelid refiner (exact visible iris & smooth lid curve) |

Optional registry alternatives are also supported (e.g., `birefnet-portrait`, `segformer-b3-ade-512`, `ben2`, `rmbg-2.0`, `depth-anything-3`, `depth-pro`, `siglip2-naflex`, `mobileclip2-int8`). Run `dynfilm models list` to inspect installed status and slots.

### Memory & Performance Design

- **Single-model batch passes:** `apply` runs Pass 0 (`scene`) → Pass 1 (`matting`) → Pass 2 (`depth`) → Pass 3 (`scene-parse`) → Pass 3b (`body-parse`) → Pass 4 (`face-parse`) → Pass 4b (`face-detect` + `face-landmark`) → Pass 5 (render), dropping each ONNX session before loading the next.
- **Zero wasted inference:** recipes without blur or region rules skip loading perception models entirely.
- **Automatic resource budget:** `sysinfo` detects free RAM and CPU cores at runtime (Windows, macOS, Linux, FreeBSD), tuning ORT threads, arena settings, mask scale, and depth-band bokeh automatically.
- **Persistent mask cache:** computed maps are cached per image SHA-256 + model ID, so tweaking a recipe or re-rendering is nearly instant.

*(Always verify upstream model licenses before redistributing weights or using non-commercial checkpoints commercially.)*

---

## `.dynfilm` Recipes (Versioning & Naming)

Recipes are human-readable JSON (`.dynfilm` / `.json`) or TOML (`.toml`) files.

### Backward & Forward Compatibility

- Every recipe includes `"schema_version": 1`.
- **Backward compatibility:** older schema versions (and legacy unversioned recipes) are automatically migrated sequentially on load via `migrate_recipe_json`.
- **Forward tolerance:** optional future additive fields do not crash older releases; `dynfilm` emits a `[recipe]` warning and ignores unknown keys.
- **Newer-version guard:** if a recipe requires a higher `schema_version` than your installed binary supports, `dynfilm` stops with a clear upgrade message instead of misapplying parameters.

### Naming Convention

- **`name` always matches the filename stem** (e.g. `night-editorial-slate.dynfilm` → `"name": "night-editorial-slate"`). `dynfilm` automatically syncs `name` on both save and load, so renaming a file cleanly renames the recipe and its output suffix.
- **`scene.description`** explains what the look actually does.

### Relative Grading vs. Exact `target_color`

- By default, region edits (`exposure_ev`, `temp_shift_k`, `tint_shift`, `sat_shift`, `vibrance`, `hue_shift`) are **relative** to each photo's starting color.
- Every region also accepts optional `"target_color": "#rrggbb"` and `"color_blend": 0.0..1.0` to shift any starting hue to a consistent target color while preserving luminance, highlights, shadows, and texture.

### Creating Recipes with AI

See **[dynfilm-recipe.md](dynfilm-recipe.md)** — you can feed it to any AI assistant with a look description to produce a valid `.dynfilm` file, or use `dynfilm design` directly with any OpenAI-compatible local server:

```bash
# With an OpenAI-compatible server (default http://127.0.0.1:8080)
dynfilm design "moody night portrait with cool slate shadows and soft bokeh" -o night-mood
dynfilm design --refine "warmer highlights, stronger sharpness" -f night-mood.dynfilm -o night-mood-v2

# Without an LLM server
dynfilm design "crisp outdoor landscape" --no-llm -o crisp-out
dynfilm design --from-image reference.jpg -o ref-match
```

*(Omitting the extension on `-o` automatically appends `.dynfilm`.)*

---

## CLI Reference

| Command | Purpose |
|---|---|
| `dynfilm apply <input> -f <recipe> -o <out>` | Grade a single photo or batch directory |
| `dynfilm apply <dir> --auto-scene <recipes_dir> -o <out_dir>` | Auto-match/blend recipes per photo |
| `dynfilm inspect <photo> -f <recipe> [--json]` | Print scene metrics & solved parameters without rendering |
| `dynfilm design "<prompt>" -o <path>` | Generate a `.dynfilm` recipe (LLM, `--no-llm`, or `--from-image`) |
| `dynfilm design --refine "<change>" -f <recipe> -o <path>` | Patch an existing recipe using RFC 7396 merge-patch |
| `dynfilm models list \| fetch <id> \| verify` | Inspect, download, and SHA-256 verify ONNX models |
| `dynfilm regions` | List all 33 canonical semantic and tonal region keys |

Common `apply` flags:

- `--backend native|artcraft` — rendering engine (default: `native`; `artcraft` requires `lightcraft-cli >= 0.24.0` and `photocraft-cli >= 0.23.1`)
- `--no-blur` — disable optical bokeh even if enabled in the recipe
- `--quality <1..100>` — JPEG quality (default `95`, 4:4:4 chroma subsampling)
- `--save-grade` — write resolved `.lightcraft.json` parameters next to each output
- `--debug` — write a `.debug.png` contact sheet (source, matte, depth, anti-halo plate, final)

---

## Included Starter Recipes

| File | Description |
|---|---|
| `recipes/crisp-daylight.dynfilm` | Neutral crisp daylight look with clean whites and controlled highlights |
| `recipes/golden-warm.dynfilm` | Warm golden-hour mood with preserved amber light and gentle film grain |
| `recipes/night-editorial-slate.dynfilm` | Night portrait with cool slate shadows, clean whites, and smooth depth bokeh |
| `recipes/vivid-cinematic.dynfilm` | High-impact vivid cinematic grade with cool shadows, warm highlights, and depth bokeh |
| `recipes/vivid-cinematic-regions.dynfilm` | Vivid cinematic grade extended with per-region rules (`night_sky`, `buildings`, `clothing`, `hair`, `skin`, `face`, `eyes`, `teeth`) |
| `recipes/rare-view.dynfilm` | Saturated clothing, background, sky, and foliage with natural skin, whitened teeth, and cool blue eyes |

---

## Supported Regions

Run `dynfilm regions` for the full priority-ordered list:

- **Scene / Environment:** `background`, `far_bg`, `near_bg`, `sky`, `night_sky`, `clouds`, `water`, `foliage`, `mountain`, `sand`, `ground`, `buildings`, `vehicles`, `animals`, `food`, `lights`
- **Tonal / Color Math:** `shadows`, `midtones`, `highlights`, `hotspots`, `whites`
- **Subject / Portrait:** `subject`, `clothing`, `hat`, `hair`, `neck`, `face`, `skin`, `eyebrows`, `eyes`, `lips`, `mouth`, `teeth`

---

## Environment Variables

| Variable | Default | Purpose |
|---|---|---|
| `DYNFILM_DATA_DIR` | Linux: `~/.local/share/dynfilm`<br>macOS: `~/Library/Application Support/dynfilm`<br>Windows: `%LOCALAPPDATA%\dynfilm` | Root folder for `models/` and `cache/` |
| `DYNFILM_LLM_URL` | `http://127.0.0.1:8080` | OpenAI-compatible endpoint for `dynfilm design` / `--refine` |
| `DYNFILM_LLM_MODEL` | unset | Optional `model` field sent to the LLM endpoint |

---

## Testing & Verification

```bash
# Run unit and integration tests (schema migration, native grading, masks, solver, QA, designer)
cargo test

# Verify lightweight non-ONNX build compiles cleanly
cargo check --no-default-features

# Verify SHA-256 checksums of installed models
./target/release/dynfilm models verify

# Dry-run inspection on a test photo
./target/release/dynfilm inspect photo.jpg -f recipes/crisp-daylight.dynfilm --json

# Render with visual mask/depth QA contact sheet
./target/release/dynfilm apply photo.jpg -f recipes/night-editorial-slate.dynfilm -o out/check.jpg --save-grade --debug
```

For large photo batches, prefer the `--release` binary — unoptimized debug builds are substantially slower.

---

## License

Code is licensed under the **MIT License** (see [Cargo.toml](Cargo.toml)). Downloaded ONNX model weights remain under their respective upstream licenses listed in the table above.
