# DynFilm

**Intent-based, offline, non-generative photo grading and optical bokeh in pure Rust.**

Drop in a `.dynfilm` recipe describing *how a photo should feel* — not brittle camera-specific slider values — and DynFilm analyzes each image first (luminance percentiles, color cast, haze, skin ratio, hotspots, depth, and semantic masks), adapts the grade per photo, and exports full-resolution masters without modifying your originals.

---

## Showcase

All outputs below were rendered at full resolution directly with `./target/release/dynfilm` using the recipes in [`sample_recipes/`](sample_recipes/) and photos in [`sample_photos/`](sample_photos/).

### Portrait

| Original | [01-clean-true-light](sample_recipes/01-clean-true-light.dynfilm) | [07-airy-pastel](sample_recipes/07-airy-pastel.dynfilm) | [08-crimson-spotlight](sample_recipes/08-crimson-spotlight.dynfilm) | [09-fantasy-recolor](sample_recipes/09-fantasy-recolor.dynfilm) |
| :---: | :---: | :---: | :---: | :---: |
| <img src="sample_photos/pexels-vinicius-quaresma-511530024-20841794.jpg" width="180" alt="Portrait original"> | <img src="sample_showcase/portrait/01-clean-true-light.jpg" width="180" alt="01-clean-true-light"> | <img src="sample_showcase/portrait/07-airy-pastel.jpg" width="180" alt="07-airy-pastel"> | <img src="sample_showcase/portrait/08-crimson-spotlight.jpg" width="180" alt="08-crimson-spotlight"> | <img src="sample_showcase/portrait/09-fantasy-recolor.jpg" width="180" alt="09-fantasy-recolor"> |
| Source photo | Natural retouch, whiter teeth, soft skin smoothing | Soft, bright look with light background blur | Monochrome scene with crimson clothing pop | Violet hair, blue eyes, and plum lips |

### Night Street

| Original | [04-neon-night-bokeh](sample_recipes/04-neon-night-bokeh.dynfilm) | [03-teal-orange-cinema](sample_recipes/03-teal-orange-cinema.dynfilm) | [05-silver-noir](sample_recipes/05-silver-noir.dynfilm) |
| :---: | :---: | :---: | :---: |
| <img src="sample_photos/pexels-joao-victor-antunes-1387482-2940465.jpg" width="220" alt="Night street original"> | <img src="sample_showcase/night-street/04-neon-night-bokeh.jpg" width="220" alt="04-neon-night-bokeh"> | <img src="sample_showcase/night-street/03-teal-orange-cinema.jpg" width="220" alt="03-teal-orange-cinema"> | <img src="sample_showcase/night-street/05-silver-noir.jpg" width="220" alt="05-silver-noir"> |
| Source photo | Vivid lights with strong depth bokeh | Cinematic teal-and-orange split toning | Dramatic black and white with grain |

### Landscape

| Original | [10-hdr-crisp-vista](sample_recipes/10-hdr-crisp-vista.dynfilm) | [02-golden-hour-glow](sample_recipes/02-golden-hour-glow.dynfilm) | [06-faded-memory](sample_recipes/06-faded-memory.dynfilm) |
| :---: | :---: | :---: | :---: |
| <img src="sample_photos/pexels-zhi-hoss-2152323625-32287350.jpg" width="220" alt="Landscape original"> | <img src="sample_showcase/landscape/10-hdr-crisp-vista.jpg" width="220" alt="10-hdr-crisp-vista"> | <img src="sample_showcase/landscape/02-golden-hour-glow.jpg" width="220" alt="02-golden-hour-glow"> | <img src="sample_showcase/landscape/06-faded-memory.jpg" width="220" alt="06-faded-memory"> |
| Source photo | Crisp detail, dehaze, and deeper sky | Golden greenery and warm sky | Faded vintage film look with lifted blacks |

---

## Highlights

- **Standalone Pure-Rust Rendering (`--backend native`, default)** — fast in-memory linear float32 grading, clarity/texture/sharpening, edge-preserving skin smoothing, and polygonal aperture lens blur with zero external CLI dependencies. Optional `--backend artcraft` integrates with `lightcraft-cli` / `photocraft-cli`.
- **33 Semantic & Tonal Regions** — target `subject`, `clothing`, `skin`, `face`, `eyes`, `eyebrows`, `lips`, `mouth`, `teeth`, `hair`, `sky`, `night_sky`, `water`, `foliage`, `buildings`, `shadows`, `highlights`, and more. Supports both **relative** shifts and optional **absolute `target_color`**.
- **Two-Stage Eye & Face Landmarks** — pairs `yunet-2023mar`, roll-aligned `face-landmarker-478`, and tight per-eye `iris-landmark-64` (~7.5 MB total) for crisp iris, eyelid, lip, mouth, and eyebrow contours across varied poses, gazes, and lighting, with `face-parsing-b5` as fallback.
- **Opt-In Optical Depth Bokeh** — 3-band depth-weighted aperture blur with anti-halo pull-fill background plating and depth-sanity guards (skipped automatically on flat/macro scenes or when `optics.mode` is `"none"`).
- **Smart Resource Management** — automatically adapts threads, working resolution, and bokeh memory budgets across Linux, macOS, Windows, and FreeBSD. Keeps **at most one perception model stage in RAM at a time**, skips unused models, and caches masks on disk by SHA-256.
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

Only required for semantic regions, `--auto-scene`, or optical depth bokeh:

```bash
./target/release/dynfilm models fetch birefnet-general
./target/release/dynfilm models fetch depth-anything-v2-small
./target/release/dynfilm models fetch siglip2-base-384
./target/release/dynfilm models fetch segformer-b5-ade-640
./target/release/dynfilm models fetch segformer-b2-clothes
./target/release/dynfilm models fetch face-parsing-b5
./target/release/dynfilm models fetch yunet-2023mar
./target/release/dynfilm models fetch face-landmarker-478

# Optional Stage-2 iris refiner (~2.6 MB, manual placement in models dir):
# extract `saved_model_64x64/model_float32.onnx` from PINTO_model_zoo `049_iris_landmark`
# and save it as `iris-landmark-64.onnx` in your DynFilm models folder.

./target/release/dynfilm models verify
```

### 3. Apply a Recipe

```bash
# Single photo (writes full-res 4:4:4 JPEG)
./target/release/dynfilm apply photo.jpg -f sample_recipes/01-clean-true-light.dynfilm -o out/photo_clean.jpg

# Batch-process a folder with automatic scene matching
./target/release/dynfilm apply ./photos/ --auto-scene ./sample_recipes/ -o ./out/

# Save resolved grading JSON and a visual QA contact sheet
./target/release/dynfilm apply photo.jpg -f sample_recipes/04-neon-night-bokeh.dynfilm -o out/photo_bokeh.jpg --save-grade --debug

# Inspect measured stats and solved parameters without rendering
./target/release/dynfilm inspect photo.jpg -f sample_recipes/10-hdr-crisp-vista.dynfilm
```

---

## Models (Offline ONNX Registry)

DynFilm ships with **zero bundled weights**. Models are stored in your local data directory and verified against pinned SHA-256 digests:

| Model ID | Slot | Approx. Size | Input | License | Purpose |
|---|---|---:|---:|---|---|
| `birefnet-general` | `matting` | ~928 MB | 1024 px | MIT | Subject matte extraction (hair, dark clothing, complex edges) |
| `depth-anything-v2-small` | `depth` | ~95 MB | 518 px | Apache 2.0 | Monocular depth map for 3-band depth bokeh & `near_bg`/`far_bg` |
| `siglip2-base-384` | `scene` | ~92 MB | 384 px | Apache 2.0 | INT8 vision embeddings for `--auto-scene` recipe matching |
| `segformer-b5-ade-640` | `scene-parse` | ~325 MB | 640 px | NVIDIA MIT/NC | 150-class scene parsing (`sky`, `night_sky`, `water`, `foliage`, `buildings`, etc.) |
| `segformer-b2-clothes` | `body-parse` | ~105 MB | 512 px | MIT | Full-body clothes & skin parsing (`clothing`, arms, legs, face box, hair, hat) |
| `face-parsing-b5` | `face-parse` | ~325 MB | 512 px | MIT / NC | 19-class tight-crop portrait parsing (`face`, `skin`, `neck`, fallback parts) |
| `yunet-2023mar` | `face-detect` | ~228 KB | 640 px | MIT | Multi-face detector with 5 alignment keypoints for roll rectification |
| `face-landmarker-478` | `face-landmark` | ~4.7 MB | 256 px | Apache 2.0 | 478-point roll-aligned face landmarker (`lips`, `mouth`, `eyebrows`, eye ROIs) |
| `iris-landmark-64` | `iris-refine` | ~2.6 MB | 64 px | Apache 2.0 | Stage-2 tight per-eye iris & eyelid refiner (manual placement from PINTO `049_iris_landmark`) |

Optional alternatives are also registered (`birefnet-portrait`, `segformer-b3-ade-512`, `ben2`, `rmbg-2.0`, `depth-anything-3`, `depth-pro`, `siglip2-naflex`, `mobileclip2-int8`). Run `dynfilm models list` to inspect installed models and slots.

### Pipeline & Memory Design

- **Single-stage batch passes:** `apply` runs Pass 0 (`scene`) → Pass 1 (`matting`) → Pass 2 (`depth`) → Pass 3 (`scene-parse`) → Pass 3b (`body-parse`) → Pass 4 (`face-parse`) → Pass 4b (`face-detect` + `face-landmark` + `iris-refine`) → Pass 5 (render), dropping ONNX sessions before rendering.
- **Zero wasted inference:** recipes without blur or region rules skip loading perception models entirely.
- **Recipe-independent detection:** eye, iris, and hair refinement read from an ungraded linear snapshot of the source photo so grading adjustments do not distort mask placement.
- **Persistent mask & landmark cache:** maps and compact 478-point landmarks (~5.7 KB/face) are cached per image SHA-256 + model ID so recipe tweaks re-render quickly.

*(Verify upstream model licenses before redistributing weights or using non-commercial checkpoints commercially.)*

---

## Recipes (`.dynfilm`)

Recipes are human-readable JSON (`.dynfilm` / `.json`) or TOML (`.toml`) files describing global mood, optics, and optional per-region rules. See **[dynfilm-recipe.md](dynfilm-recipe.md)** for the full schema and AI-authoring guide.

- **Relative grading (default):** `exposure_ev`, `temp_shift_k`, `tint_shift`, `sat_shift`, `vibrance`, `hue_shift`, `contrast`, `dehaze`, `sharpen`, `clarity`, and `whiten` adapt relative to each photo's starting values.
- **Absolute `target_color`:** any region can specify `"target_color": "#rrggbb"` with `"color_blend": 0.0..1.0` to recolor while preserving luminance, highlights, shadows, and texture (with a specialized salon-style curve for `hair` that preserves root depth and specular sheen).
- **Surface smoothing:** `"smooth": 0.0..1.0` runs a fast edge-preserving bilateral filter (e.g., gentle natural skin retouching without blurring eyes, lips, or pores).
- **Optics:** `"optics.mode"` supports `"none"`, `"depth_bokeh"`, and `"uniform_bokeh"` — blur only runs when explicitly enabled.

### Designing Recipes

Generate or refine recipes using any OpenAI-compatible local endpoint, keyword heuristics, or a reference photo:

```bash
# With an OpenAI-compatible server (default http://127.0.0.1:8080)
dynfilm design "moody night portrait with cool slate shadows and soft bokeh" -o night-mood
dynfilm design --refine "warmer highlights, stronger sharpness" -f night-mood.dynfilm -o night-mood-v2

# Without an LLM server
dynfilm design "crisp outdoor landscape" --no-llm -o crisp-out
dynfilm design --from-image reference.jpg -o ref-match
```

### Sample Recipes

| File | Look |
|---|---|
| [`sample_recipes/01-clean-true-light.dynfilm`](sample_recipes/01-clean-true-light.dynfilm) | Neutral, clean grade with whiter teeth and gently retouched skin |
| [`sample_recipes/02-golden-hour-glow.dynfilm`](sample_recipes/02-golden-hour-glow.dynfilm) | Warm amber light with golden foliage and soft background blur |
| [`sample_recipes/03-teal-orange-cinema.dynfilm`](sample_recipes/03-teal-orange-cinema.dynfilm) | Teal shadows against warm highlights and skin for a cinema look |
| [`sample_recipes/04-neon-night-bokeh.dynfilm`](sample_recipes/04-neon-night-bokeh.dynfilm) | Vivid night lights with cool shadows and strong depth bokeh |
| [`sample_recipes/05-silver-noir.dynfilm`](sample_recipes/05-silver-noir.dynfilm) | Dramatic black and white with deep tones and visible grain |
| [`sample_recipes/06-faded-memory.dynfilm`](sample_recipes/06-faded-memory.dynfilm) | Faded vintage film with lifted blacks, muted color, sepia shadows, and grain |
| [`sample_recipes/07-airy-pastel.dynfilm`](sample_recipes/07-airy-pastel.dynfilm) | Bright, airy pastel look with soft contrast and light background blur |
| [`sample_recipes/08-crimson-spotlight.dynfilm`](sample_recipes/08-crimson-spotlight.dynfilm) | Black and white scene with clothing recolored deep crimson |
| [`sample_recipes/09-fantasy-recolor.dynfilm`](sample_recipes/09-fantasy-recolor.dynfilm) | Surreal recolor with violet hair, blue eyes, plum lips, and magenta sky |
| [`sample_recipes/10-hdr-crisp-vista.dynfilm`](sample_recipes/10-hdr-crisp-vista.dynfilm) | Crisp, saturated landscape with deep sky, clear water, and detailed terrain |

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

## Development & Testing

```bash
# Run unit and integration tests
cargo test

# Verify lightweight non-ONNX build compiles cleanly
cargo check --no-default-features

# Verify SHA-256 checksums of installed models
./target/release/dynfilm models verify

# Dry-run inspection on a sample photo
./target/release/dynfilm inspect sample_photos/pexels-vinicius-quaresma-511530024-20841794.jpg -f sample_recipes/01-clean-true-light.dynfilm --json
```

Use the `--release` binary for real photo batches — unoptimized debug builds are substantially slower.

---

## License

Code is licensed under the **MIT License** (see [LICENSE](LICENSE)). Downloaded ONNX model weights remain under their respective upstream licenses listed above.
