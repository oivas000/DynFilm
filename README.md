# `dynfilm`

Offline Rust CLI for adaptive color grading and optical lens bokeh driven by intent-based `.dynfilm` recipes.

- Measures each photo first (luminance percentiles, lifted haze, color cast, skin tones, yellow-tinted whites, bright hotspots).
- Solves concrete develop JSON for `lightcraft-cli` and optical aperture bokeh parameters for `photocraft-cli`.
- Optional offline ONNX perception (`ort`, enabled by default) for subject matting, monocular depth, and scene embeddings.
- Optional OpenAI-compatible HTTP client (`http://127.0.0.1:8080` by default) for `dynfilm design` and `--refine`.
- Never overwrites source photos. Exports full-resolution 4:4:4 JPEG (`q95`), 16-bit PNG, or 16-bit TIFF.

## Requirements

- Rust toolchain (`cargo`)
- `lightcraft-cli` (`>= 0.24.0`) for color grading
- `photocraft-cli` (`>= 0.23.1`) for optical lens blur (optional if using `--no-blur`)

## Build & Test

```bash
# Default build (includes ONNX Runtime support via `ort`)
cargo build --release

# Lightweight build without ONNX Runtime
cargo build --release --no-default-features

# Run unit tests
cargo test
```

## Usage

```bash
# Inspect image stats and solved LightCraft parameters (no rendering)
dynfilm inspect photo.jpg -f recipes/night-editorial-slate.dynfilm

# Apply a recipe to a single photo (saves grade JSON + QA contact sheet)
dynfilm apply photo.jpg -f recipes/night-editorial-slate.dynfilm -o photo_slate.jpg --save-grade --debug

# Batch-process a folder with automatic recipe matching
dynfilm apply ./photos/ --auto-scene ./recipes/ -o ./out/

# Design a recipe from a local OpenAI-compatible server (default http://127.0.0.1:8080)
dynfilm design "moody night portrait with cool shadows" -o my_look.dynfilm
dynfilm design --refine "warmer highlights, stronger bokeh" -f my_look.dynfilm -o my_look_v2.dynfilm

# Design without an LLM server
dynfilm design "night editorial portrait with bokeh" --no-llm -o my_look.dynfilm
dynfilm design --from-image reference.jpg -o ref_look.dynfilm

# Manage offline ONNX model weights (~/.local/share/dynfilm/models)
dynfilm models list
dynfilm models fetch birefnet-general
dynfilm models verify

# List supported per-object / per-part region keys for recipes
dynfilm regions
```

## Environment Variables

| Variable | Default | Purpose |
|---|---|---|
| `DYNFILM_LLM_URL` | `http://127.0.0.1:8080` | OpenAI-compatible endpoint used by `dynfilm design` |
| `DYNFILM_LLM_MODEL` | unset | Optional `model` field sent in chat completion requests |
| `DYNFILM_DATA_DIR` | `~/.local/share/dynfilm` | Root directory for `models/` and `cache/` |
