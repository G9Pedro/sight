# sight

Standalone pure-Rust spatial geometry and sub-inch 3D reconstruction CLI for agents and developers.

`sight` takes photos, videos, masks, and optional map, scale, or depth priors and builds calibrated 3D camera models, dense geometry, and dimension measurements with propagated uncertainty (`errorM`).

## Install

Global npm CLI:

```bash
npm install -g github:G9Pedro/sight
```

Or from source with Cargo:

```bash
cargo install --git https://github.com/G9Pedro/sight
```

## Quick start

```bash
sight --help
sight priors
sight init scene.json
sight solve scene.json --full
```

## Video to an upright scene

```bash
sight auto --video castle.mp4 --out scene --pretty
sight auto --video take1.mp4 --video take2.mp4 --out scene     # each file is a take
sight auto --video clips/ --out scene                          # every video in a directory
sight auto --video https://example.com/watch?v=ID --out scene  # fetched with yt-dlp
```

`--video` needs `ffmpeg` and `ffprobe` on PATH, and `yt-dlp` for URLs (downloads land in `<out>/video/`, capped at 1080p; `--video-height 2160` raises the cap for downloads and decoding).

`--max-frames N` is the keyframe budget (default 72). Each take gets a share of it by how far its picture moves, is cut into that many slots, and gives the sharpest frame of each slot. Frames that barely differ from the one before (hovering, a static shot) are dropped, and hard cuts inside one video split it into takes (`clip-t01`, `clip-t02`). `warnings` in `result.json` says what was decoded, kept and dropped.

`result.json` carries a `scene` block that says how to stand the reconstruction upright and frame it. Geometry and camera poses stay in the engine's frame; `scene` only reports the transform.

| Field | Meaning |
| --- | --- |
| `up`, `upConfidence`, `upMethod` | Unit gravity-up in the output frame, 0 to 1 confidence, and how it was found: `camera-right-null-space` (a gimbal keeps roll at zero, so up is orthogonal to every camera's right vector), `dominant-plane-normal` (cameras share one heading: normal of the main plane of the sparse points) or `camera-up-average` (last resort) |
| `lowConfidence` | `true` when `upConfidence` is under 0.5: check before relying on it |
| `focus`, `focusMethod` | The point the cameras look at: `optical-axis-intersection`, else `point-median`, else `camera-centroid` |
| `radius` | Median camera distance to `focus` |
| `groundHeight`, `groundConfidence` | Suggested ground plane `dot(x, up) = groundHeight`, the lowest well-populated level of the sparse points; confidence falls when points continue below it (a slope or hill) |
| `toUpright` | `rotation` (row-major 3x3) and `translation` with `x' = rotation * x + translation`: +Y is up, `focus` is the origin, the first camera sits over +Z |
| `notes` | Why a fallback was taken |
