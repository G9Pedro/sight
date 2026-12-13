# sight

Sight is a Rust CLI for reconstructing 3D geometry from overlapping images and measuring objects in calibrated views.

## Install

On macOS or Linux, run

```bash
curl --proto '=https' --tlsv1.2 -LsSf https://github.com/G9Pedro/sight/releases/latest/download/sight-cli-installer.sh | sh
```

On Windows, run

```powershell
powershell -ExecutionPolicy Bypass -c "irm https://github.com/G9Pedro/sight/releases/latest/download/sight-cli-installer.ps1 | iex"
```

Package managers install the same binary. Each command installs `sight`.

```bash
brew install G9Pedro/tap/sight
cargo binstall sight-cli          # prebuilt
cargo install --locked sight-cli  # from source, Rust 1.85 or later
npm install -g sight-cli          # Node.js 18 or later
```

Video input requires `ffmpeg` on PATH. Install `ffprobe` for duration detection. The [distribution guide](packaging/README.md) covers every package, WinGet and release archives. These commands work once the release is published.

## Reconstruct an image sequence

Place overlapping PNG or JPEG images in `capture/frames/`. Optional inputs include `capture/intrinsics.json`, per-frame masks in `capture/masks/`, and measurement requests in `capture/inputs.json`.

```bash
sight auto --input capture --out reconstruction
```

Read `reconstruction/result.json` for camera poses, warnings and the relative path to any PLY geometry. A result with `status` equal to `unavailable` explains why the reconstruction failed. Check `runtime.geometrySource` for stereo, silhouette and sparse reconstruction details. The silhouette IoU measures the hull before stereo fusion.

## Measure a known feature

Use `sight look frame.png` to locate pixels. For a bar with vertical edges near x = 60 and x = 84, try

```bash
sight edge-pair frame.png 60,100 84,100 --along 120 --polarity opposite
```

The result estimates separation in pixels. Choose edges that correspond to the physical reference. For example, measuring the gap between two rails requires their inner faces. With two named scene points, `--apply` refines each pick perpendicular to the edge in the selected view and preserves its along-edge uncertainty. Use `sight --help` for scene calibration, constraints and measurements.

## Interpret accuracy

Geometry in an `arbitrary_scale` frame has no fixed conversion to meters. A known length or other metric constraint is needed for physical measurements. Where reported, `errorM` estimates one standard deviation under the model assumptions. Pixel residuals, point density and silhouette overlap alone cannot establish sub-inch accuracy. Verify against independent dimensions at the working distance and resolution.

The same build and input give the same cameras, points and planes on every run, at any thread count. That is repeatability, not accuracy: a slightly different set of photos can still change which planes are found.

## Benchmark against known geometry

The [reference benchmark](bench/reference.py) renders twelve 512 × 384 views of four textured rectangular panels. It runs the release CLI twice per seed, with light sensor noise and then with stronger noise, blur and exposure changes. Each input contains only PNG images, fixed lens intrinsics and a known 760 mm camera baseline. The scorer keeps the geometry and camera poses separately.

Run from the repository root in a Python 3.12 virtual environment. On Windows use `target/release/sight.exe`.

```sh
cargo build --release --locked
python -m pip install --only-binary=:all: -r bench/requirements.txt
python -m unittest discover -s bench
python bench/reference.py target/release/sight --check
```

For a CPU camera-pose comparison on the same images, install `pycolmap==4.2.1` and add `--colmap`. Use `--seed 311` or another integer to vary texture and noise. Each run prints one JSON record per condition.

- Four camera centers determine a rigid alignment. The other eight determine position RMSE and median rotation error. Sight must supply metric coordinates. COLMAP receives the same scale through the baseline during scoring. Its CPU SIFT and incremental mapper use fixed intrinsics.
- Surface precision counts exported vertices close to the exact finite panels. Recall counts points on an approximately 5 mm reference grid close to an exported vertex. F1 combines both at 5, 12.7 and 25.4 mm. No surface alignment or trimming is applied.
- The scorer estimates the 12.7 mm step from the difference in median depths inside the two left panels, excluding a 20 mm rim. This tests the exported PLY with known regions. Automatic discovery of the panels and individual point accuracy are separate problems.
- The CI check requires all twelve poses, center RMSE at most 5 mm, median rotation error at most 0.5°, 90th-percentile surface error at most 25.4 mm, F1 of at least 90% at 25.4 mm and step error at most 6.35 mm. These limits apply to this synthetic target only.

## Dense quality presets

`sight auto --quality draft|standard|high|ultra` sets the finest depth-map width and how many views are used. `standard` is the default. Images are never enlarged, so `high` and `ultra` only help when the source is wider than 640 px. `runtime.denseQuality` in `result.json` records the choice.

| Preset | Width, scene / masked specimen | Views, scene | p90 surface error, light / degraded | F1 at 5 mm, light / degraded | Points, light |
| --- | --- | --- | --- | --- | --- |
| `draft` | 480 / 384 | 16 | 6.83 / 7.32 mm | 92.3 / 91.4% | 54,929 |
| `standard` | 640 / 560 | 24 | 2.87 / 4.08 mm | 93.8 / 93.4% | 94,534 |
| `high` | 960 / 840 | 48 | 0.89 / 2.37 mm | 95.9 / 95.3% | 203,928 |
| `ultra` | 1280 / 1120 | 72 | 0.64 / 2.07 mm | 96.8 / 96.2% | 355,304 |

Errors come from `python bench/reference.py target/release/sight --seed 589 --scale 4 --quality NAME`: one seed of the synthetic target rendered at 2048x1536. It has twelve views, so it does not measure the view limits. Masked specimens use up to 84 views at every preset.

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

## Stream a point cloud in the browser

```bash
sight auto --input capture --out reconstruction --tiles
sight tile --input reconstruction/dense.ply --out tiles
```

Both write a level-of-detail tile set, so a viewer loads a coarse cloud first and fetches detail where the camera needs it. The [tile guide](docs/tiles.md) covers the format, the three.js module in `web/` and the demo viewer.

## Compare two builds

```bash
sight bench --bin main=old/sight --bin new=target/release/sight
```

This renders scenes with a known surface, runs both binaries on them and marks each difference as better, worse or within noise. The [comparison guide](docs/bench.md) covers laser-scanned scenes and photo sequences.
