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

The CLI and WebAssembly kernel have no Cargo dependencies. See [native media and calibration](docs/native-media.md) for supported formats, build flags and measurement limits. The [distribution guide](packaging/README.md) covers every package, WinGet and release archives. These commands work once the release is published.

## Scripting and reliability

Use `sight cad --help` for export flags, or `sight cad --help --json` for the command schema. The standalone CAD command needs explicit export switches.

```sh
sight cad run --out parts --step --dxf
sight solve scene.json --dry --strict > fit.json
sight explain scene.json --strict
sight auto --input capture --out run --strict
```

| Exit | Meaning |
| --- | --- |
| 0 | Command completed |
| 1 | Command failed, returned `ok: false`, or a requested output failed |
| 2 | Computation unavailable |
| 3 | Strict reliability check stopped the pipeline |

JSON remains on stdout on failures. An edit may still save the scene while waiting for more evidence. Use `--no-solve` to collect observations without requesting a fit. MCP reports computation failures with `isError` and preserves structured results when available.

For solve, explain and auto, inspect `reliability.status`, `blockers`, `cautions` and `action`. A blocked fit suppresses readiness. Review indicates a warning or incomplete evidence. Conditional means these checks found no issue. Precision remains conditional on the lens, scale and noise model. A small `errorM` cannot verify an object identity. The optional `--strict` flag exits 3 on review or blocked results, even when the numerical computation completed. Check the requested tolerance separately.

An extreme-scale warning compares a metric result against the largest known bar or rectangle side. A ratio above 10,000 prompts review and disables readiness for that result. This heuristic can flag legitimate large surveys. Automatic reconstruction also reports missing metric scale, partial registration, optical residual patterns and repeated texture when detected. A wrong reconstruction can still fit its observations.

## Reconstruct an image sequence

Place overlapping PNG or JPEG images in `capture/frames/`. Optional inputs include `capture/intrinsics.json`, per-frame masks in `capture/masks/`, and measurement requests in `capture/inputs.json`.

```bash
sight auto --input capture --out reconstruction
```

Read `reconstruction/result.json` for camera poses, warnings and the relative path to any PLY geometry. A result with `status` equal to `unavailable` explains why the reconstruction failed. Check `runtime.geometrySource` for stereo, silhouette and sparse reconstruction details. The silhouette IoU measures the hull before stereo fusion.

[`model.json`](docs/model-json.md) beside it holds the solved lenses with distortion, camera poses with covariance and timestamps, and the sparse tracks with their observed pixels. `--sparse-only` solves those without building a dense cloud. [`sight solve scene.json --model reconstruction`](docs/warm-start.md) starts a survey solve from those cameras.

To reconstruct one structure from a long capture, pass `--roi roi.json`. See [region of interest](docs/dense-roi.md).

A stereo cloud comes with one uncertainty value and one view count per point, named by `geometry.sigmaFile` and `geometry.supportFile`. See [dense evidence](docs/dense-evidence.md) for the format and its limits.

## Measure a known feature

Use `sight look frame.png` to locate pixels. For a bar with vertical edges near x = 60 and x = 84, try

```bash
sight edge-pair frame.png 60,100 84,100 --along 120 --polarity opposite
```

The result estimates separation in pixels. Choose edges that correspond to the physical reference. For example, measuring the gap between two rails requires their inner faces. With two named scene points, `--apply` refines each pick perpendicular to the edge in the selected view and preserves its along-edge uncertainty. Use `sight --help` for scene calibration, constraints and measurements.

## Interpret accuracy

Geometry in an `arbitrary_scale` frame has no fixed conversion to meters. A known length or other metric constraint is needed for physical measurements. Where reported, `errorM` estimates one standard deviation under the model assumptions. Pixel residuals, point density and silhouette overlap alone cannot establish sub-inch accuracy. Verify against independent dimensions at the working distance and resolution. `subInchReady` is true only when `errorM` is at most 25.4 mm and at least five independent held-out checks of the same kind pass. [Sub-inch claims](docs/claims.md) describes how to supply them.

The same build and input give the same cameras, points and planes on every run, at any thread count. That is repeatability, not accuracy: a slightly different set of photos can still change which planes are found.

## Audit a measurement from a source build

```sh
sight prove web/prove.json
sight capture web/capture.json
sight motion web/motion.json
sight auto --input capture --out comparison --frame-lenses
```

[Prove and the offline Wasm lab](docs/proof.md) test proposed lengths, angles and correspondences against independent observations. [Capture](docs/guide.md) forecasts a six-axis camera move. [Motion](docs/motion.md) fits time-indexed tracks and camera timing. [Edge CAD](docs/edge_cad.md) fits a calibrated rectangular extrusion with an optional centered through-bore directly to image gradients. See the [solver map](docs/solver.md) for module boundaries and tests.

`solve` and `explain` share the same fit and uncertainty envelope. Invalid covariance gives a null error and a reason. Check warnings, `scaleResiduals` and rank diagnostics even when reprojection errors look small. Two claims about the same distance separated by more than five combined standard deviations stop the solve. A single incorrect reference may leave no pixel evidence.

Inspect `runtime.captureDiagnostics` for per-view lens values, residual patterns and repetitive features. For unmasked captures, Sight tests focal drift and optical-center shifts after subpixel alignment. The default treats supplied intrinsics as nominal. Set `"fixed": true` in `intrinsics.json` to lock them. The optional `--frame-lenses` flag (MCP `frameLenses`) also tests joint focal and center changes earlier in the solve on uncalibrated inputs. A selected adjustment triggers a review warning. See [calibration selection and its limits](docs/native-media.md#automatic-lens-drift-checks).

`--control control.json` (MCP `control`) registers the solve to surveyed points, planes, scale bars and plumb lines picked in the frames. `sight register` does the same for cameras solved earlier, and with `--joint` adjusts cameras, lenses and tracks against the control. See [registering a solve to control](docs/control.md).

Without intrinsics, Sight compares several focal hypotheses and reports a verdict per lens in `runtime.captureDiagnostics.calibration`. A focal length the images cannot determine blocks reliability with `focalUnobservable`. `--focal-prior 5100:3%` (MCP `focalPrior`) supplies an independent estimate. See [self-calibration](docs/solver.md#self-calibration-of-unknown-lenses).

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
```

Use local MP4/MOV files. URL downloads are unsupported. The decoder selects independently coded samples, so an exact requested timestamp may fall between available frames. Add `--ffmpeg` to decode VP9 or AV1 video in MP4, WebM or MKV through an installed FFmpeg.

`--max-frames N` is the keyframe budget (default 72). Each take gets a share of it by how far its picture moves, is cut into that many slots, and gives the sharpest frame of each slot. Frames that barely differ from the one before (hovering, a static shot) are dropped, and hard cuts inside one video split it into takes (`clip-t01`, `clip-t02`). `warnings` in `result.json` says what was decoded, kept and dropped.

Repeated structure can fold the solved camera path back on itself with low reprojection error. Sight blocks a take with repeated folds (`foldedPath`) and reports each one in `runtime.captureDiagnostics.path`. See [camera path check](docs/native-media.md#camera-path-check).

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

## Agent-native spatial intelligence

Every `sight` command emits structured JSON and is designed for both headless AI agents and interactive engineering workflows:

### Built-in MCP server (zero dependencies)

Wire `sight` into any MCP-compatible agent (Claude Code, Codex, Antigravity, Cursor, T3 Code) with one entry:

```json
{
  "mcpServers": {
    "sight": { "command": "sight", "args": ["mcp"] }
  }
}
```

`sight mcp` speaks JSON-RPC 2.0 over stdio and exposes **23 typed spatial tools** (`sight_prove`, `sight_capture`, `sight_motion`, `sight_edge_cad`, `sight_doctor`, `sight_inspect`, `sight_auto`, `sight_grab`, `sight_render`, `sight_query`, `sight_cad`, `sight_mesh`, `sight_tile`, `sight_report`, `sight_splat`, `sight_gpu_bench`, `sight_map`, `sight_model`, `sight_scene`, `sight_look`, `sight_priors`, `sight_schema`, `sight_guide`), plus MCP resources (`sight://guide`, `sight://schema`, `sight://priors`) and workflow prompts.

### Zero-dependency native GPU compute & 3D Gaussian Splatting (`--device gpu`, `sight splat`)

`sight` dynamically loads the system OpenCL runtime (`OpenCL.dll` / `libOpenCL.so` / OpenCL framework) with **zero external GPU crate dependencies**, JIT-compiling native GPU kernels for:

- **Shared-memory tiled 128-D descriptor matching** (`__local` SRAM tiles + single-sync pipelined batching) & **ASIFT wide-baseline rescue** for sparse or extreme-viewpoint captures.
- **Blur & specular-robust photogrammetry** (unsharp deblur + soft-knee specular highlight compression + trimmed top-K multi-view cost).
- **ACMH Red-Black Checkerboard PatchMatch MVS + Planar-Prior Low-Texture Wall Completion** on GPU, eliminating blank-wall holes while running seamlessly with CPU fallback (`--device auto|gpu|cpu` or `SIGHT_DEVICE`).
- **GPU 3D Gaussian Splatting (`sight splat`, `sight auto --splat`)** with forward/backward/Adam optimization, novel-view PNG evaluation, and standard Inria/SuperSplat binary `splats.ply` export.

```bash
sight gpu-bench --n 4096 --pretty                         # verify GPU vs CPU throughput & precision
sight auto --input capture --out run --quality high --device gpu --splat --cad --mesh --render --report
sight splat run --frames capture/frames --out run/splat --steps 60
```

### Floor plans, WGS84 GeoJSON maps & universal 3D model export (`sight map`, `sight model`)

Exact WGS84 ↔ local tangent plane ENU conversion through ECEF ([frames](docs/solver.md#geographic-frames)), scan-to-map Sim(2) georeferencing, vector architectural drafting, and one-command watertight 3D export into 6 industry formats simultaneously:

```bash
sight map draw run --out run/blueprints                   # floorplan.svg, elevations.svg, floorplan.dxf, floorplan.geojson
sight map align run --footprints site.geojson --out run   # Sim(2) scan-to-GeoJSON georeferencing
sight model site.geojson --out model-pack                 # exports .glb, .obj+.mtl, .stl, .usda, .dxf, .geojson + SVGs
sight map draw site.geojson --origin-height 1500          # frame origin at 1500 m ellipsoidal height
sight map draw plan.geojson --crs local                   # coordinates already in local metres
```

GeoJSON without a declared CRS is read as WGS84 (RFC 7946). Declare `crs` in the file or with `--crs`, and set the frame with `--origin LON,LAT[,H]` or `--origin-height M`.

### Local video keyframe extraction (`sight grab`)

Select keyframes near timestamps or within time windows from a local movie, writing an `inputs.json` ready for `sight auto` or `sight view`:

```bash
sight grab flyover.mp4 --at 12:34,15:02,18:45 --res native --out frames
sight grab flyover.mp4 --start 04:10 --end 05:00 --every 3 --res 4k --out frames
sight auto --video flyover.mp4 --start 04:10 --end 05:00 --out run --cad --render
```

`--select parallax` splits a movie or frame directory at cuts and spaces keyframes in each shot by overlap and parallax, for the whole frame or per target. See [keyframes](docs/keyframes.md).

```bash
sight grab flyover.mp4 --select parallax --start 04:10 --end 05:00 --out shots
```

### Self-discovery, preflight and universal inspection

```bash
sight doctor                      # check version, GPU device, CPU threads, priors, native capabilities
sight inspect <any-path>          # orient on any auto run, PLY, mesh, CAD, tileset, scene, or capture folder
sight schema [command]            # machine-readable JSON contract for every CLI command
sight guide [topic] [--md]        # concise agent workflow playbooks
sight <command> --help [--json]   # focused per-command help or JSON schema
```

### Zero-GPU 3D rendering (`sight render`)

Render point clouds, reconstructed camera frustums, CAD wireframes, and 3D dimension callouts in pure Rust with no GPU or browser required:

```bash
sight render run --views sheet --out run/sheet.png        # 4-panel engineering contact sheet (Persp + Top/Front/Side)
sight render run --views modes --out run/modes.png        # 4-mode diagnostics (Shaded, Elevation, Normals, CAD+Cameras)
sight render run --views turntable --frames 8 --out run/turntable
```

### 3D spatial query & calibration engine (`sight query`)

```bash
sight query run stats                                                   # AABB, PCA OBB, upright bounds, point spacing
sight query run measure plane-1 cylinder-1                              # 3D distance, plan, rise, angle & CAD clearance
sight query run nearest 0,0,1.5 --k 5                                   # k-nearest surface points & normals
sight query run slice up=2.0 --svg run/floorplan.svg                    # cross-section area, hull & vector SVG blueprint
sight query run/dense.ply diff truth.ply --out-heatmap run/diff.ply     # accuracy, completeness, Chamfer, F1 & error cloud
sight query run calibrate --from 0,0,0 --to 2,0,0 --length 4.0m         # promote arbitrary_scale to metric local frame
```

### Standalone zero-CDN interactive 3D showcase (`sight report`)

```bash
sight auto --input capture --out run --quality high --mesh --cad --tiles --render --report --progress
sight report run --out run/report.html --title "Site Survey"
```

`sight report` compiles a single offline HTML file with an embedded WebGL2 point-cloud, camera-frustum, and CAD-wireframe viewer, interactive 3D point-to-point caliper, shading modes, pipeline stage timings, and CAD metrology tables.

### End-to-end showcase

Reproduce the complete 9-stage RTX GPU + agent spatial showcase (24-view 18.5 m architectural tower → live GPU vs CPU benchmark → metric calibration → CAD/STEP/DXF → GLB mesh → streaming tiles → zero-GPU contact sheets → GPU 3D Gaussian Splatting → WGS84 GeoJSON blueprints & 6-format universal 3D model export → standalone WebGL2 report → live MCP session):

```bash
cargo build --release --locked
cargo run --release --example showcase -- --out showcase
```
