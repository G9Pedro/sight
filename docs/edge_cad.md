# A solid from silhouette gradients

Run `sight edge-cad request.json`, pipe JSON to `sight edge-cad -`, or pass the same object to `sight_edge_cad` over MCP. This native operation reads local PNG or JPEG files. It needs no depth map, cloud, point picks or preliminary mesh.

A request with a `shape` key runs the [multi-view edge fit](#multi-view-edge-fit) for boxes, cylinders and spheres. Any other request runs the extrusion fit described first.

The model is a rectangular extrusion in the calibrated world frame. The six unknowns are center XYZ and positive side lengths XYZ. Optionally fit a seventh parameter, the diameter of a centered circular cut along Z. The right angles, axis directions, center of the bore relative to the extrusion, and through-cut topology are **assumptions**. A visible rim alone cannot distinguish a blind hole from a through hole. Omit `boreDiameterM` for a solid block. Arbitrary profiles, fillets and inferred camera poses are outside this operation.

## Input

This example assumes 640 × 480 captures with cameras aimed along world +Z. Replace the paths, calibrations and seeds together. The example camera centers lie on opposite sides of the part in X.

```json
{
  "centerM": [0, 0, 0],
  "sizeM": [0.24, 0.18, 0.08],
  "boreDiameterM": 0.064,
  "sigmaPx": 0.6,
  "scaleSigmaRel": 0.002,
  "views": [
    {
      "image": "left.png",
      "camera": {
        "f": 800, "cx": 320, "cy": 240,
        "r": [1,0,0, 0,1,0, 0,0,1], "t": [0.18,0.12,1], "k1": 0
      }
    },
    {
      "image": "right.png",
      "camera": {
        "f": 800, "cx": 320, "cy": 240,
        "r": [1,0,0, 0,1,0, 0,0,1], "t": [-0.18,-0.12,1], "k1": 0
      }
    }
  ],
  "stepPath": "measured.step",
  "qc": {
    "nominalM": [0.24, 0.18, 0.08, 0.064],
    "toleranceM": [0.002, 0.002, 0.002, 0.001]
  }
}
```

- Supply 2–32 distinct views. Use Sight's camera convention with row-major rotation and world-to-camera coordinates `R X + t` in metres, positive depth, focal length and principal point in pixels, and optional Sight radial distortion `k1`. Express the cameras in the part frame. Vary the angle enough to resolve depth.
- Seed all projected contours within about 8 pixels. The search narrows from ±10 to ±4 pixels. Choose views with contrast against the background and minimal clutter or overlapping edges.
- Set `sigmaPx` to the estimated one-sigma localization noise (0.1–2 px). Optional `scaleSigmaRel` gives a shared fractional one-sigma uncertainty in the metric scale. Zero, the default, assumes exact scale. The estimate does not include lens or pose uncertainty.
- Optional `qc` vectors list X, Y, Z and, when present, bore diameter. Tolerances are positive half-widths. The fit never uses nominal dimensions as evidence.
- Optional `stepPath` creates a new STEP file. Existing files are refused. Without a path Sight still builds the B-rep and runs its STEP topology checker in memory. Relative paths use the process working directory.

## What to inspect

Sight projects front/back face transitions and visible near rims. At each sample it searches along the projected normal, rejects ambiguous peaks and refines the intensity transition by gradient centroid. Iterative robust least squares couples all views with the analytic perspective and distortion Jacobians. Each contour contributes at most one independent sample of weight, even though it has multiple gradient probes.

An `estimated` result includes dimensions, a local linearized two-sigma interval per dimension, projected RMS, worst supported contour RMS and STEP counts. The inverse undamped normal matrix uses the larger of supplied pixel noise and observed RMS. Shared scale variance is added to each marginal variance. An interval wholly within the nominal band gives `inside`, wholly disjoint gives `outside`, and overlap at a boundary gives `indeterminate`. These are conditional comparisons. They do not establish calibrated coverage, manufacturing readiness or inspection certification. STEP carries geometry in metres. Retain the JSON alongside it for uncertainty and comparisons.

An `unavailable` result gives the reason and emits no file. Causes include weak contours, deficient rank, nonconvergence, inconsistent residuals and unresolved dimensions. Bad requests, duplicate views and I/O failures are errors. A repeated edge pattern can still attract a locally consistent incorrect fit. Validate against independent measurements.

Run `cargo test --lib edge_cad` for a synthetic multi-camera ray/box intersection fixture with a dark bore, a closed seven-face STEP check, nominal comparisons and a blank-image refusal.

## Multi-view edge fit

A request with a `shape` refines a seeded primitive against the edges in native-resolution crops around it. Inputs and results follow the `EdgeSolver` contract of Elonmap's production pipeline. This mode writes no STEP file.

Conventions: metres with z up, pixel centres at integers, cameras looking along +z with +y down, and quaternions `[x, y, z, w]` that rotate camera or shape axes into the world.

```json
{
  "shape": {"type": "cylinder", "from": [12.2, -7.7, 0], "to": [12.2, -7.7, 13.8], "radius": 4.7},
  "params": {"radius": {"priorSigma": 0.5}},
  "lenses": [{"id": "main", "width": 3840, "height": 2160, "fx": 2700, "fy": 2700, "cx": 1919.5, "cy": 1079.5}],
  "video": {"path": "orbit.mp4", "offsetS": 30},
  "views": [
    {"camera": {"frame": "f120", "at": 34.0, "lens": "main", "center": [190, 0, 100],
                "quat": [0.591574, 0.617748, -0.374194, -0.358339], "poseSigmaPx": 1.0}}
  ],
  "options": {"splitHalf": true}
}
```

### Shapes and parameters

| `shape` | Fields | Parameters |
|---|---|---|
| `box` | `center`, `size`, optional `quat` | `x`, `y`, `width`, `length`, `height`, `yawRad`, `base` |
| `cylinder` | `from`, `to`, `radius`, optional `inner` | `x`, `y`, `radius`, `height`, `base`, then `tilt1Rad`, `tilt2Rad` with `model.tilt` |
| `sphere` | `center`, `radius` | `x`, `y`, `z`, `radius` |

- A box must stand upright. Its yaw is free.
- A plumb cylinder without tilt reports world coordinates. Any other cylinder reports `x`, `y` and `base` as offsets from its seed along its own axes. One leaning more than 10° names them `across1`, `across2` and `length`. Read the fitted `shape` to avoid that mapping.
- `base` of a seated body is fixed by default.
- `params` maps a name to any of `priorSigma`, `fixed`, `min` and `max`. A prior on a parameter fixed by default frees it.
- `model` selects edges: `seated` (default true for upright bodies), `baseEdges` (default true), `farRim` (set false for domed roofs and rails), `polarity` (+1 when the body is always brighter, -1 darker), `wall` (range of the cylinder length to sample, default `[0.1, 0.9]`), `ends` (`[from, to]` rims), `tilt` and `minLatitudeDeg` for spheres.

### Views

- Each view has a `camera` and either an inline `lens` or a `camera.lens` naming an entry of `lenses`. Lenses take Brown-Conrady `k1`, `k2`, `k3`, `p1`, `p2`. `id` defaults to `camera.frame`.
- Without an `image`, Sight reads the frame of `video` shown at `camera.at`, less `offsetS`. It keeps only the luma of a crop around the seed. The video must have the lens's size.
- An `image` is a full frame by default. Give `origin` when the file is already cropped, or `crop` (`{x, y, width, height}`) to choose the region. `scale` is image pixels per full-frame pixel.
- `masks`, per view or for all, lists `[x, y, w, h]` rectangles in full-frame pixels to ignore. `encoding` is `srgb` (default) or `linear`.
- Views that miss the target are dropped. Above `maxViews` (default 24), Sight keeps views spread evenly along the arc.

### Options

`searchPx` is the capture range, by default 10 px or twice the widest prior, up to 40 px. `poseSigmaPx` overrides each camera's `poseSigmaPx`, `cov` or `reprojPx`. `maxIterations` defaults to 25. `occluders` lists shapes, cones included, that hide edges behind them. `splitHalf` refits each half of the arc when at least 8 views remain. `scaleSigmaPpm` widens `sigmaM` and `splitHalfM` and leaves `cov` alone.

### Result

The result carries the `EdgeSolution` fields `status`, `values`, `cov`, `sigmaM`, `splitHalfM`, `priorDominated`, `views`, `offsets`, `groups`, `arcDeg`, `gsdM`, `rmsPx`, `support` and `reason`, followed by `names` of the parameters, the fitted `shape` and the `crops` read.

- Each view gets a 2D offset that absorbs pose error, and an inner constraint keeps the offsets from shifting the body as a whole. `offsets` follow observed = projected + offset. Absolute position therefore keeps the pose error, while sizes largely shed it.
- Edges and views without support drop out one by one. `groups` lists every expected edge, including those with no support.
- `cov` is row-major over all parameters, with zero rows for fixed ones. It combines the joint covariance, a sandwich clustered by view and by quarter of the arc, the gauge uncertainty and a 0.1 px systematic floor.
- `priorDominated` names parameters held mostly by their prior, and a height that no base edge supports.
- `status` is `weak` for low support, fewer than 6 views, an arc under 30°, large residuals or offsets, a parameter at its bound or disagreeing halves. It is `failed`, with `reason` and no `shape`, when the edges cannot determine the fit.

### Accuracy

On 192 synthetic fits of a 9 m tank and an 18 m box seen from 200 m in 16 views, with 0.5 to 8 px of pose error, partial arcs, drift, clutter and uncorrected gamma, 99% of parameters fell within two sigma and none failed. Box sides were 2.8 mm rms off at 2 px of pose error. These fixtures have exact intrinsics and scale and ideal shapes, so expect larger errors on real footage. `cargo test --release --lib full_coverage -- --ignored --nocapture` reruns them.
