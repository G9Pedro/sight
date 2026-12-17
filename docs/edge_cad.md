# A solid from silhouette gradients

Run `sight edge-cad request.json`, pipe JSON to `sight edge-cad -`, or pass the same object to `sight_edge_cad` over MCP. This native operation reads local PNG or JPEG files. It needs no depth map, cloud, point picks or preliminary mesh.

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
