# Where to change the solver

| Responsibility | Entry point | Invariant |
| --- | --- | --- |
| Camera convention | `src/geom/frames.rs` | Row-major world to camera, positive depth, pixel Y down. Apply distortion after projection. |
| Scene validation | `src/problem/compile.rs` | Resolve names once. Contradictory distances on an unordered edge fail before fitting. |
| Fitting and uncertainty | `src/solve/measurement.rs`, `src/solve/uncertainty.rs`, `src/solve/evidence.rs` | Use analytic measurement gradients where defined. A widened error cannot repair a singular covariance. |
| Output | `src/solve/reporting.rs`, `src/solve/planning.rs` | Explain reuses the report fit and lens scan. Attribution describes the local linear fit. |
| Automatic cameras | `src/sfm.rs`, `src/ba/bundle.rs`, `src/ba/frame_lenses.rs` | Compare alternative lens fits on reserved observations. Keep original observation order for final refinement. |
| Projection and elimination | `src/geom/projection.rs`, `src/linalg/landmark.rs`, `src/linalg/schur.rs` | Use the same camera convention and point inverse. Preserve each graph's parameter ordering. |
| CLI and MCP | `src/cli/outcome.rs`, `src/mcp.rs` | Keep transport errors distinct from an unavailable measurement. Reuse command dispatch. |
| GPU transfer | `src/gpu.rs`, `src/gpu/compute.rs`, `src/gpu/kernels.cl` | Only sealed numeric values cross the FFI boundary. Finish writes into borrowed memory before returning. Keep packed offsets exactly representable. |
| Mesh and tile ingestion | `src/ply.rs`, `src/mesh_io.rs`, `src/tiles/layout.rs` | Share header and stride checks. Use `decode_ply` to match on `PlyError`. `parse_ply` returns the shared library error. |
| Drawing and interchange | `src/blueprint/`, `src/geomap/` | Keep layer order stable. Read local or geographic plans before extrusion and export. |
| Capture diagnostics | `src/auto/diagnostics.rs` | A null field means insufficient support. Residual patterns alone cannot establish the optical cause. |
| Dense geometry and CAD | `src/dense.rs`, `src/cad/detect/fragments.rs`, `src/edge_cad.rs` | Keep depth fusion, plane consolidation and direct image fitting separate. |
| Interfaces | `src/kernel.rs`, `wasm/kernel.rs` | Decode once into a typed job. Filesystem operations stay native. |

## Solver boundaries

Both graphs stream cross terms through `LandmarkInverse::eliminate` and recover landmark increments with `LandmarkInverse::recover`. The survey graph stores indexed coupling rows. Automatic bundle adjustment stores separate column and value arrays for contiguous updates. Keep the input ordering and the graph-specific damping policy when changing either storage adapter. The dense Cholesky comparison and the hand-calculated unsorted landmark test check these contracts.

A `CameraJacobian` maps a displacement in camera coordinates to a pixel change. Pull it back through the world-to-camera rotation to obtain a `WorldJacobian`. For a rotation increment with independent translation, use the rotated point R X. For a rotation of the entire camera frame, use R X + t. Survey cameras also transport the increment through the left Jacobian at the fitted rotation vector. Keep each lens model's distortion convention. The automatic lens uses forward Brown–Conrady distortion and the survey lens uses an inverse radial coefficient.

Use `TrackObservation` with `refine_track` for borrowed camera, lens and pixel inputs. The positional `refine_point_3d` interface delegates to the same kernel. For capture planning, `Camera::linearize_visible` checks depth and lens inversion before returning pose and point derivatives.

Named measurements resolve to coordinates, diameters, lengths and angles in `src/solve/measurement.rs`. Use `Fit::measurement_gradient` for those quantities and `Fit::parameter_error` for individual fitted parameters. Undefined derivatives and invalid variances cannot establish precision. `Fit::grad` remains a numerical fallback for arbitrary functions and an independent check for analytic derivatives.

## Input ownership

The decoded feature cache belongs to an ingested packet. Start a new packet when the input changes. Rust struct literals must supply `feature_cache: Default::default()` or use a default update. Explicit `AutoArgs` construction must set `frame_lenses` (default false). Repeated video paths remain distinct strings, including embedded newlines.

Run `cargo test --locked --lib --tests` and the WebAssembly checks in [the proof guide](proof.md). For an accuracy claim, reserve independent captures with surveyed dimensions. Compare identical inputs, quality and thread settings. Report registration failures, coverage, surface and pose error independently from reprojection error. Keep the default shared-lens run as a control.

## Library errors and agent responses

Functions that previously returned a string error now return `sight::error::Result<T>`.
Match `sight::Error` or use `error.code()` for a stable category. To migrate
a consumer that displays errors, convert at its UI boundary with
`.map_err(|error| error.to_string())`. File and JSON errors preserve their
sources. Context adds a label without changing the code. Match `error.root()`
to access the underlying typed variant.

CLI and MCP errors retain the human-readable `error` and add `errorCode`.
For `scale_conflict`, `witness` includes endpoints, both readings with
their metre values and uncertainties, and the disagreement in combined
standard deviations. MCP returns the same failure in `structuredContent`
and text. A well-formed proof request may return `status: unavailable`
when observations cannot support a measurement. Check status before using
dimensions or tolerances.

## Edge factors and bounds

`sight solve` accepts observations that lie anywhere on an edge, and limits on lengths. Each pixel below is one residual row. `px` takes one `[x, y]` or a list, and `sigmaPx` defaults to the scene's `clickPx`. `source` is optional and is echoed in the report.

```json
"cylinders": {
  "tank": { "axisPoint": "cap", "silhouettes": { "A": [{ "px": [[812, 400], [810, 640]], "sigmaPx": 0.7 }] } },
  "pipe": { "axisEnds": ["p0", "p1"], "silhouettes": { "A": [{ "px": [500, 300], "inside": [0, 1] }] } }
},
"edges": [{ "name": "eave", "a": "ta", "b": "tb", "seen": { "A": { "px": [[400, 310], [700, 330]] } } }],
"bounds": [{ "name": "clear height", "kind": "rise", "a": "a", "b": "ta", "minM": 12.2, "sigmaM": 0.1, "source": "permit" }]
```

- **Silhouettes.** One silhouette fixes the radius of a cylinder whose axis is known. `axisPoint` gives an upright axis and `axisEnds` an axis in any direction. `inside` is the image direction from the silhouette toward the body. Without it the side is read from the axis. A cylinder with no axis needs `inside` on each silhouette, unless a `limbs` pair places it, and enough silhouettes from different views to fix position and radius. A `limbs` entry holding a single edge is read as one silhouette.
- **Edges.** Samples lie on the infinite line through `a` and `b`. A point needs no pick of its own when edges in several views, or edges and other constraints, fix it.
- **Bounds.** `kind` is `distance` (default), `length`, `plan`, `rise`, `height`, `z` or `diameter`, with the meaning it has in `measures`. Give `minM`, `maxM` or both, and `sigmaM`. A bound costs nothing inside its interval and `(excess / sigmaM)²` outside it. Bounds do not supply scale. They are left out of chi-squared, degrees of freedom, rank and covariance, so reported errors describe the evidence alone. The report lists each bound as `clear`, `held` or `conflict`. An excess above 3σ blocks the result with `boundConflict`.

Compilation is in `src/problem/factors.rs` and `src/problem/bounds.rs`, geometry in `src/problem/tangents.rs` and seeding in `src/problem/factor_seed.rs`. `src/problem/factor_rows.rs` emits these rows just before the gauge rows for both objective paths. `src/solve/bounds.rs` solves each step against an active set so that a step foresees the limits it would cross.
