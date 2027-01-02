# Where to change the solver

| Responsibility | Entry point | Invariant |
| --- | --- | --- |
| Camera convention | `src/geom/frames.rs` | Row-major world to camera, positive depth, pixel Y down. Apply distortion after projection. |
| Scene validation | `src/problem/compile.rs` | Resolve names once. Contradictory distances on an unordered edge fail before fitting. |
| Fitting and uncertainty | `src/solve/measurement.rs`, `src/solve/uncertainty.rs`, `src/solve/evidence.rs` | Use analytic measurement gradients where defined. A widened error cannot repair a singular covariance. |
| Systematic error | `src/solve/systematic.rs`, `src/solve/systematic/` | Fitted values stay put. Read total uncertainty through `Fit::variance`; `vf * scov` holds only the noise share. |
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

## Systematic error

A smooth error shared by many picks, such as undeclared lens distortion, is mostly absorbed by the fitted geometry. The global chi-squared test then stays near one while reported errors are too small. After every full fit with at least two views and eight redundant rows, `src/solve/systematic.rs` looks for that error and widens the uncertainty. Fitted values do not change.

- **Residual structure** (`systematic/structure.rs`). Views with the same frame size and video, or a declared shared lens, form one group. For each candidate displacement field the check computes the part the fit cannot absorb and regresses the residuals on it. Undeclared radial distortion, per group and shared across groups, contributes its empirical Bayes estimate whenever it exceeds noise. Higher-order radial, decentring, aspect and skew, and drift of radial distortion or aspect over capture order enter only past a 1% family-wise false alarm rate. The joint posterior is carried back into every parameter along the response of the fit.
- **Cross-validation** (`systematic/crossval.rs`). Up to six contiguous segments of views, ordered by `t` when every view has one, are held out in turn. The shift of spread-out distances and rises is compared with the shift noise alone predicts. Past a 1% false alarm rate, with degrees of freedom taken from the correlation among those probes, the remaining variance is scaled by that ratio.

Isolated picks beyond six robust standard deviations are left out of both checks. Rank-deficient and regularized fits are skipped.

`sight solve` reports findings under `fit.systematic` and adds a `SYSTEMATIC ERROR` warning when one is significant. `patterns[]` gives `pattern`, the first `view` of the group, `views`, `chi2`, `dof` and `cornerFraction`, the displacement at the image corner as a fraction of the half diagonal. `crossValidation` gives `segments`, `varianceRatio` and the `inflation` applied to standard deviations. Attribution in `limitedBy` and `sight explain` lists the added share as `systematic`. `sight next`, capture guidance and proof intervals include it, and planning assumes new picks reduce only the noise share.

Library callers read the total through `Fit::variance` or `Fit::error`. `Fit::systematic` exposes the findings and the added covariance.

To measure coverage through the CLI, run `python bench/systematic_replay.py target/release/sight --check`. `--k1 0` gives the clean control.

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
