# Where to change the solver

| Responsibility | Entry point | Invariant |
| --- | --- | --- |
| Camera convention | `src/geom/frames.rs` | Row-major world to camera, positive depth, pixel Y down. Apply distortion after projection. |
| Scene validation | `src/problem/compile.rs` | Resolve names once. Contradictory distances on an unordered edge fail before fitting. |
| Fitting and uncertainty | `src/solve/measurement.rs`, `src/solve/uncertainty.rs`, `src/solve/evidence.rs` | Use analytic measurement gradients where defined. A widened error cannot repair a singular covariance. |
| Output | `src/solve/reporting.rs`, `src/solve/planning.rs` | Explain reuses the report fit and lens scan. Attribution describes the local linear fit. |
| Automatic cameras | `src/sfm.rs`, `src/ba/bundle.rs`, `src/ba/frame_lenses.rs` | Compare alternative lens fits on reserved observations. Keep original observation order for final refinement. |
| Self-calibration | `src/ba/self_cal.rs`, `src/ba/physical_lens.rs`, `src/sfm/hypotheses.rs` | Keep unknown lenses inside physical bounds. Judge hypotheses on tracks none of them saw. |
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

## Self-calibration of unknown lenses

Without `intrinsics.json`, `sight auto` estimates each shared lens inside physical bounds and reports whether the images determine its focal length.

**Bounds.** The optimizer steps in log focal length, principal-point offset and radial displacement at the image corner. Focal length stays within 0.35–8 times the long image side, the principal point within 5% of that side from the centre, and total radial corner displacement within −25% to +10%. A guard keeps the radial map invertible at every corner. Stored values remain Brown–Conrady coefficients.

**Hypotheses.** Sparse reconstruction grows one reconstruction per focal seed between 0.5 and 5.2 times the long side, plus seeds from two-view geometry and lens metadata. Each starts from a relative pose refined on its five degrees of freedom, after comparing both depth orders that a narrow view admits. One fifth of the tracks seen three or more times is withheld from all of them, and the reconstruction that best predicts those tracks wins. With a focal prior, or with supplied intrinsics, several initial pairs are compared the same way. Supplied intrinsics keep the usual start unless another predicts clearly better.

**Model.** Selection starts from a centred pinhole. It releases k1, cx, cy and k2 only when cluster-robust covariance determines the term. A clearly nonzero term must also predict held-out tracks better. A weaker one is kept under its prior unless held-out prediction worsens.

**Verdict.** `focalSigmaRel` combines the robust covariance, with unreleased centre and k1 terms marginalized, the disagreement between the two halves of the capture, their common offset from the full fit, and disagreement with hypotheses the held-out tracks cannot reject. The focal length is `observed` when that sigma is at most 5%, the fit is inside its bounds and the 90th percentile of triangulation angles is at least 3°.

| `verdict` | Meaning | Reliability |
| --- | --- | --- |
| `observed` | The images determine the focal length | `focalUnverified` caution when halves could not be compared |
| `prior` | Only the supplied prior determines it | `focalPriorDominated` caution |
| `unobservable` | Neither determines it, or the images contradict the prior | `focalUnobservable` blocker |

A blocked run still writes its cameras and geometry.

**Per-frame variation.** Focus breathing and stabilization bias a shared fit. When held-out observations support per-frame lenses, the focal length common to all frames is judged again with that variation removed. Automatic drift is kept only if the focal length is then determined.

**Focal prior.** `--focal-prior 5100:3%` (MCP `focalPrior`, Rust `IngestedPacket::focal_prior`) gives an independent focal length in pixels of the decoded frames and one standard deviation as a fraction. It applies to captures with one image size and no intrinsics. Cameras recovered from outlines alone hold its focal length. Only a prior of 5% or tighter can carry an otherwise unobservable lens.

**Output.** `runtime.captureDiagnostics.calibration` holds one entry per lens, in pixels of the decoded frames. Unmeasured values are omitted.

```json
{
  "lens": "l0", "size": [1920, 1080], "model": "f+cx", "focalPx": 5036.8,
  "focalSigmaRel": 0.0035,
  "sigmaParts": {"formal": 0.0006, "robust": 0.0027, "splitHalf": 0.0021, "halfToFull": 0.0, "hypotheses": 0.0006},
  "splitHalfFocalPx": [5023.8, 5048.7],
  "hypotheses": [{"seedPx": 3932.2, "focalPx": 5009.0, "registered": 36, "heldOutPx": 2.22, "selected": true}],
  "parallaxDeg": 7.5, "parallaxMedianDeg": 1.7,
  "verdict": "observed", "reasons": []
}
```

`lens` numbers image sizes in order of first appearance. `heldOutPx` is the RMS prediction error on withheld tracks, each error capped at 6 px. `parallaxDeg` is the 90th percentile. A supplied prior appears as `prior: {focalPx, sigmaRel}`. With per-frame lenses, `model` ends in `+per-frame` and `focalPx` is the median. Rust callers read `SparseModel::calibration`.

## Input ownership

The decoded feature cache belongs to an ingested packet. Start a new packet when the input changes. Rust struct literals must supply `feature_cache: Default::default()` or use a default update. Explicit `AutoArgs` construction must set `frame_lenses` (default false) and `focal_prior` (default none). Repeated video paths remain distinct strings, including embedded newlines.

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
