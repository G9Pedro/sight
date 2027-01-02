# Where to change the solver

| Responsibility | Entry point | Invariant |
| --- | --- | --- |
| Camera convention | `src/geom/frames.rs` | Row-major world to camera, positive depth, pixel Y down. Apply distortion after projection. |
| Geographic frames | `src/geom/geodesy.rs`, `src/problem/geo.rs` | Convert WGS84 to east-north-up through ECEF. See [Geographic frames](#geographic-frames). |
| Scene validation | `src/problem/compile.rs` | Resolve names once. Contradictory distances on an unordered edge fail before fitting. |
| Starting from solved cameras | `src/solve/model_start.rs`, `src/problem/known.rs` | A model only chooses the first guess. Points it cannot fix follow the cold initializer's rules. See [warm start](warm-start.md). |
| Fitting and uncertainty | `src/solve/measurement.rs`, `src/solve/uncertainty.rs`, `src/solve/evidence.rs` | Use analytic measurement gradients where defined. A widened error cannot repair a singular covariance. |
| Measurement status | `src/solve/status/` | Each measurement is judged on evidence without the solver's guesses. See [measurement status](measurement-status.md). |
| Sub-inch claims | `src/solve/claims.rs`, `src/solve/claims/` | [Held-out checks](claims.md) never enter the fit. `subInchReady` needs a passing group of at least five independent checks. A new `Class` needs a role in `claims/graph.rs` and a new resolved quantity a class in `claims/subject.rs`. |
| Post-fit checks | `src/solve/correspondence.rs`, `src/solve/support.rs`, `src/solve/statistics.rs` | Judge correspondences, depth priors and outliers from the fit. See [post-fit checks](verdicts.md). |
| Systematic error | `src/solve/systematic.rs`, `src/solve/systematic/` | Fitted values stay put. Read total uncertainty through `Fit::variance`; `vf * scov` holds only the noise share. |
| Output | `src/solve/reporting.rs`, `src/solve/planning.rs` | Explain reuses the report fit and lens scan. Attribution describes the local linear fit. |
| Automatic cameras | `src/sfm.rs`, `src/ba/bundle.rs`, `src/ba/frame_lenses.rs` | Compare alternative lens fits on reserved observations. Keep original observation order for final refinement. |
| Control registration | `src/fusion/control.rs`, `src/fusion/control/` | Every control item states sigma and group. Holdout drops whole groups. See [control](control.md). |
| Self-calibration | `src/ba/self_cal.rs`, `src/ba/physical_lens.rs`, `src/sfm/hypotheses.rs` | Keep unknown lenses inside physical bounds. Judge hypotheses on tracks none of them saw. |
| Projection and elimination | `src/geom/projection.rs`, `src/linalg/landmark.rs`, `src/linalg/schur.rs` | Use the same camera convention and point inverse. Preserve each graph's parameter ordering. |
| Sparse rank and covariance | `src/linalg/direct/` | Rank and covariance have no size limit. Read covariance through `SchurCov` methods, because `sigma_aa` is empty on the sparse path. |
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

## Sparse rank and covariance

`sight solve` assembles, steps and analyzes its normal equations with the sparse direct backend in `src/linalg/direct/`. Independent points are still eliminated through `LandmarkInverse`, so `diagnostics.dim` and `schurBlocks` keep their meaning. The reduced system is ordered by approximate minimum degree and factored by supernodal LDLᵀ. One symbolic analysis serves every Levenberg-Marquardt iteration that keeps the same pattern.

The rank criterion is unchanged: an eigenvalue of the unit-diagonal reduced matrix at or below 1e-8 of the largest is null. The number of such eigenvalues comes from the inertia of the shifted matrix. The smallest eigenvalue and up to eight weak directions come from shift-invert block Lanczos. If no trustworthy count exists, the rank stays unverified.

Covariance is applied on demand. `SchurCov::quad_sparse` and `quad_form` return gᵀΣg from a partial forward solve, and switch to a tabulated selected inverse once repeated queries justify it. `quad_pair` returns [aᵀΣa, aᵀΣb, bᵀΣb] for two rows and `gram` returns GΣGᵀ for several. `sight next` scores candidate views at every size. `Fit.cov` and `Fit.cols` remain optional dense copies filled only up to 400 parameters; use `Fit.scov` and `Fit.rows` instead. `SchurCov::build` keeps the dense path up to 260 reduced parameters and uses the sparse backend above that.

Other graphs can use the backend directly:

- `SparseSym::normal(n, rows)` builds JᵀJ and Jᵀr. `add_diag` applies damping.
- `Symbolic::new` and `Factor::with_symbolic` factor and solve, reusing one analysis.
- `SparseCov` applies the inverse, with `variance`, `block`, `quad_form`, `quad_sparse` and `quad_pair`.
- `spectrum(a, scale, threshold, max_modes)` counts and returns the eigenvalues of S A S at or below an absolute threshold. With `scale` holding each parameter's largest tolerable standard deviation and `threshold` 1, a weak mode is one whose uncertainty exceeds that tolerance.
- `normalized_rank(a, tol)` is the sparse form of `analyze_normalized_rank`.

## Geographic frames

`src/geom/geodesy.rs` holds the one conversion between WGS84 and a local east-north-up frame. It goes through ECEF in f64 and agrees with PROJ `topocentric`. Heights given to it are ellipsoidal. Apply datum shifts and geoid corrections before passing coordinates in.

Manual scenes place `lngLat` control about `geoOrigin`:

- `"geoOrigin": [lng, lat, h]` declares the origin's ellipsoidal height `h` in metres. Control `z` given with `lngLat` is then a height above that surface, so `z: 0` lies at ellipsoidal height `h`. The solver converts `[lng, lat, h + z]` in 3D, which includes the drop of the Earth's surface below the tangent plane (about 7.9 m at 10 km). Control without `z` is placed at height `h`.
- `"geoOrigin": [lng, lat]`, or no origin (the mean of the control), puts the frame on the ellipsoid and uses `z` unchanged. When the ignored drop exceeds a control's `zSigma` (or `sigma`), the report adds the caution `earthCurvature`.
- Control given as `xy` is always in scene metres. Level groups in a scene are in scene metres too.

Points files accept the same `geoOrigin`. With a declared height, `sight eval` position checks follow the same rule. Each eval check's level takes the drop where the fit places the check, so held-out truth never enters the fit. Level groups that a points file creates take the drop at the mean of the control.

`sight auto` reads `location.originHeightM` beside `location.lngLat` in `inputs.json` and matches footprints at that height.

`sight map` and `sight model` read GeoJSON as WGS84 unless a CRS is declared with `--crs`, a top-level `crs` (a name or the legacy GeoJSON object) or `properties.crs`. Accepted values are `EPSG:4326`, `EPSG:4979`, `CRS84`, `WGS84` and `local`. The origin comes from `--origin LON,LAT[,H]` or an `origin` object `{latDeg, lonDeg, altM}`, and its height from `--origin-height` or `originHeightM`. Flags override the file. Without a declared origin the frame is centred on the coordinates at height 0. Plan coordinates are computed at the origin's height.

## Systematic error

A smooth error shared by many picks, such as undeclared lens distortion, is mostly absorbed by the fitted geometry. The global chi-squared test then stays near one while reported errors are too small. After every full fit with at least two views and eight redundant rows, `src/solve/systematic.rs` looks for that error and widens the uncertainty. Fitted values do not change.

- **Residual structure** (`systematic/structure.rs`). Views with the same frame size and video, or a declared shared lens, form one group. For each candidate displacement field the check computes the part the fit cannot absorb and regresses the residuals on it. Undeclared radial distortion, per group and shared across groups, contributes its empirical Bayes estimate whenever it exceeds noise. Higher-order radial, decentring, aspect and skew, and drift of radial distortion or aspect over capture order enter only past a 1% family-wise false alarm rate. The joint posterior is carried back into every parameter along the response of the fit.
- **Cross-validation** (`systematic/crossval.rs`). Up to six contiguous segments of views, ordered by `t` when every view has one, are held out in turn. The shift of spread-out distances and rises is compared with the shift noise alone predicts. Past a 1% false alarm rate, with degrees of freedom taken from the correlation among those probes, the remaining variance is scaled by that ratio.

Isolated picks beyond six robust standard deviations are left out of both checks. Rank-deficient and regularized fits are skipped.

`sight solve` reports findings under `fit.systematic` and adds a `SYSTEMATIC ERROR` warning when one is significant. `patterns[]` gives `pattern`, the first `view` of the group, `views`, `chi2`, `dof` and `cornerFraction`, the displacement at the image corner as a fraction of the half diagonal. `crossValidation` gives `segments`, `varianceRatio` and the `inflation` applied to standard deviations. Attribution in `limitedBy` and `sight explain` lists the added share as `systematic`. `sight next`, capture guidance and proof intervals include it, and planning assumes new picks reduce only the noise share.

Library callers read the total through `Fit::variance` or `Fit::error`. `Fit::systematic` exposes the findings and the added covariance.

To measure coverage through the CLI, run `python bench/systematic_replay.py target/release/sight --check`. `--k1 0` gives the clean control.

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

**Output.** `runtime.captureDiagnostics.calibration` holds one entry per lens, in pixels of the decoded frames. `model.json` carries the same verdicts under `calibration`. Unmeasured values are omitted.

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
