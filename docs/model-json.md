# Solved model export

`sight auto` writes `model.json` beside `result.json` whenever it solved cameras from matched
features. It holds the lenses, camera poses and sparse tracks of that solve, in the same
coordinates as `result.json` and the point cloud. The command summary names the file under `model`.

A run that solves no cameras removes an earlier `model.json` from the output directory.
`sight query <run> calibrate` rescales the file along with the rest of the run.

```sh
sight auto --input capture --out run --sparse-only
```

`--sparse-only` (MCP `sparseOnly`) stops after the cameras and tracks are solved. It skips dense
reconstruction and measurement and writes `sparse.ply`. The cameras, `model.json` and the capture
diagnostics are the same as in a full run. `--quality` is accepted and has no effect. The flag
cannot be combined with masks, measurement requests, `--roi`, `--mesh` or `--cad`. It ignores a
`roi.json` in the input directory.

## Layout

The file is one JSON object with one lens, camera or track per line. Values that are unknown are
left out.

| Key | Meaning |
| --- | --- |
| `schema` | `sight.model/1` |
| `space` | `arbitrary` (no scale), `metric` (meters) or `site` (a reference frame) |
| `lenses` | Lenses used by the cameras |
| `calibration` | Optional verdicts on how well each lens was determined |
| `cameras` | Registered cameras |
| `offered` | Number of frames given to the solver |
| `reprojPx` | Mean distance in pixels between observed and projected points |
| `arcDeg` | Angle the cameras sweep around the subject |
| `up` | Unit up vector, left out when its estimate is weak |
| `focus` | Point the arc was measured about |
| `producer` | `{tool, version}` |
| `reliability` | `{status, blockers, cautions}` from `result.json` |
| `tracks` | Sparse points and where they were seen |

## Conventions

Pixel `(0, 0)` is the centre of the top-left pixel. All pixel values refer to the lens `width` and
`height`, which are those of the images solved. In camera axes, +x points right, +y down and +z
forward.

## Lenses

`{id, width, height, fx, fy, cx, cy, k1, k2, p1, p2}`. Cameras that shared a lens in the solve share
one entry. To project a point `X` with camera centre `C` and camera-to-world rotation `R`:

```text
(a, b, c) = Rᵀ (X − C)
x = a / c,  y = b / c,  r² = x² + y²
s = 1 + k1 r² + k2 r⁴
u = x s + 2 p1 x y + p2 (r² + 2 x²)
v = y s + p1 (r² + 2 y²) + 2 p2 x y
pixel = (fx u + cx, fy v + cy)
```

## Cameras

| Key | Meaning |
| --- | --- |
| `frame` | Frame id, the same as `cameras[].id` in `result.json`. By default the image file stem |
| `at` | Seconds into the source video, or `timestampS` from `inputs.json` |
| `lens` | Id in `lenses` |
| `center` | Camera centre |
| `quat` | Camera-to-world rotation `[x, y, z, w]` |
| `reprojPx` | Mean reprojection error of this camera |
| `poseSigmaPx` | Expected per-axis shift in pixels of this camera's projected points |
| `cov` | Row-major 6×6 covariance of `[rx, ry, rz, cx, cy, cz]` |

## Uncertainty

`cov` describes the perturbation `R' = exp([rx, ry, rz]) R` and `C' = C + [cx, cy, cz]`, with the
rotation in radians and both parts in world axes. It comes from inverting the reduced normal
equations of the final bundle adjustment, with free lens terms and all points included.

A free solve has no fixed frame, so the covariance is expressed relative to the similarity that
best fits the observed structure. Every camera therefore has a covariance, and the values do not
depend on which camera the optimizer held fixed. Correlations between cameras are not stored.

`poseSigmaPx` is the standard deviation of where the camera's own tracks project when poses, lenses
and structure vary together. It is independent of any frame. Deriving the same figure from the
diagonal of `cov` overstates it, because rotation and translation errors largely cancel.

Neighbouring tracks often share errors. Both values are scaled up by one factor per solve when the
spread between spatial clusters of tracks exceeds what independent noise predicts. Errors that move
the whole solve consistently, such as a wrong focal length on a narrow arc, can still be missed.
Compare independent solves before relying on these figures.

`cov` and `poseSigmaPx` are absent for cameras with fewer than four observations, for cameras added
after bundle adjustment, for singular solves and for solves above 1500 free parameters (about 250
cameras). The uncertainty of a metric scale is not included.

## Tracks

`{id, at, seen: [{frame, px, sigmaPx}]}`. `at` is the 3D point. `px` is the pixel the adjustment
fitted, after subpixel refinement. Projecting every track through its cameras reproduces `reprojPx`.

`id` is `<frame>:<keypoint>` of the track's first observation, chosen before outliers are removed.
The same build and input give the same ids, and an id survives the loss of that observation. Ids
are not comparable between different sets of frames.

`sigmaPx` is the per-axis standard deviation of the pixel, estimated from the residuals of all
observations of the same kind (refined or not) and corrected for the degrees of freedom each point
uses.

## Arc

Each camera proposes a target on its optical axis at the median depth of the tracks in the middle of
its frame. `arcDeg` is the median, over those targets, of the widest angle between cameras as seen
from one target. It is at most 180° and is left out when no camera sees ten tracks.

## Calibration

`calibration` lists at most one record per lens:
`{lens, model, verdict, reasons?, focalSigmaRel?, splitHalfFocalPx?, hypotheses?, parallaxDeg?}`.
`verdict` is `observed`, `prior`, `unverified` or `unobservable`. `model` names the freed terms, such
as `f+k1`. Each hypothesis is `{focalPx, heldOutPx?, registered?}`. `parallaxDeg` is the 90th
percentile of track parallax. Self-calibration fills it. The key is absent when the solver reached no verdict, as with supplied intrinsics.

## Rust interface

`sight::auto::export` builds, reads and writes the document. `ModelDocument::read` loads a file and
`ModelDocument::reprojection` recomputes its errors.

Solvers fill `SparseModel::evidence` (`sight::auto_types::evidence`) with fitted pixels, pose
covariances and `LensCalibration` verdicts. `SparseModel::pose_covariances` returns covariances in
the model's current frame. A stage that moves the model by a similarity needs no update. A stage
that changes its shape must record new evidence, or the covariances are left out.
