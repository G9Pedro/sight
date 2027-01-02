# Registering a solve to control

Sight can tie a camera solve to known site geometry with one weighted similarity transform: scale, rotation and offset. Control is given in site metres (east, north, up) and located by pixels picked in the frames. By default the shape of the solve stays fixed. [Joint adjustment](#joint-adjustment) also corrects that shape.

```sh
sight auto --input frames --out run --control control.json
sight register model.json --control control.json --out registration.json
```

`sight auto --control` (MCP `control`) checks the file before reconstruction and applies it in place of automatic scale fusion. It moves cameras and points into the site frame, sets `frame` to `reference` (`local` for relative output), lists the placed control points in `controls`, and writes the report to `registration.json` and to `control` in `result.json`. When masks are given and some masked frames have no solved camera, registration waits until the silhouette stage has recovered them, and the hull moves with the model. When registration is refused the solve keeps its own frame and the command exits with an error.

`sight register` reads solved cameras in the form `lenses[{id, width, height, fx, fy, cx, cy, k1, k2, k3, p1, p2}]` and `cameras[{frame, at?, lens, center, quat, reprojPx?, poseSigmaPx?, cov?}]`, with optional `capture`, `space` (`arbitrary`, `metric` or `site`), `reprojPx`, `up` and `focus`. `quat` is `[x, y, z, w]` from camera to world. The report adds the lenses and the moved cameras. Each camera's `cov` is carried through the transform and stays separate from the registration covariance.

## Control file

```json
{
  "points": [
    { "id": "hall-sw", "group": "hall", "at": [145.0, -155.0, 16.0], "sigmaM": { "h": 0.1, "v": 0.2 },
      "seen": [{ "frame": "f00", "px": [412.5, 300.0], "sigmaPx": 1.0 }, { "frame": "f08", "px": [655.0, 281.5], "sigmaPx": 1.0 }] }
  ],
  "planes": [
    { "id": "apron", "group": "apron", "origin": [0, 0, 0], "normal": [0, 0, 1], "sigmaM": 0.05,
      "seen": [[{ "frame": "f00", "px": [500, 600] }, { "frame": "f08", "px": [700, 590] }]] }
  ],
  "scaleBars": [
    { "id": "container", "group": "yard", "lengthM": 12.19, "sigmaM": 0.01,
      "a": [{ "frame": "f00", "px": [300, 500] }, { "frame": "f08", "px": [480, 505] }],
      "b": [{ "frame": "f00", "px": [360, 502] }, { "frame": "f08", "px": [540, 506] }] }
  ],
  "plumb": [
    { "id": "mast", "group": "mast", "sigmaRad": 0.005,
      "bottom": [{ "frame": "f02", "px": [800, 500] }], "top": [{ "frame": "f02", "px": [804, 200] }] }
  ],
  "horizon": [
    { "id": "sea", "group": "sea", "sigmaRad": 0.002, "levelZ": 0,
      "seen": [{ "frame": "f02", "px": [100, 250] }, { "frame": "f02", "px": [1100, 262] }] }
  ]
}
```

Every item needs an `id`, a `group` and a positive sigma. A file missing any of them is refused. Give items on one structure, or items that could be wrong together, the same `group`.

| List | Fields | Constrains |
| --- | --- | --- |
| `points` | `at`, `sigmaM` (number or `{h, v}`), `planOnly?`, `seen` | Position. `planOnly` leaves height free. A point seen in one frame constrains the two directions across its ray. |
| `planes` | `origin`, `normal`, `sigmaM`, `polygon?`, `seen` | Distance to a surface. `seen` holds one list of picks per sampled point, and `sigmaM` applies to each sample. `polygon` only guides the starting placement. |
| `scaleBars` | `lengthM`, `sigmaM`, `a`, `b` | Scale. Both ends need depth. |
| `plumb` | `sigmaRad`, `bottom`, `top` | Tilt. When the ends cannot be located, each frame showing both at least 20 px apart is used as an edge. |
| `horizon` | `sigmaRad`, `levelZ?` (default 0), `seen` | Tilt from the sea horizon, including dip and standard refraction. |

For `plumb` edges and `horizon`, `sigmaRad` is one error shared by all picks of the item.

A pick is `{frame | at, px, sigmaPx?, size?, capture?}`. `frame` is a frame id and `at` a time in seconds. Pixel centres are at whole numbers. `size` is the frame size `px` refers to when it differs from the solved frame. Picks of another capture are skipped when the file or the model names `capture`.

`sources`, a list of source names on an item, is used only by joint adjustment. The provenance fields `what`, `lineage`, `evidence`, `validFrom`, `validTo` and `record`, and the top-level `schema`, `site`, `lineage` and `localShift`, are accepted and not used. Filtering reserved or outdated control, datum transforms and sigma floors are left to the caller. Other unknown fields are refused.

### Settings

| Key | Default | Meaning |
| --- | --- | --- |
| `pickToleranceS` | 0.05 | Largest gap between a pick's `at` and its camera |
| `sigmaPx` | 1.5 | Sigma of picks that state none |
| `poseSigmaPx` | mean reprojection error | Image shift from camera pose error, added to each pick |
| `outlierSigma` | 4 | Deviate beyond which control is rejected, at least 2 |
| `minControlPoints` | 3 | Control points needed for absolute output. 0 admits registration from planes alone. |
| `minScaleBars` | 1 | Scale bars needed for relative output |
| `minParallaxDeg` | 15 | Narrower arcs are marked for review |
| `placement` | | `at`, `headingDeg` (clockwise) and `sigmaM` for what relative output assumes |

## Fitting

Each picked point is triangulated with a covariance from its picks. The transform minimizes the summed squared misses, each weighted by the combined covariance of control and triangulation.

Control points seen in one frame each can register a solve on their own when their rays come from different cameras.

Absolute output needs every one of the seven parameters determined to better than the extent of the evidence. Plan-only points therefore need a plane or a point with known height. With top-level `"relativeOnly": true`, a solve that cannot be placed may still get metric scale from scale bars. Whatever control leaves open is then assumed and listed in `assumed`.

With four or more items, up to a third may be rejected as outliers. The threshold is the larger of `outlierSigma` and the deviate that keeps false alarms near one in a thousand fits. Misses are compared after scaling by their typical size, so sigmas that are optimistic everywhere inflate the result instead of emptying the fit. A group of several items is also tested as a whole, which catches a structure whose points all lean the same way.

## Report

- `mode`: `absolute` or `relative`.
- `transform`: `{scale, quat, offset}`, where site = scale · R · p + offset.
- `registration`: `method` (`control-points` or `scale-bars`), `sigmaM{h, v}` over the evidence, `scaleSigmaPpm`, `rotationSigmaRad` and `points`, the number of control points or scale bars used.
- `residuals[]`: `{control, kind, residualM, normalized, leaveOneOutM?, leaveOneOutNormalized?, used}`. Residuals are fitted minus given. A single one-dimensional miss keeps its sign; others are magnitudes or RMS. `normalized` is the miss over its expected sigma, corrected for the share the fit absorbed. Angular misses are given in metres at the length of the edge, or at the extent of the evidence for the horizon.
- `leaveOneOutM` and `leaveOneOutNormalized` come from a refit without the item's whole group.
- `groups[]`: `{group, items, leaveOneOutM, leaveOneOutNormalized}`, or `skipped` with the reason the group could not be left out.
- `rejected[]`: `{control, kind, group, code, reason}`. Codes are `unobserved`, `inconsistentPicks`, `noDepth`, `degenerate`, `unusable` and `outlier`. Outliers also appear in `residuals` with `used: false`.
- `ignoredPicks[]`: single picks or plane samples left out of an item that was used.
- `inflation`: factor applied to all sigmas when held-out groups miss by more than expected.
- `covariance`: `{pivot, order, cov}`, the 7×7 covariance of `[tx, ty, tz, rx, ry, rz, logScale]` about `pivot`. Omitted when part of the transform is assumed.
- `depth`: `parallaxDeg`, and for located control points the mean viewing `dir`, `rangeM` and `sigmaM` of free depth. `holdPlan` is always false.
- `reliability`: `conditional`, or `review` for relative output, an outlier that could not be dropped, no redundancy or holdout, inflation above 2, a narrow arc, or a fit that did not converge.

A refusal is `{ok: false, reason, rejected, ignoredPicks, reliability}` with status `blocked`.

## Joint adjustment

```sh
sight register model.json --control control.json --joint --out registration.json --tracks tracks.json
```

`--joint` starts from the similarity fit and then adjusts camera poses, lenses, tracks and control together in one sparse least-squares solve. It helps when control is about as precise as the drift inside the solve, as with surveyed points along a long strip. With control good to 0.3–1 m the result stays close to the similarity fit.

The model must carry its tracks, as the `model.json` that `sight auto` writes does: `tracks[{id, at, seen[{frame, px, sigmaPx?}]}]`, inline or as the path of a file beside the model. Tracks seen by fewer than two cameras are skipped. Every kind of control above takes part, with its picks entering as observations.

The solve first settles the tracks alone. It estimates the noise of the tracks from their residuals and widens it when clusters of tracks disagree more than independent noise explains. Control keeps its stated sigma. An item the similarity fit rejected returns when it agrees with the adjusted solve, and an item that stands out is dropped under the same limits. Each group is then left out in turn and the solve refitted.

Lenses adjust the terms named in the model's `calibration[].model`, such as `f+k1`. Without that, focal length and any term the lens already uses are free. A lens shared by fewer than three cameras, or with verdict `unobservable`, stays fixed. A `prior` verdict adds `focalSigmaRel` as a prior on focal length. Per-frame lenses within 5% in focal length move together. `model.json` does not record that intrinsics were given as known, so set `"lens": "fixed"` for those.

A top-level `joint` section in the control file sets options. The similarity fit ignores it.

| Key | Default | Meaning |
| --- | --- | --- |
| `lens` | from the model | Terms to adjust in every lens: `fixed`, or terms joined by `+` from `f`, `cx`, `cy`, `c` (both), `k1`, `k2`, `p1`, `p2`, `p` (both) |
| `sharedSigmaM` | none | Maps a source name to a sigma (number or `{h, v}`) for one offset shared by every point and plane that lists the source in `sources`. An item listing several such sources takes the sum of their offsets |
| `holdout` | `true` | `false` skips the refits without each group, which marks the result for review |

The report has the same form, with these differences:

- `refined` is `true`. `cameras` and `lenses` hold the adjusted poses and lenses, and `transform` is the similarity that best fits the adjusted tracks.
- Each camera's `cov` includes the error of the placement, and its `reprojPx` is in full-frame pixels when the model gives `solvedScale`.
- `registration.sigmaM` and `covariance` describe the placement of the adjusted tracks.
- `joint` holds `converged`, `iterations`, `initialCost`, `cost`, `tracks`, `reprojPx`, `trackScale` and `clusterScale` (the factors applied to track sigma), `bendM` (RMS distance of the tracks from `transform`), `relativeSigmaM` (error of the camera centres apart from placement), `heldOutM{rigid, joint}` (RMS leave-one-out miss of both fits over the same items), `lenses[{lens, model, focalChangeRel, focalSigmaRel?, terms}]`, `shared[{source, offsetM}]` and `rigid`, the report of the similarity fit.
- `--tracks` writes the adjusted tracks in the site frame.

`sight auto` does not run the joint solve. Run `sight register --joint` on its `model.json`.

## Limits

The similarity fit cannot correct bending or drift inside a solve. It treats items as independent, so many points sharing one survey error give an optimistic sigma unless holding out groups exposes it. On narrow arcs the reported depth sigma is the formal one and is likely optimistic.
