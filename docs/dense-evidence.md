# Dense evidence

When `sight auto` writes a stereo cloud, it also writes one uncertainty value and one view count per
point. `dense.ply` keeps its usual layout.

```json
"geometry": {
  "path": "dense.ply",
  "kind": "dense MVS",
  "count": 379871,
  "sigmaFile": "dense-sigma.f32",
  "supportFile": "dense-support.u16",
  "evidence": { "medianSigma": 0.147, "medianSupport": 12, "sharedSigma": 0.094 }
}
```

| File | Type | Meaning |
| --- | --- | --- |
| `sigmaFile` | float32 | One standard deviation along the mean viewing ray, in the units of the cloud. Always positive. |
| `supportFile` | uint16 | Number of views whose depth maps agree on the point, including the seeding view. `0` marks a point filled in from a visual hull. |

Both files are headerless little-endian arrays with one value per PLY vertex, in vertex order. Their
sizes are exactly `4 × count` and `2 × count` bytes. Paths are relative to the output directory.

```python
import json, numpy as np
g = json.load(open("out/result.json"))["geometry"]
sigma = np.fromfile("out/" + g["sigmaFile"], "<f4")
support = np.fromfile("out/" + g["supportFile"], "<u2")
assert len(sigma) == len(support) == g["count"]
```

The fields are absent for sparse clouds and for clouds made only from a visual hull. A later run in
the same directory removes files left by an earlier one.

Library callers get the same values from `sight::dense::reconstruct_dense_with_evidence` and
`reconstruct_dense_with_hull_evidence`, and can store them with `write_evidence` and `read_evidence`.

## Model

`src/dense/sigma.rs` combines four terms in quadrature. `g` is the depth sigma that one working pixel
of image noise produces through the triangulation of all supporting views.

| Term | Weight |
| --- | --- |
| Matching floor | `0.08 × g` |
| Standard deviation of the supporting depths along the ray | `1.2` |
| RMS disagreement of neighbouring depths in a 7×7 window, limited to 8 pixel footprints | `0.8` |
| Pose error: `runtime.meanReprojPx`, converted to working pixels, times `g` | `1.5` |

Where several tracks merge into one point, the point keeps the evidence of the most confident track.
Hull fill keeps the hull's voxel size as its sigma.

`sharedSigma` is the median of the pose term, which is already included in every sigma. Points seen
by the same views share this error, so averaging many points in a fitted surface does not remove it.
The field is absent when the solve reports no reprojection residual.

## Calibration

Weights were fitted on a rendered 80 × 54 m site seen from about 130 m, with H.264 compression, and
on the step target of `bench/reference.py`. Error is the distance to the true surface measured along
the ray. The comparison is with the internal `sigma_m` that meshing and measurement still use.

| Capture | Rank correlation, old → new | Within 1σ, old → new | Within 2σ, old → new |
| --- | --- | --- | --- |
| 12 views, true poses | 0.29 → 0.61 | 88% → 80% | 94% → 94% |
| 12 views, 1.5° apart | 0.24 → 0.56 | 90% → 76% | 97% → 92% |
| 20 views, low contrast | 0.39 → 0.56 | 70% → 70% | 83% → 87% |
| 12 views, solved poses | 0.25 → 0.44 | 87% → 62% | 94% → 94% |
| 20 views, low contrast, solved poses | 0.36 → 0.51 | 67% → 65% | 83% → 89% |
| 10 views, 3° apart, 0.5 px pose noise | 0.22 → 0.40 | 82% → 87% | 93% → 96% |

Computing the evidence adds about 2% to dense reconstruction time.

## Limits

- Calibration covers synthetic scenes only. Errors have heavier tails than a Gaussian, especially on
  low-contrast surfaces.
- Sigma describes local error. It leaves out scale error and any global offset that the reprojection
  residual does not reveal. On the step target the solved cameras place the whole surface about 0.2%
  of the viewing distance too far, which this sigma does not cover.
- To compare with a distance normal to the surface, multiply sigma by the cosine of the incidence angle.
