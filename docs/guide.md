# Capture a more informative view

Save the example as `request.json` and run `sight capture request.json`. To pipe a request, use `sight capture -`. MCP accepts the same object as arguments to `sight_capture`.

The synthetic scene shows a known 3 × 2 m base, two verticals and two free landmarks. The measurement runs from the top of one vertical to a free landmark. The request keeps two scale references in shot and permits up to 50 cm of movement.

```json
{
  "scene": {
    "views": {
      "a": {"size": [1280, 960], "fovDeg": 73.955193, "tiltDeg": 67.010232},
      "b": {"size": [1280, 960], "fovDeg": 73.955193, "tiltDeg": 62.290389},
      "c": {"size": [1280, 960], "fovDeg": 73.955193, "tiltDeg": 74.206831}
    },
    "points": {
      "p0": {"a": [397.016752, 617.079472], "b": [499.759279, 497.556703], "c": [532.274889, 714.552493]},
      "p1": {"a": [742.592927, 644.729691], "b": [583.522968, 640.85038], "c": [797.740341, 587.328708]},
      "p2": {"a": [748.627805, 536.568542], "b": [769.744534, 591.610468], "c": [640, 534.640069]},
      "p3": {"a": [470.938416, 518.940669], "b": [650.106416, 468.25153], "c": [380.192379, 621.421356]},
      "p4": {"a": [368.430488, 397.504209], "b": [485.908344, 339.453485], "c": [520.628931, 415.02262]},
      "p5": {"a": [755.417043, 414.887251], "b": [575.992697, 446.51686], "c": [809.874214, 364.415238]},
      "p6": {"a": [678.019732, 411.410642], "b": [771.383412, 446.51686], "c": [553.959814, 429.262793]},
      "p7": {"a": [518.020784, 320.99557], "b": [638.780039, 316.909736], "c": [483.247594, 334.445243]}
    },
    "clickPx": 0.5,
    "rects": [
      {
        "points": [
          "p0",
          "p1",
          "p2",
          "p3"
        ],
        "width": 3,
        "height": 2,
        "orientation": "horizontal",
        "sigma": 0.002
      }
    ],
    "vertical": [
      [
        "p0",
        "p4"
      ],
      [
        "p1",
        "p5"
      ]
    ],
    "measures": [
      {
        "name": "diagonal",
        "kind": "distance",
        "a": "p4",
        "b": "p6"
      }
    ]
  },
  "from": "c",
  "measure": "diagonal",
  "maxStepM": 0.5,
  "required": [
    "p0",
    "p1"
  ]
}
```

## Capture loop

1. Supply a Sight scene with a metric anchor and enough observations for an overdetermined, full-rank fit. Use `views[name].size` or top-level `sizes` keyed by view name. Each size is [width, height] in pixels. This call needs no image files.
2. Select a metric measure by label and a source view with `from`. Defaults are the first measure and last view in JSON order. Use explicit names if an intermediary sorts keys. Set `maxStepM` to the available translation radius (default 0.5 m). Rotation is bounded to 30°. Optionally list named picks in `required`. Named endpoints are always required.
3. Compare `now2SigmaM`, `repeat2SigmaM` (a new independent capture from the original pose, null if infeasible), and `predicted2SigmaM`. The last two are forecasts. A small difference suggests the maneuver has little value.
4. Check the route, occlusion and focus yourself. `moveCameraM` gives displacement in the source camera axes, right, down and forward. `rotateCameraDeg` is a single physical axis-angle vector in those axes. The text instruction approximates this as small rotations. For exact alignment use the target `camera` (row-major world-to-camera rotation and translation, Xcamera = R Xworld + t) and `reticle` pixels at the reported `size`. Account for any display crop or scaling.
5. Acquire a **new** frame, identify actual corresponding pixels and append the observations to the scene. Never insert predictions as evidence. Refit and check the observed uncertainty before acting.

## Why a new pose has a cost

Let C be the existing Schur covariance before variance inflation, g the measurement gradient, J the future projection Jacobian for the landmarks and B the future camera Jacobian. With independent pick noise R = clickPx² I, form S = J C Jᵀ + R and y = J C g. The reduction in linearized variance is

```text
min_b  || L⁻¹ (y − B b) ||²,    L Lᵀ = S.
```

Whitening and projecting away the eight camera columns charges the new frame for estimating rotation, translation, focal length and radial distortion. The principal point stays fixed. The full scene covariance enters through selected blocks and C g. The solver applies the current fit's variance factor to both forecasts.

The search compares a repeat and twelve initial translations with compensating rotations. Projected finite differences and backtracking then optimize all six coordinates. This finds a local candidate. It scores at most 24 landmarks, prioritizing required points and then the largest cross-covariances with the measurement. It checks positive depth and a 3% image margin. At least five usable landmarks and eight independent camera columns are necessary. Add well-spread points at different depths if the geometry fails. Rank is checked at every fit size, and a fit whose rank cannot be established is refused.

These are local two-standard-deviation estimates under the fitted noise model. Incorrect scale, correlated picks, occlusion, motion, calibration bias or a wrong fit can invalidate them. The planner neither tracks the live camera nor verifies that a path is traversable. Tests compare the forecast to direct inversion of a joint information matrix and the projection derivatives to finite differences.
