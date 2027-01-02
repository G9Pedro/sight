# Start a solve from a solved model

`sight solve` normally searches for its first guess by trying several camera tilts, rolls and
fields of view. When `sight auto` has already solved the same images, the solve can start from
those cameras and optimize a single guess.

```sh
sight auto --input capture --out run --sparse-only
sight solve scene.json --model run/model.json
```

`--model` (MCP `model` on the `solve` action of `sight_scene`) takes a [`model.json`](model-json.md)
or the directory that holds one. The scene remembers it as `"model": "run/model.json"`, relative to
the scene file, so later edits, `explain` and `next` start the same way. `--model none` removes it.
`--dry` uses it without saving. A model that cannot serve the scene's views is refused and not saved.

## Matching views to cameras

Each view takes the first camera found by:

1. an explicit mapping, `"model": {"path": "run/model.json", "frames": {"north": "IMG_0042"}}`;
2. the view's name, equal to a camera's `frame`;
3. the stem of the view's image file, then the full file name, then `dir-stem` for nested folders;
4. the view's `t`, when exactly one camera has `at` within 0.02 s.

A view may be a resized copy of the model's frame. A different aspect ratio is an error, as is a
model that matches no view.

A view without a camera is placed from its picks when it shares at least four points with the
placed views.

## What the start uses

- **Cameras.** Pose and focal length come from the model. The solver keeps its principal point at
  the image center.
- **Distortion.** Picks are triangulated through the model's full lens. When a view estimates `k1`
  (`"auto"`), the estimate starts from the coefficient closest to the model's `k1` and `k2`. A
  stated `k1` is kept, and a view without `k1` is solved without distortion.
- **Points.** Each point is triangulated from the scene's own picks. The model's tracks are not
  observations.
- **Up.** Levels, verticals, oriented rectangles, walls, curves, horizons, cylinders, circles,
  camera tilts and each view's `up` decide it together. Control with plan and height, then the
  model's `up`, then the arrangement of its cameras settle what those leave open.
- **Scale and placement.** Bars, rectangles, bays, circles and cylinders with known sizes set the
  scale, then control, then stated ranges. Control also places the start in its frame.

The model only chooses where optimization begins. It adds no observations, and the scene still
needs a scale anchor. One indirect effect remains: for a view with neither `fovDeg` nor `rangeM`,
the solver's weak range prior is centered on the starting range, so results can differ slightly
from a cold solve.

Every solve of a scene with a model starts from the model. The state saved by an earlier solve is
used only on fallback.

## Output and fallback

The report gains a `start` object:

```json
{"from": "model", "multistart": false, "starts": 1, "model": "run/model.json", "matchedViews": 48}
```

| Key | Meaning |
| --- | --- |
| `from` | `model` or `multistart`: where the reported fit began |
| `multistart` | Whether the usual search ran |
| `starts` | Number of guesses optimized |
| `model` | The path as the scene gives it |
| `matchedViews` | Views with a camera in the model |
| `resectedViews` | Views placed from their picks, when there are any |
| `fallback` | Why the usual search ran |

The usual search runs when no start can be built, when the model's cameras miss the picks by a
median of more than 30 click sigmas, when the fit from the model has no covariance,
or when its variance factor exceeds 4, the same limit at which the search tries further guesses.
The better of the two fits is kept, so `from` can be `model` with `multistart` true.

## Rust

`sight::solve::model_start` offers `load`, `check`, `start` for the initial guess alone and
`fit_from_model` for a model held in memory. `Fit::start` carries the report.
`Compiled::initialize_known` completes a guess from any known cameras and points in an upright
metric frame.

The self-contained `prove` and `capture` jobs and the Wasm build ignore `model`.
