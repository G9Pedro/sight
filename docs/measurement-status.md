# Measurement status

`sight solve` and `sight explain` give every measurement its own `status`. One weak point no longer decides how the other measurements of a solve are judged.

| `status` | Meaning |
| --- | --- |
| `observed` | The picks and the scene's geometry determine the value. |
| `prior-dominated` | Stated values supply most of the information. |
| `unobservable` | The evidence leaves the value open. |

`value` and `errorM` are reported as before, so existing consumers keep working. Read `status` before relying on them. Only `observed` measurements can be `subInchReady`.

## How a measurement is judged

The solver's own guesses are set aside first: the guessed camera range of a view with no stated lens or range, and the depth priors on unsupported points.

1. **Narrow arcs.** When the rays to a point cross at less than 15°, triangulation alone is not trusted, however small the formal error. Opposite views count as 0°. Points on one plumb line share their arc. The test removes what the picks say about motion along the line of sight and asks what still fixes depth, relative to the cameras:
   - nothing: `unobservable`;
   - the scene's geometry, such as a level, a known rectangle or a bar to a fixed point: the measurement goes on to the next steps;
   - stated positions or heights, directly or through constraints: `prior-dominated`.
2. **Physical tolerance.** The error from the remaining evidence must be within the diagonal of the scene for positions and lengths, within twice the size for `distance`, `diameter`, `rise`, `height` and `length`, and within one radian for angles. Otherwise the measurement is `unobservable`.
3. **Prior share.** `priorShare` is 1 − variance with priors / variance without them. Above 0.5 the measurement is `prior-dominated`. Priors are stated lens, range, tilt and distortion values, control, datum offsets and stated level heights. Known dimensions (bars, rectangles, diameters, bay pitch) count as reference geometry. When control fixes the origin, heading, tilt or scale of the whole scene, that placement is not counted.

## Fields

On each measurement:

| Field | Content |
| --- | --- |
| `status` | One of the three values above. |
| `statusReason` | Why the measurement is not `observed`. |
| `priorShare` | Share of the information from priors, 0 to 1. Omitted when `unobservable`. |
| `priorDominated` | The priors the measurement rests on. |
| `arcDeg` | Narrowest crossing angle among the points read. |

At the top level, `observability` holds the physical rank of the evidence without guesses: `rank`, `dim`, `toleranceM`, `minArcDeg` and up to three `weakModes`. A direction is weak when its standard deviation exceeds the scene diagonal, or one radian or unit of log scale. `diagnostics` keeps the relative rank test.

An `unobservable` measurement that still has a value adds the caution `unobservableMeasurement`.

## Flagged cameras

A view with no stated lens is flagged when it solves below 6° of field of view (`narrowLens`) or far from its stated range (`rangeMismatch`). The view then carries `flags`, `rangeSigmaRel` (standard deviation of log range from evidence alone) and `rangeCoupling` (largest share of a measurement's variance tied to that range).

A narrow lens gives the caution `cameraFlagged` when rank is verified, its range is determined, every measurement has support and none owes more than half its variance to that range. Otherwise, and for any `rangeMismatch`, the solve stays blocked with `cameraRunaway`. A flagged camera withholds `subInchReady`.

## From Rust

`Fit::assess(&measures)` in `sight::solve::status` returns the same verdicts. The analysis uses `SparseCov::quad_sparse` and `quad_pair` in `src/linalg/direct/`.
