# Post-fit checks

`sight solve` decides its warnings from the fitted geometry.

## Correspondence hypotheses

`validate_scene_correspondences` proposes swapped ties, reversed sequences, handedness flips and epipolar outliers from image positions alone. The report then tests each proposal (`src/solve/correspondence.rs`):

- A consistent fit that independently checks the points involved dismisses swap, reversal and epipolar proposals.
- Otherwise a swap or reversal is refitted in each of the two views. It is reported only when the exchange lowers chi-squared decisively and leaves those points consistent. Swaps suggested by outlying picks are tested the same way.
- A handedness flip is dismissed when the cameras clearly see the plane from opposite sides and something else fixes those sides: off-plane points shared by both views, or, for a level group or horizontal rectangle, a held tilt on both views that rules out a mirrored picture taken from the other side. A declared `up`, or a tilt across a wall, cannot tell the sides apart, so the warning stays.

Without redundancy or a covariance the proposals are reported unchanged.

## Depth priors

The initializer attaches a weak depth prior to single-view points it cannot seed. When the declared constraints do tie such a point, `src/solve/support.rs` drops the prior, reseeds the point on its perspective ray and refits. The prior stays dropped if the data holds the point tighter than the prior did and no rank is lost.

## Bars along a view

`BAR ALONG THE VIEW` applies to a bar seen in one view whose ends have no declared height relation. A shared level group, stated heights, height control or an oriented rectangle declares that relation, and its uncertainty then reaches the reported errors (`src/solve/elevation.rs`).

## Residual statistics

`residualStatistics` in the report holds:

- `varianceComponents`: per source class, the rows, chi-squared, summed redundancy and `varianceFactor` (chi-squared over redundancy, null below 0.1 redundancy). Gauges and guessed depths and ranges are left out. `fit.varianceFactor` still scales the reported errors.
- `outlierTest`: each pick's residual is divided by its own expected spread, given how much the rest of the data checks it. The gate holds the chance of any false alarm in a clean scene at `familyAlpha` = 1%, and is never below 3.5. `scale` is the click variance factor, at least 1.

The gates on scale residuals (at least 3) and on reference residuals in `sight prove` (at least 4) widen with the number of rows in the same way. Rust callers can run the test through `Fit::residual_statistics` or `sight::solve::statistics::analyze`.
