# Sub-inch claims

`errorM` describes a fit under its own assumptions. A wrong scale object or an unmodelled lens can leave it small while every length is off. `subInchReady` therefore also needs reference measurements that the fit never saw.

## Supply checks

Add a `holdout` object to the scene file. Checks are scored after fitting and have no effect on the solution.

```json
"holdout": {
  "lineage": ["capture:flight-12", "survey:control-2026"],
  "checks": [
    {
      "what": "north pier width",
      "kind": "distance",
      "a": "pier1_w",
      "b": "pier1_e",
      "expectedM": 1.842,
      "referenceSigmaM": 0.003,
      "lineage": ["survey:total-station-7"],
      "cluster": "pier-1",
      "tier": "A"
    }
  ]
}
```

`holdout.lineage` names the sources behind the fit: captures, control sets and scale references. Sight adds each control's `source`, each datum name, each view's `video` and each catalog object used for scale.

| Field | Meaning |
| --- | --- |
| `what` | Label for the check. |
| `kind`, `a`, `b` | The quantity, in the same terms as a measurement. |
| `expectedM` | Reference value in metres. |
| `referenceSigmaM` | One standard deviation of the reference, including identification of the feature. |
| `lineage` | Sources behind the reference. |
| `cluster` | Checks that share a cluster count once. |
| `tier` | `A` commissioned survey, `B` standardized part or surveyed as-built, `C` public lidar, imagery or records, `D` a second capture. |
| `holdoutId`, `evidence` | Optional registry id and list of evidence ids. |

Unknown fields and malformed checks are refused. Choose checks before fitting, and retire any that were used to tune the scene.

## How checks are judged

Checks are grouped by quantity class, and a measurement draws only on its own class.

| Class | Kinds |
| --- | --- |
| `length` | `distance`, `length`, `plan` |
| `rise` | `rise`, and `height` between two points |
| `height` | `z` or `height` above the scene datum |
| `diameter` | `diameter` |
| `position-h` | `x`, `y`. Needs two or more control points. |
| `position-v` | `z` or `height` of one point when control fixes absolute height |

A group is inconclusive if any of its checks repeats another, cannot be resolved, or is void. A check is void when it shares lineage with the fit or when the fit's own constraints already fix the quantity, directly or through a chain of bars, rectangles, pitched bays, plumb lines, levels, equal lengths or control points. Lineage ids ignore case and URL scheme, and `survey:x/tile:1` overlaps `survey:x`.

Checks that share a cluster, a landmark, a bay or an equal-length pair count once. With fewer than five independent checks the group is inconclusive.

RMSE combines the observed error with the reference sigma as √(observed² + reference²), keeping every check.

- `rejected`: errors exceed the claimed sigma at 99% confidence, in which case `inflate` gives the factor that would cover them, or the 95% lower bound on RMSE is above 25.4 mm.
- `provisional` (5 to 29 checks) or `certified` (30 or more): the 95% upper bound on RMSE is at most 25.4 mm.
- `inconclusive`: anything else. A pass also requires every reference sigma to be at most 12.7 mm and every reference to be tier A, or tier B for a relative class.

## Read the result

`subInchReady` is true when the fit is unblocked, `errorM` is at most 25.4 mm, the measurement's group passes and, for a relative class, the longest check spans at least half the measurement. A single view with a free lens cannot claim it.

Each metric measurement carries `subInch.verdict` or `subInch.withheld`. `sight solve` and `sight explain` report `holdout.groups` with each verdict and `holdout.checks` with each scored check. `errorM` is left as fitted.

Rust callers can score a fit with `sight::solve::claims::Claims::evaluate`.
