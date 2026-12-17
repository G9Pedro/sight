# Joint motion and camera timing

Use `sight motion` with tracked pixels and calibrated, stationary cameras. The world-to-camera transform is `R * X + t`, with row-major R, metres, +Z forward and pixel Y increasing downward. Per-camera `k1` uses Sight's radial model and defaults to zero. Use relative seconds and a common metric frame. This example moves a point 0.5 m in one second.

```json
{
  "timesS": [0, 1],
  "cameras": [
    {"camera":{"f":800,"cx":640,"cy":360,"r":[1,0,0,0,1,0,0,0,1],"t":[0,0,0]},"height":720},
    {"camera":{"f":800,"cx":640,"cy":360,"r":[1,0,0,0,1,0,0,0,1],"t":[-1,0,0]},"height":720}
  ],
  "tracks": [
    {"id":"mark","observations":[
      {"camera":0,"timeS":0,"px":[640,360],"sigmaPx":0.25},
      {"camera":1,"timeS":0,"px":[480,360],"sigmaPx":0.25},
      {"camera":0,"timeS":1,"px":[720,360],"sigmaPx":0.25},
      {"camera":1,"timeS":1,"px":[560,360],"sigmaPx":0.25}
    ]}
  ]
}
```

## Timing model

Each track has a free XYZ state at each time in `timesS`. Between knots the path is linear. Timestamp each frame at the middle row. The observation time is

```
timeS + offsetS + readoutS * ((pixelY + 0.5) / height - 0.5)
```

Positive readout scans downward. Camera fields `offsetS` and `readoutS` default to zero and remain fixed unless `fitOffset` or `fitReadout` is true. Camera 0 anchors clock offset. The initial clock guesses must yield triangulable trajectories. End segments permit extrapolation up to a quarter segment. Track motion over many rows and use redundant independent views to distinguish clock shifts from readout. The graph supports 2–32 cameras and up to 64 total XYZ knots across all tracks.

## Optional physical observations

All indices are zero-based. All sigmas must be positive. Each observation adds a soft constraint. Use independent inputs and include model discrepancy in each sigma. Z points up for spans and shadows.

- Set `accelerationMps2` and `sigmaAccelMps2` on a track to constrain the change in segment velocity divided by the time between segment midpoints. Requires three or more knots.
- Top-level `links` entries such as `{"tracks":[0,1],"lengthM":2,"sigmaM":0.001}` constrain the distance at each knot. Add `"alphaPerK":0.000012,"deltaK":[0,10]` for linear expansion with one temperature change per knot.
- Top-level `spans` entries such as `{"tracks":[0,1,2],"knot":1,"sigmaM":0.002,"loadOverEi":0.0003}` constrain level supports, horizontal midpoint and downward midpoint sag. The simple beam approximation uses 5wL⁴/(384EI) under uniform load. Replace `loadOverEi` with `catenaryAM` for a symmetric catenary with sag a(cosh(L/(2a))−1).
- Top-level `shadows` entries such as `{"tracks":[0,1],"knot":0,"sunDirection":[1,0,1],"sigmaM":0.03}` constrain a shadow tip and casting point to line up with a supplied ephemeris direction in world coordinates.

## Reading a result

`status: ok` reports a local fit. Delta uncertainty includes cross-knot covariance and marginalizes free timing parameters. Speed is the segment chord length divided by elapsed seconds. Its linearized sigma is null when displacement is too close to zero. Fixed camera timings have null sigma. All sigmas assume independent Gaussian input noise, fixed camera calibration and correct correspondence, treating the measured row as a fixed time covariate. The covariance scales up with reduced chi-squared when above one.

`unavailable` withholds estimates on invalid projections, rank loss, convergence failure, lack of residual degrees of freedom, or residual conflict. The conflict thresholds (any scalar residual above 5σ or reduced chi-squared above 4) are heuristics. The zero-based worst row counts X/Y pairs in track order, then each track's optional acceleration XYZ rows before the next track, followed by links, spans and shadows.

The solver cannot infer changes in camera calibration between sessions or validate camera scale. Absolute accuracy, uncertainty coverage and timing need independent reference data. These outputs alone cannot establish structural safety or forensic conclusions.
