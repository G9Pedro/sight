# Dense reconstruction in a region of interest

`sight auto --roi roi.json` confines dense reconstruction to one part of the scene. Sight reads `roi.json` from the input directory when `--roi` is absent. MCP takes the path as `roi`.

Without a region, dense reconstruction spreads its view budget evenly over the capture, so a structure seen in a few frames of a long flight can vanish. With one, the views, their matching partners, the working resolution and the depth searched along each ray all follow from the region.

```bash
sight auto --input capture --out tanks --roi roi.json
```

## Pick the region in a frame

Use this form before the solve, when the model's coordinates and scale are unknown.

```json
{ "seen": [{ "frame": "f002", "px": [1100, 700] }], "radiusPx": 400, "gsdPx": 2 }
```

The region is an upright cylinder around the picked point. Its radius is `radiusPx` pixels at the point's depth in the first pick's frame, and it extends one radius above and below the point.

- `frame` is a registered frame id. `at` instead names a time in seconds and uses the nearest registered frame within 2 s. Use `frame` when several videos share the same clock.
- `px` is in pixels of the decoded frame, or of `size: [width, height]` when given. `radiusPx` and `gsdPx` use the same pixels as the first pick.
- One pick takes its depth from the sparse points around it. Two or more picks of the same point in different frames are triangulated and need no sparse points nearby.

## Give a box

When the model's coordinates are known, for example from an earlier run of the same capture or in a frame fixed by control, give an axis-aligned box in the coordinates of the output cloud.

```json
{ "min": [-20, -15, -2], "max": [20, 15, 18], "gsd": 0.05 }
```

## Spacing

`gsd` sets model units per working pixel. `gsdPx` sets the same spacing in pixels of the first pick. All views share one spacing. Without either, the typical crop of the region gets the width of the `--quality` preset.

Views are never sampled finer than their own pixels. The total is also held to the working pixels `ultra` uses for 72 views of 16:9 video, so a very fine request can come back coarser. Compare `gsd` with `gsdRequested` in the report.

## Which views are used

A view is kept when it holds at least 30% of the region (less when no view holds half), samples it no more than 2.5 times coarser than the sharpest views, and observed a reasonable share of the sparse points inside it. The last test drops views that face the region through an obstacle. Picked frames skip these filters, and the filters relax when fewer than five views would remain. If more views remain than the preset allows, Sight keeps those that add new directions.

## Output

The cloud holds only points inside the region. `runtime.roi` in `result.json` reports the resolved `shape`, `center`, `min` and `max`, plus `up`, `radius` and `halfHeight` for a cylinder. It also gives the median `gsd`, the number of sparse `tracks` inside, `viewsSeeing`, `points`, and for each used view its `frame`, searched `depth` interval, `gsd` and working `size`.

A region that cannot be placed, is seen by fewer than two views, or yields no points fails the run. Sight does not fall back to the whole scene.

## Limits

- The region path runs on the CPU.
- Masks still restrict pixels, but the visual hull is skipped.
- Video keyframes are chosen before the solve, so the region does not change which frames are extracted. Raise `--max-frames` if the target appears only briefly.

From Rust, call `sight::dense::reconstruct_dense_in_roi` with a `RoiSpec`.
