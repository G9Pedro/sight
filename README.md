# sight

Sight is a Rust CLI for reconstructing 3D geometry from overlapping images and measuring objects in calibrated views.

## Install

From a checkout with Rust and Cargo installed, run

```bash
cargo install --locked --path .
sight --version
```

Video input requires `ffmpeg` on PATH. Install `ffprobe` for duration detection. The [distribution guide](packaging/README.md) covers npm, Homebrew, WinGet and release archives. Those channels require a published release.

## Reconstruct an image sequence

Place overlapping PNG or JPEG images in `capture/frames/`. Optional inputs include `capture/intrinsics.json`, per-frame masks in `capture/masks/`, and measurement requests in `capture/inputs.json`.

```bash
sight auto --input capture --out reconstruction
```

Read `reconstruction/result.json` for camera poses, warnings and the relative path to any PLY geometry. A result with `status` equal to `unavailable` explains why the reconstruction failed. Check `runtime.geometrySource` for stereo, silhouette and sparse reconstruction details. The silhouette IoU measures the hull before stereo fusion.

## Measure a known feature

Use `sight look frame.png` to locate pixels. For a bar with vertical edges near x = 60 and x = 84, try

```bash
sight edge-pair frame.png 60,100 84,100 --along 120 --polarity opposite
```

The result estimates separation in pixels. Choose edges that correspond to the physical reference. For example, measuring the gap between two rails requires their inner faces. With two named scene points, `--apply` refines each pick perpendicular to the edge in the selected view and preserves its along-edge uncertainty. Use `sight --help` for scene calibration, constraints and measurements.

## Interpret accuracy

Geometry in an `arbitrary_scale` frame has no fixed conversion to meters. A known length or other metric constraint is needed for physical measurements. Where reported, `errorM` estimates one standard deviation under the model assumptions. Pixel residuals, point density and silhouette overlap alone cannot establish sub-inch accuracy. Verify against independent dimensions at the working distance and resolution.
