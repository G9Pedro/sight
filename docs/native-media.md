# Native media and calibration

Both Cargo manifests intentionally have empty dependency tables. Run these from the repository root.

```sh
cargo build --release --locked --offline
cargo test --locked --offline
cargo build --manifest-path wasm/Cargo.toml --target wasm32-unknown-unknown --release --locked --offline
```

The compiler and target must already be installed. On x86-64 Linux GNU and Windows MSVC, set `RUSTFLAGS="-C target-feature=+crt-static"` before building for static CRT linkage. This uses the platform runtime supplied by the Rust toolchain. Sight ships no third-party media library or decoder executable and starts none unless asked to (see [VP9 and AV1](#vp9-and-av1-through-ffmpeg)). The optional benchmark command launches binaries explicitly supplied for comparison.

## Local movies

```sh
sight inspect flight.mp4
sight grab flight.mp4 --at 2.5,5.5 --out frames
sight auto --video flight.mp4 --max-frames 24 --out scan --mesh --cad
```

- Use MP4, M4V or MOV with progressive 8-bit 4:2:0 H.264 IDR samples. Baseline, Main and High are supported within that subset. JPEG and PNG sync samples are also accepted. Fragmented MP4 supports self-contained initialization and media segments with one sample description per track. Mixed regular and fragmented samples in a single track are unsupported. HEVC, interlace, custom scaling lists, non-IDR predictive pictures and URL downloads are unsupported.
- Selection uses presentation times and sync sample sizes, followed by image-based sharpness, duplicate and cut checks. Byte count only breaks ties. When there are more sync frames than slots, native AVC selection probes the first P picture per gap and blends elapsed time with area-weighted coded displacement. B pictures are skipped. Missing or unsupported probes restore timestamp selection with a warning. Encoded displacement is not a calibrated camera trajectory. Long GOPs limit temporal coverage. Grab records the requested and actual times.
- Auto decodes independent groups of pictures in parallel, up to `SIGHT_THREADS` at once. Each group is decoded once per pass. Candidates stay in memory: up to 128 MiB of the rasters costliest to decode again are retained, and uncached winners are re-decoded. Selected RGB and float luma stay in the packet. At 1920 × 1080, these two buffers alone need about 14 MiB per retained frame. Lower the frame budget or decode height for large clips. Grab explicitly exports PNG files.
- Inspect reports track counts and recorded axes. The library exposes GoPro GPMF, DJI timed text and supported WM169 fields, and keyed QuickTime metadata. Raw device readout ticks have no assumed timebase. Unsupported tracks remain labelled. Accelerometers measure specific force. The library method `Telemetry::stationary_up` requires a caller-confirmed rest interval and a calibrated accelerometer-to-camera rotation. It rejects gaps, non-SI units, rotation, unstable specific force and implausible magnitude. Sustained acceleration can still mimic gravity. It never silently rotates a reconstruction.

## VP9 and AV1 through FFmpeg

Sight has no built-in VP9 or AV1 decoder. Pass `--ffmpeg`, or set `SIGHT_FFMPEG=1`, to decode these codecs in MP4, WebM and MKV files with the `ffmpeg` executable on `PATH`. `SIGHT_FFMPEG` also accepts the path of an executable. Library callers use `video::enable_ffmpeg()`. Codecs with a native decoder never use FFmpeg.

```sh
sight grab flyover.webm --at 2.5,5.5 --out frames --ffmpeg
SIGHT_FFMPEG=1 sight auto --video flyover.webm --out scan
```

Sight still reads the container and chooses the samples. For each group of pictures it sends only the compressed samples from the sync sample to the last requested picture over a pipe, and receives only the requested pictures. FFmpeg is given no file path and is limited to the `pipe` protocol. Colour range and matrix come from the bitstream; untagged high-definition video is treated as BT.709. High bit depth and other chroma layouts are converted to 8-bit 4:2:0, and an odd last row or column is dropped. `sight inspect` reads WebM and MKV without FFmpeg. Directory inputs include `.webm` and `.mkv` files only when FFmpeg is enabled.

`sight grab --select parallax` splits footage at cuts and chooses keyframes by overlap and parallax. See [keyframes](keyframes.md).

## Rotational deskew

Use `--intrinsics file.json` with a calibrated pinhole camera at the decoded resolution. An optional `rollingShutter` object enables correction. The following values illustrate the schema only. Replace every value with measured calibration for the specific recording.

```json
{
  "size": [1920, 1080],
  "focal": 1400,
  "principal": [959.5, 539.5],
  "rollingShutter": {
    "readoutS": 0.012,
    "gyroTimeOffsetS": 0.003,
    "gyroToCamera": [1,0,0, 0,1,0, 0,0,1]
  }
}
```

Readout is signed top-to-bottom time in seconds. Gyro time equals video presentation time plus the supplied offset. The row-major rotation maps recorded gyro components to camera coordinates. Use a single ordered rad/s stream with consistent axes, no track rotation, undistorted frames and no digital stabilization. Missing coverage or gaps over 50 ms during interpolation fail the correction. The solver resamples onto the middle exposure using constant angular velocity per frame, with clamped edge samples. Corrected frames derive luma from the resampled RGB. This model cannot remove translation, blur, changing angular velocity during readout or clock drift. Packet-interpolated timestamps are approximate.

## Still images and reproducibility

The image reader accepts 8-bit sequential and progressive grayscale, RGB and YCbCr JPEG, plus PNG including Adam7 and 16-bit samples. The decoder caps images at 100 megapixels. Adobe-tagged CMYK and YCCK use device-space conversion without ICC profiles. Untagged four-component and arithmetic JPEG are unsupported. JPEG feature extraction uses floating-point inverse-transform luma. RGB exports remain eight-bit. Calibrated focal pixels take priority over the 35 mm diagonal estimate. Focal length in millimeters alone is insufficient. Rounded 35 mm equivalents can seed a fit. Only complete calibrated pixel focal tags qualify for the measured model.

## Subpixel track refinement

After the first bundle adjustment, Sight realigns every track on 13×13
patches of lightly smoothed luma. Each track gets one surface normal, chosen
from the local plane, the dominant scene plane and the viewing direction and
then tilted to maximize correlation across the widest views. Views align
coarse to fine through that plane and once more against the mean of all
aligned patches. Observations with correlation below 0.75 or inconsistent
geometry leave their track. Tracks that cannot be refined keep their detected
positions at about a quarter of the weight. When fewer
than a quarter of all observations align, Sight falls back to two passes of
7×7 multi-scale alignment.

`sight::ba::refine_tracks` exposes the same step to library callers. It
returns refined pixels, the fitted normal and a pixel covariance per
observation. The covariance comes from the alignment residual and Hessian and
is inflated by one factor per problem until it agrees with the reprojection
residuals, so errors in the supplied cameras enlarge it.

`cargo run --release --example flyover_bench -- target/release/sight <work dir> c`
measures camera accuracy on a rendered oblique flyover. It solves the frames
with `sight auto`, triangulates noise-free check points through the solved
cameras and reports their error after a best-fit similarity. Runs `c` and `d`
add tanks, lower contrast, exposure changes, lens distortion and H.264
compression, and need `ffmpeg` with libx264. Runs `a` and `b` use JPEG.

## Automatic lens drift checks

Unmasked captures start with a shared lens for each raster size. Without
supplied intrinsics, each `take` gets its own lens. The CLI treats
`intrinsics.json` as nominal unless it contains `"fixed": true`. To preserve
a measured calibration, include that field alongside `size`, `focal` and
`principal`. A gyro correction or an explicit `calibratedXmp` contract also
locks calibration. Library-created packets keep their original behavior
unless the caller enables `allow_intrinsics_drift`.

After subpixel alignment, Sight reserves observations on long tracks, refits
the shared model, and compares it with per-frame focal lengths and optical
centers. A complete calibrated focal series gets first consideration.
With no supplied intrinsics, the alternative starts from a centered pinhole
and can vary both focal length and center. The optional `--frame-lenses`
flag also tests a joint model earlier on uncalibrated inputs. Without
intrinsics, the focal length is judged again with the variation removed
(see [self-calibration](solver.md#self-calibration-of-unknown-lenses)).

The comparison needs at least five registered views at one resolution, depth
variation, parallax and training observations in all four image quadrants.
A replacement must reduce view-balanced mean prediction error by at least
10% and 0.01 px, improve at least two thirds of views and pass per-view
and parameter bounds. Weak evidence leaves the shared solution in place.
These predictions use tracks already selected by SfM. They cannot establish
absolute scale or independently verify the calibration.

Inspect `runtime.captureDiagnostics.opticalDriftAdjusted`, each view's
`lens.focalPx`, `lens.principalPx` and `lens.imagePx`, and the evidence in `runtime.notes`.
An adjustment requests review. Independent controls remain necessary for
metric use, especially where focal length and depth are hard to distinguish.
This model cannot undo arbitrary nonrigid stabilization or rolling shutter.

Set `SIGHT_THREADS` to control scoped parallel work. The default uses up to eight workers. The WebAssembly kernel runs on one thread. Compare numerical output on the same target and build settings. Floating-point math can differ across platforms. Reprojection error, matched pixels and repeatable output do not certify metric scale. Check the reliability report and verify dimensions against independent measurements.

## Camera path check

Repeated structure, such as the rings of a tunnel lining, lets `sight auto` shift cameras by whole periods while reprojection error stays low. The solved path then folds back for a step or two and resumes its travel. Sight checks each take separately after the solve and leaves the poses unchanged.

The check needs capture order. `--video` and `sight grab` supply it. For other frames, give `timestampS` or `take` in `inputs.json`, either per frame under `frames` or per clip under `clips` with `startS` and `sampleFramesPerSecond`. Frames that have a timestamp and no take form one take. A take whose timestamps are missing or repeated is read in file name order. Put separate shots in separate takes.

A fold is a leg of at most two moving steps that runs more than 120° against the travel before it, or a single such step at either end of the take. A longer leg in the new direction is ordinary motion. Steps shorter than half the local speed, or too short to tell from pose error, are ignored.

`runtime.captureDiagnostics.path` reports `verdict`, the number of `folds`, and one entry per take with the frames around each fold. The overall verdict is the worst take.

| `verdict` | Meaning | `reliability` |
| --- | --- | --- |
| `folded` | Two or more folds in one take, at least one inside it | Blocker `foldedPath` |
| `suspect` | One fold, or folds only at the two ends | Caution `pathFold` |
| `plausible` | No fold found | Unchanged |
| `unknown` | No timed frames, or fewer than six registered cameras per take. `reason` says which | Unchanged |

A deliberate back-and-forth of one or two frames per direction looks like a fold. A constant slip, a slip that never reverses the path, and a reversed stretch of three or more steps all pass. To recover from a fold, sample frames more densely or add distinctive features to the scene.

`python bench/path_gate.py target/release/sight --check` renders a drive through a periodic tunnel and compares the verdict with the true path.

## Explicit fixed per-frame calibration

For a still-image packet with independently calibrated DJI pixel focal lengths, add
`"focalSource": "calibratedXmp"` to the intrinsics contract. Keep its nominal
`focal`, `size`, `principal` and distortion coefficients. Each accepted frame
must match that size and carry a calibrated pixel focal tag. A missing tag or
size mismatch is an error. The nominal focal does not fill gaps. This uses the
individual values during pair verification, triangulation and bundle adjustment.
It does not treat rounded EXIF 35 mm equivalents as fixed calibration.

Use this only when the pixel focal tags describe the decoded raster and the
principal point and distortion are valid across the sequence. Crops, stabilization
and digital zoom can invalidate those assumptions. This explicit calibration
mode differs from automatic model selection with `--frame-lenses`.

## Comparing two binaries with Rust alone

For timing on an existing capture, compile the standalone driver with the
standard Rust toolchain. Run it from the repository root. The output directory
must be new, with an existing parent.

```sh
rustc --edition 2021 -O bench/paired.rs -o target/paired
target/paired OLD NEW runs 6 2 --input CAPTURE --quality standard
```

Use `target/paired.exe` on Windows. The numbers specify worker count and
ABBA blocks. Each block runs the old build, new build, new build, old build.
The driver fixes the device to CPU, supplies a fresh output path per trial,
and sets the candidate's PATH to an empty directory. It prints JSON lines
with elapsed seconds and side (0 for old, 1 for new). It retains the outputs
and CLI logs for inspection. A successful timing run confirms process
completion and the presence of result.json. It does not check geometry.

## Local qualification

The independent fixture and scoring tools need Python with NumPy, SciPy and Pillow. Provide paths to
matching release builds on the same host. The legacy binary needs its old media
tools on PATH. The video comparisons give the candidate an empty tool search path.
Both timed comparisons use the same Rust driver above. Python prepares inputs
before the driver starts and scores results after it exits. Fixture generation
uses FFmpeg for test clips and Pillow for JPEG encoding. NumPy and SciPy
provide independent camera transforms and surface measurements. Run the full set
with Python 3.11 or newer. Use a new output directory for each comparison.

```sh
python bench/qualify_native.py OLD NEW hero8.mp4 --jobs 6 --blocks 2 --out qualification
```

The manifest records hashes of both binaries, input video and scoring scripts,
plus individual exit codes. The runner preserves all failures, continues through
the remaining probes and returns nonzero if any fail or the inputs change.
Run individual probes for diagnosis.

```sh
python bench/compare_native.py OLD NEW --jobs 6 --blocks 2
python bench/compare_video.py OLD NEW hero8.mp4 --jobs 6 --blocks 2
python bench/compare_capabilities.py OLD NEW
python bench/lens_truth.py NEW --seed 119 --fraction 0.015
python bench/shutter_truth.py NEW --jobs 2
```

The still-image comparison alternates whole processes in ABBA order. It checks
the point cloud hash, scores each reconstruction against a known rig and surface,
and rejects any measured JPEG metric regression above numerical tolerance.
The video comparison validates registration and output structure. It cannot
establish geometric accuracy from uncalibrated footage. The format probes also
check requested timestamps, because selecting a different sync frame can produce
a valid file while losing the requested moment. The zoom stress test renders
each view using its own focal length before image formation. Its measured mode
supplies the exact renderer calibration and is an upper bound on what real tags
can deliver. It is not a blind self-calibration result.

The shutter test renders a camera rotation at each scanline over a 24 ms
readout. It uses FFmpeg only to encode the test fixture, inserts a synthetic
constant-rate gyro track, and runs the native CLI twice with an empty tool
search path. Both passes must retain all 12 views for the camera IDs to match
the physical rig. Only the corrected pass receives the calibrated readout,
axis transform and time offset. This tests the geometry under known calibration.
It does not validate real sensor synchronization or recover unknown readout.
