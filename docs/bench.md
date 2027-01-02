# Comparing builds

`sight bench` scores one or more `sight` binaries on accuracy, completeness and speed. It runs each
binary as a black box and reads only its `result.json` and point cloud, so any build can be
compared with any other.

```sh
sight bench --bin main=old/sight --bin new=target/release/sight --repeats 2 --out scorecard
```

The first binary is the baseline. Each difference is marked better, worse or within noise. Noise is
the larger of the spread between repeats and a fixed floor for that metric. The scorecard is
written as `scorecard.json` and `scorecard.md`.

## Replaying detail and metrology regressions

Build both binaries with the same Rust toolchain and release settings. Install
the packages in `bench/requirements.txt` and use a fresh output directory.

```sh
python bench/replay.py ./old/sight ./new/sight --out artifacts/replay
python bench/check_determinism.py ./new/sight --threads 1 2 8
```

The first command replays 96 dimensions, six readiness and refusal controls,
then CAD extraction on a common baseline cloud. The controls carry no held-out
checks, so the clean one must be withheld only for that reason and the others
because the fit itself is unsound. The CAD gate compares
per-panel depth coverage, plane count relative to the four known panels,
and projected silhouette precision, recall and intersection over union.
A 2.5 mm grid covers the target and the surrounding empty space. Filling
holes or expanding outlines can improve recall while violating precision. Use `--metrology-only` to
stop there. The full run also renders six cases covering clean and degraded
inputs at Standard 512×384 (seed 589), Ultra 512×384 and Ultra 1024×768
(seed 73). It compares held-out camera errors, surface p90, 12.7 mm step
error and precision, recall and F1 at 5, 12.7 and 25.4 mm. A lower point
count is recorded separately. A denser cloud cannot compensate for worse
coverage. A binary that ignores Ultra is ineligible for that comparison.

Check `run.json` for the binary hashes, `baseline.json` and `candidate.json`
for individual measurements and per-panel coverage, and `detail.jsonl` for
changes by fixture. A nonzero exit indicates a failed run or a regression.
The second command checks raw PLY identity across CPU thread counts.

To check automatic camera correction, run the nine optical scenarios twice
with different texture and noise seeds.

```sh
python bench/optics_replay.py ./new/sight --check > optics.jsonl
python bench/optics_replay.py ./new/sight --check --seed 431 > independent.jsonl
```

`--check` requires every scenario to pass the reference limits. Omit it
when recording a failing baseline. Compare the packet hashes, quality and
flags before comparing metrics. Both runs share the same rig and optical
perturbations. Changing the seed does not simulate a different camera.

## Scene types

There are three kinds of scene:

| Kind | Flag | Compared with |
| --- | --- | --- |
| Rendered | `--scenes tower,yard,model,mug,drum,strip` | the exact surface, in millimetres |
| Laser scanned | `--eth3d <scene dir>` | a laser scan, in millimetres |
| Photo sequence | `--real <frames dir>` | itself: the even frames against the odd ones |

`mug` and `drum` are small masked objects on a turntable, given with masks and lens intrinsics. The
drum is round, so only its surface pattern shows how far it has turned.

`strip` is an 800 m row of buildings flown once by a drone, in 100 frames. It runs only when named.

`--control surveyed,coarse,map` adds a comparison of [registration to control](control.md) for each
rendered scene. Eight control points get noise of 10/15 mm, 0.3/0.5 m or 1/1 m (horizontal/vertical).
The binary registers its solve with `sight register` and with `sight register --joint`, and up to 60
check points that neither fit saw are triangulated through both sets of cameras. Values are means
over three draws of control. For example:

```sh
sight bench --bin ./target/release/sight --engine-args "--sparse-only" --scenes strip --width 960 --repeats 1 --control surveyed
```

Rendered and scanned scenes are aligned to the reference by the camera centres before scoring. The
surface is also scored after a second alignment of the cloud itself, which separates a shape error
from a pose error. Photo sequences have no reference, so they show repeatability, not accuracy.

`--engine-args "<flags>"` and `--frame-scale 0.5` apply to the `--bin` before them, so one binary can
be compared with itself under different settings. `sight bench --help` lists every flag.

[ETH3D](https://www.eth3d.net) scenes are not included. Download a scene's `dslr_undistorted` and
`dslr_scan_eval` archives and unpack them side by side. The data is licensed CC BY-NC-SA 4.0 and
comes from Schöps et al., A Multi-View Stereo Benchmark with High-Resolution Images and
Multi-Camera Videos, CVPR 2017.

`bench/reference.py` is the smaller fixed check that continuous integration runs.
