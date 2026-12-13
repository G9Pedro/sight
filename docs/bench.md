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

There are three kinds of scene:

| Kind | Flag | Compared with |
| --- | --- | --- |
| Rendered | `--scenes tower,yard,model,mug,drum` | the exact surface, in millimetres |
| Laser scanned | `--eth3d <scene dir>` | a laser scan, in millimetres |
| Photo sequence | `--real <frames dir>` | itself: the even frames against the odd ones |

`mug` and `drum` are small masked objects on a turntable, given with masks and lens intrinsics. The
drum is round, so only its surface pattern shows how far it has turned.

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
