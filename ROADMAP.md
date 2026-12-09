# sight roadmap

1. Ingest: frames from video with timestamps, sharpness filtering, adaptive keyframes, masks, and camera priors.
2. Feature matching, structure from motion, and robust bundle adjustment in pure Rust, beating stock COLMAP camera pose accuracy and wall time.
3. Lens distortion self-calibration across views: fx, fy, cx, cy, k1, k2, p1, p2 per physical lens, held by a prior and freed by data.
4. Multi-modal georegistration: map control, footprints, imagery, elevation priors, vanishing lines, and sparse LiDAR in one joint factor graph.
5. Hybrid dense geometry: parallel PatchMatch MVS + multi-view visual hull / silhouette carving to oriented PLY clouds with per-point uncertainty.
6. Automatic 3D primitive extraction and sub-inch caliper measurements exported as structured JSON and PLY.
7. Honest physics: pre-flight error floors and calibrated 1-sigma / 2-sigma intervals on every output.
