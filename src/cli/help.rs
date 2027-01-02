pub const HELP: &str = r#"sight: measure objects in photos and video frames by one joint solve, with every value's error.

A scene (JSON file) holds views (frames), picks (named points in pixels), known sizes and geometry,
and the measures you want. Every command that changes the scene saves it, re-solves everything
together, and prints the measures with errorM, what limits each, and warnings. A scene-bundle
JSON is already a scene.

  sight init <scene> [--snap off|corner]              new empty scene
  sight view <scene> <name> [--frame <png|jpg> | --size W,H | --rm]   add, change or remove a view
        [--fov DEG [--fov-sigma DEG]] [--range M [--range-sigma LN]]
        [--tilt DEG --tilt-sigma DEG] [--lens <other view>] [--up X1,Y1,X2,Y2] [--video URL --t S]
  sight pick <scene> <point>@<view>=X,Y ...           pick points (X,Y in frame pixels); =- removes
        [--sigma PX] [--snap off|corner]               pick precision (default 1.5 px, clickPx)
  sight circle <scene> <name> <view> X,Y X,Y ...       a circle's rim (6+ points, round >180 deg)
        [--diameter M|OBJECT.dim] [--sigma M] [--vertical]
  sight cylinder <scene> <name> <view> L0 L1 R0 R1     vertical cylinder tangent limbs (X,Y pairs)
        [--diameter M|OBJECT.dim] [--sigma M] [--axis PT]
  sight edge-pair <scene|frame> [view] A B             fit parallel edges and estimate separation in pixels
        [--along PX] [--r PX] [--polarity auto|same|opposite] [--apply]
  sight bar <scene> A B <M|OBJECT.DIM> [--sigma M]     a known length (scale). OBJECT from `sight priors`
  sight rect <scene> P0 P1 P2 P3 <W> <H>              a known-size rectangular facet (locks scale+pose)
        [--orientation horizontal|vertical|any] [--sigma M] [--name N]
  sight coplanar <scene> P0 P1 P2 P3 [P...]           3D coplanar constraint (sloped roof, ramp, slab)
  sight level <scene> <group> P... [--z M --z-sigma M] points at one height (first group is the datum)
  sight vertical <scene> A B                           B straight above A
  sight shadow <scene> <top> <tip> <view>              shared directional sun-shadow ray
        [--sigma DEG] [--group NAME]
  sight curve <scene> <parabola|circle|catenary> P...  planar arch/rib curve through points
        [--plane A,B,C] [--sigma M] [--name N]
  sight bay <scene> P0 P1 P2 [P...]                    uniform periodic structural lattice
        [--pitch M|OBJECT.DIM] [--indices 0,1,...] [--sigma M] [--name N]
  sight right <scene> A B C [--3d]                     right angle at B (plan or --3d)
  sight parallel <scene> A B C D [--sigma DEG]         AB parallel to CD, in plan
  sight equal <scene> A B C D [--sigma M]              |AB| = |CD|
  sight plane <scene> <through-pt> <along-pt1> <along-pt2> P... vertical plane (wall) through point names
  sight horizon <scene> <view> X,Y X,Y ...             the sea-level or flat horizon
  sight measure <scene> <kind> A [B [C]] [--name N] [--truth M]
        kinds: distance, plan, rise, z, x, y, diameter, angle, angle3d
  sight rm <scene> <point|pick|view|circle|cylinder|shadow|curve|bay|plane|bar|rect|coplanar|level|measure> <name>
  sight look <scene|frame> [view] [X,Y|pt...]          pixel grid, residuals, --plate, or --svg blueprint
        [--r PX] [--plate] [--out path] [--svg [path]] [--theme dark|light] [--embed-image]
  sight overlay <scene> [view] [--out path]            reprojection crosses, error vectors, circles,
        [--vec-scale N] [--svg [path]] [--theme dark|light] horizon line, tilt HUD, and metric calipers
  sight rectify <scene> <view> <plane>                 metric 1:1 orthographic plane unwarping
        [--ppm N] [--pad M] [--units m|in|both] [--out path]
  sight ortho <scene> [view]                           ground-plane metric orthophoto with ruler grid
        [--ppm N] [--z M] [--level G] [--pad M] [--units m|in|both] [--out path]
  sight snap <scene|frame> [view] [X,Y|pt...]          refine corner, saddle or edge-intersection picks
        [--r PX] [--mode off|corner|edge|rim|edge-pair] [--circle N] [--along PX] [--polarity auto|same|opposite]
  sight connect <scene> [viewA viewB]                  wide-baseline affine cross-media tie stitching
        [--wide] [--max-ties N] [--prefix tie] [--apply]
  sight validate <scene>                               handedness, mirror-order & epipolar tie audit
  sight predict <scene> [view] [--apply]               epipolar & 3D correspondence transfer
  sight solve <scene> [--full]                         solve and print (--full adds points, bars)
        [--model <model.json|run dir|none>]            start from cameras solved by `sight auto`
  sight explain <scene> [measure]                      what sets each error, share by share
  sight next <scene> [measure] [--top N]               actions ranked by predicted error drop
  sight batch <scene> <file|->                         many commands (one per line), one solve
  sight priors [query]                                 objects of published physical size
  sight note <scene> <text...>                        set the scene note
  sight import <points-file> <scene>                  import into a new scene
  sight eval <case.json>...                            check measures against known truth
  sight eval-points <case.json>                        measure a points file case blind
  sight auto --input <dir> --out <dir>                 automatic reconstruction pipeline
        [--requests <file>] [--footprints <file>] [--masks <dir>] [--intrinsics <file>]
        [--focal-prior PX:SIGMA]
        [--video <file|dir> ...] [--start TS --end TS] [--max-frames N] [--video-height PX]
        [--mesh] [--cad] [--frame-lenses] [--quality draft|standard|high|ultra] [--roi <file>]
        [--sparse-only] [--tiles] [--render] [--report] [--splat] [--progress] [--control <file>]
  sight register <model.json> --control <file> [--out <file>] [--joint [--tracks <file>]]  register solved cameras to site control
  sight grab <video> --out <dir>                   select local video keyframes (--select parallax for shots)
        [--at TS1,TS2,...] [--start TS --end TS --every S] [--res native|4k|1080|720] [--max-frames N]
  sight render <cloud.ply | auto-dir> [--out <png|dir>] zero-GPU 3D contact sheets, diagnostic modes & turntables
        [--views sheet|modes|hero|top|front|side|turntable] [--color shaded|rgb|height|normal|cad]
        [--width N] [--height N] [--az DEG] [--el DEG] [--zoom F] [--splat N] [--frames N]
  sight query <cloud.ply | auto-dir> <subquery>        spatial intelligence & 3D metrology engine
        stats | measure <A> <B> | nearest <X,Y,Z> [--k N] | slice <axis=val> [--svg out.svg]
        crop [--min X,Y,Z] [--max X,Y,Z] [--out sub.ply] | diff <ref.ply> [--out-heatmap diff.ply]
        calibrate (--scale F | --from A --to B --length M|OBJ.DIM) [--out dir]
  sight report <cloud.ply | auto-dir> [--out report.html] standalone zero-CDN interactive WebGL2 3D showcase
        [--max-points N] [--title TEXT]
  sight splat <cloud.ply | auto-dir> [--frames <dir>] --out <dir>  GPU 3D Gaussian Splatting trainer & 3DGS PLY export
        [--steps N] [--max-gaussians N] [--width N] [--lr F]
  sight map <draw|align|inspect> <scan | plan.json | map.geojson>  floor plans, GeoJSON map alignment & CAD blueprints
        [--footprints <map.geojson>] [--out <dir>]
        [--crs EPSG:4326|local] [--origin LON,LAT[,H]] [--origin-height M]
  sight model <plan.json | map.geojson | scan-dir> --out <dir>     one-command 3D model builder & universal exporter
        [--formats glb,obj,stl,usda,dxf,geojson]
        [--crs EPSG:4326|local] [--origin LON,LAT[,H]] [--origin-height M]
  sight prove | capture | motion | edge-cad <request.json|->  audit proposals, plan views, fit tracks or STEP
  sight gpu-bench [--n N]                              benchmark zero-dependency native GPU compute vs CPU
  sight inspect <path>                                 universal inspector (auto run, PLY, mesh, CAD, tiles, scene, img)
  sight mcp                                            start built-in zero-dependency MCP JSON-RPC 2.0 server (stdio)
  sight doctor | sight schema [cmd] | sight guide [topic] [--md]  agent preflight, JSON schemas & workflow playbooks
  sight mesh <cloud.ply> --out <mesh.glb|.ply|.stl|.obj>   surface mesh from an oriented coloured point cloud
        [--voxel SIZE | --depth N] [--target-tris N]   (x y z nx ny nz + rgb, as dense.ply): resolution from point
        [--density N] [--trim N] [--levels N]          density unless given (--density points per voxel); faces
        [--min-component N]                            under --trim points per voxel go, so unobserved regions stay
                                                       open; --levels coarser passes cover sparse areas; components
                                                       under --min-component triangles are dropped as floaters
  sight cad <cloud.ply | auto-output-dir> --out <dir>  scan to CAD: planes, cylinders, spheres and boxes with 1-sigma
        [--step] [--dxf] [--ply]                       uncertainties, relationships and dimensions in cad.json
        [--section axis=value ...]                     (docs/cad-json.md); B-rep STEP, DXF outlines and section cuts
        [--min-inliers N] [--tolerance M]              (x=, y=, z=, up=H above the ground, or n=nx,ny,nz,d)
        [--voxel LENGTH] [--max-points N] [--units m|arbitrary]
        [--scene <auto-dir|result.json>] [--up X,Y,Z]
        [--roi X0,Y0,Z0,X1,Y1,Z1]
  sight tile --input <cloud.ply> --out <dir>           point cloud to a streaming level-of-detail tile set
        [--normals] [--node-points N] [--memory-mb N]  (docs/tiles.md; view it with web/tiles-demo.html)
  sight bench --bin [label=]<sight binary>...          score binaries on accuracy, completeness and speed against
        [--eth3d <dir>] [--real <dir>] [--scenes ..]   ground truth and compare them (sight bench --help)
  sight version | sight --version                     print the version

For solve, explain and auto, --strict exits 3 on blocked or review results.
Exit codes: 0 completed, 1 failed, 2 unavailable, 3 strict reliability check failed.
Global flags: --priors <file> (more known objects; repeatable), --device auto|gpu|cpu, --ffmpeg (decode VP9/AV1 externally), --no-solve, --pretty.
"#;
