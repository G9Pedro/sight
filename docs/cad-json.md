# cad.json (`sight.cad/1`)

`sight cad` turns a point cloud into parametric geometry: planes with outlines, cylinders, spheres
and boxes, the relationships between them, dimensions and section cuts. `cad.json` is the complete
result; `cad.step` and `cad.dxf` are derived from it.

```
sight cad <cloud.ply | auto-output-dir> --out <dir>
          [--step] [--dxf] [--ply]
          [--section axis=value ...]
          [--min-inliers N] [--tolerance M]
          [--voxel M] [--max-points N] [--units m|arbitrary]
          [--scene <auto-output-dir | result.json>] [--up X,Y,Z]
          [--roi X0,Y0,Z0,X1,Y1,Z1]

sight auto <input> --out <dir> --cad      # run it at the end of the pipeline
```

| flag | meaning |
| --- | --- |
| `--out <dir>` | output directory (created); `cad.json` is always written |
| `--step` | also write `cad.step` (ISO 10303-21, AP214 B-rep) |
| `--dxf` | also write `cad.dxf` (ASCII R12) and one 2D `section-<n>-<label>.dxf` per section |
| `--ply` | also write `cad-segments.ply`, the working cloud coloured by primitive |
| `--section axis=value` | repeatable. `x=1.5`, `y=..`, `z=..` cut on a frame axis; `up=H` cuts `H` above the ground, across `frame.up` (see Up axis); `n=nx,ny,nz,d` cuts on the plane `n.x = d` |
| `--tolerance M` | inlier distance, in cloud units. Default: 3 x the measured noise, clamped to 0.1 .. 1.5 voxels |
| `--min-inliers N` | smallest accepted primitive, in working points. Default: max(50, working points / 400) |
| `--voxel M` | working voxel size. Default: chosen so the working cloud has about `--max-points` points |
| `--max-points N` | working cloud size target, default 300000. Raise it to resolve smaller features, at a cost in time |
| `--units` | override the unit label. Default: `m` when the cloud's frame is metric, else `arbitrary` |
| `--scene` | the `sight auto` run that produced the cloud, for a cloud stored elsewhere, such as a crop. Its frame, `scene` and `cameras` are used. Fails if it holds neither a scene up nor oriented cameras |
| `--up X,Y,Z` | use this direction in the cloud's frame as up |
| `--roi X0,Y0,Z0,X1,Y1,Z1` | look for solid candidates only inside this box, in the cloud's frame |

Given an `auto` output directory, the cloud and its frame come from `result.json`. Given a PLY, a
`result.json` (or `<name>-result.json` for `<name>-dense.ply`) beside it supplies the frame and
the capture's orientation.

`sight auto --cad` writes `cad.json`, `cad.step` and `cad.dxf` into the run's output directory and
adds a `cad` object to `result.json`: `{ path, schema, step, dxf, units, counts, relationships,
dimensions, rejected, rejectedByReason, solids }`. A CAD failure does not fail the run.

## Conventions

- All coordinates are in the cloud's own frame, right-handed, in `units`. Nothing is re-oriented:
  a three.js viewer can draw the cloud and this file in the same space. The one exception is the
  `params` and ground grid of `solids`, which use `solids.frame`.
- `units` is `"m"` or `"arbitrary"`. A photo-only reconstruction has no scale, so its lengths are
  only meaningful as ratios.
- Vectors are arrays: `[x, y, z]` in 3D, `[u, v]` in a plane's or section's own 2D frame.
  Directions are unit length.
- Every `sigma` is a 1-sigma standard uncertainty in the same unit as the value it belongs to
  (angles in degrees, named `...Deg`).
- Numbers are rounded to 9 significant digits. Keys are camelCase.
- Ids (`plane-3`, `cylinder-1`, `box-1`, `solid-1`, `dim-4`, `section-1`) are unique in the file and are how
  objects refer to each other.

## Top level

| key | type | meaning |
| --- | --- | --- |
| `schema` | string | `"sight.cad/1"` |
| `generator` | string | e.g. `"sight 0.1.0"` |
| `units` | string | `"m"` or `"arbitrary"` |
| `frame` | object | `kind`: the cloud's frame as `sight auto` reported it (`local` and `reference` are metric), or `unknown` when no result.json was found. `up`: unit vector used for `up=` sections and to orient cylinders and boxes. `upSource`: where it came from in prose, e.g. `"normal of plane-1"`. `upMethod`: the same as a code. `upConfidence`: 0 to 1, absent for `given`, `largest-plane` and `default`. See Up axis |
| `source` | object | `path`, `points` (in the file), `workingPoints` (after voxel averaging), `voxelSize`, `noiseSigma` (median local surface roughness), `orientedNormals` (whether the cloud carried usable normals), `bounds` `{min, max}` |
| `tolerances` | object | `distance` (inlier distance used), `minInliers`, `angleDeg` (base tolerance for parallel/perpendicular) |
| `primitives` | array | see below |
| `relationships` | array | see below |
| `dimensions` | array | see below |
| `sections` | array | one per `--section` |
| `rejected` | array | up to 40 refused candidates, largest first, `{kind, code, reason, inliers, rms}`. The largest example of every `code` is kept. See What gets rejected |
| `rejectedCount` | number | how many were refused in all |
| `rejectedByReason` | object | every refusal counted by `kind`, then by `code`: `{"cylinder": {"shortArc": 6}, "box": {"tooFewFaces": 1}}`. The counts sum to `rejectedCount` |
| `searchStop` | object | why the search for primitives ended, `{reason, rounds, remainingPoints}` |
| `unassignedFraction` | number | share of working points that belong to no primitive |
| `solids` | object | candidate solids with per-side evidence and covariance. See Solid candidates |
| `exports` | object | files written beside this one (see Exports) |
| `timings` | object | seconds per stage: `loadSeconds`, `voxelSeconds`, `detectSeconds`, `modelSeconds`, `sectionSeconds`, `solidsSeconds`, `exportSeconds` |

## Primitives

Each entry has a `type` of `plane`, `cylinder`, `sphere` or `box`. Common fields:

| key | meaning |
| --- | --- |
| `id` | unique id |
| `inliers` | working points (voxels) supporting the fit |
| `sourcePoints` | points of the input cloud those voxels stand for |
| `rms` | RMS distance of the inliers to the fitted surface |
| `residualCorrelation` | lag-1 correlation of neighbouring residuals. Reconstruction noise is spatially correlated; the reported sigmas are the least-squares sigmas inflated by `sqrt((1+r)/(1-r))` to account for it. Not on boxes |
| `contrast` | of the points within 3 tolerances of the surface, the share that lie within 1. Low values mean the surface is drawn through clutter. Not on boxes |
| `normalSpreadDeg` | RMS angle between local normals and the fitted surface normal. Not on boxes |
| `color` | `[r, g, b]`, 0-255, mean colour of the inliers |

### plane

| key | meaning |
| --- | --- |
| `point` | centroid of the inliers, on the plane |
| `boundaryPoints` | Optional count of extra working samples used only to trace the outline. Omitted when zero. |
| `normal` | unit normal; points towards the observer when the cloud has oriented normals |
| `offset` | `normal . x = offset` for every x on the plane |
| `u`, `v` | in-plane unit axes; `u x v = normal`. A 2D point `[a, b]` is `point + a*u + b*v` |
| `area` | outline area, holes removed |
| `size` | `[long, short]` of the minimum-area bounding rectangle |
| `outline` | `{ outer, holes }` in the plane's 2D frame. `outer` is counter-clockwise, each hole clockwise; polygons are implicitly closed (the first point is not repeated) |
| `outline3d` | the same polygons as 3D points, ready to draw |
| `partOf` | id of the box this plane is a face of, when it is one |
| `sigma.offset` | of `offset` |
| `sigma.normalDeg` | of the normal direction |
| `sigma.outline` | of outline vertex positions in the plane: half the outline raster cell. The outline is traced from occupancy, so it is far less certain than the plane itself |

With automatic tolerance, Sight can follow a noisy plane into adjacent samples when
the local normals and depth changes support a continuous surface. These extra samples
can change the outline, area and size. They remain unassigned in the segmentation and
do not contribute to the inlier count, plane fit, RMS, colour or fit covariance.
A residual patch absorbed this way appears in `rejected`. Supplying `--tolerance`
disables this extension.

For a noisy, extended outline with four well-supported sides, the outer loop can
be regularized to a rectangle in the local plane frame. Each edge needs a strict
majority of supporting cross-sections. The fit rejects recessed right-angle corners,
large notches, missing corner support and cuts through holes. Smaller variations
can still be smoothed. The reported `sigma.outline` describes raster resolution
only. Inspect edge positions independently before using them for a close fit.

### cylinder

| key | meaning |
| --- | --- |
| `center` | midpoint of the axis segment |
| `axis` | unit direction from `base` to `top` |
| `base`, `top` | ends of the axis segment (the observed extent) |
| `radius`, `height` | |
| `arcDeg` | angular extent that was observed, 360 for a full round |
| `solid` | true when at least 270 degrees were seen: exported as a closed solid. Otherwise only the observed patch is exported |
| `sigma.radius`, `sigma.axisDeg` | |
| `sigma.position` | of the axis position, perpendicular to the axis |
| `sigma.height` | from the working resolution: the ends are where the data stops, not fitted surfaces |

### sphere

`center`, `radius`, `coverage` (share of the sphere's surface that was observed, 0..1),
`sigma.center`, `sigma.radius`.

### box

Built from three mutually perpendicular planes that meet at a convex corner; opposite faces are
taken from fitted planes where they exist, otherwise from the extent of the data.

| key | meaning |
| --- | --- |
| `center` | |
| `axes` | three orthonormal directions, ordered to match `size` |
| `size` | `[length, width, height]`, largest first |
| `faces` | ids of the planes that are faces of this box (each has `partOf` set) |
| `bounds` | per axis `[low, high]`: what fixed each face. A plane id; `"support:<id>"` when the box stands on a larger plane that is not one of its faces; or `"extent"` when that side was not observed and the data's extent was used |
| `squarenessDeg` | largest deviation from 90 degrees between the measured face normals |
| `sigma.size` | per axis. An axis bounded by `"extent"` is only good to about a voxel |
| `sigma.center`, `sigma.axesDeg` | |
| `inliers`, `sourcePoints`, `rms` | pooled over the faces |

## Relationships

`{ kind, a, b, deviation, tolerance, unit }`. `a` and `b` are primitive ids. `deviation` is the
measured departure from the ideal relation and `tolerance` the limit it was accepted under, both
in `unit` (`"deg"` or `"length"`).

| kind | between | deviation |
| --- | --- | --- |
| `parallel` | plane/plane (normals), cylinder/cylinder (axes), plane/cylinder (axis lies in the plane's direction) | angle |
| `perpendicular` | plane/plane, cylinder/cylinder, plane/cylinder (axis along the normal) | departure from 90 degrees |
| `coplanar` | parallel planes closer than `tolerances.distance`; replaces `parallel` | gap |
| `coaxial` | parallel cylinders whose axes are closer than `tolerances.distance`; replaces `parallel` | axis gap |
| `equalRadius` | cylinders and spheres | radius difference |

The angular tolerance is `tolerances.angleDeg`, widened to twice the pair's combined sigma when
that is larger, and never more than `2 * angleDeg`. The radius tolerance is the larger of
`tolerances.distance` and twice the combined radius sigma.

## Dimensions

`{ id, kind, value, sigma, refs, line }`. `refs` are the primitive ids measured; `line` is a 3D
segment `[from, to]` of length `value`, placed for drawing a dimension line.

| kind | refs | value |
| --- | --- | --- |
| `planeDistance` | two parallel planes | distance between them |
| `cylinderDiameter`, `cylinderHeight` | one cylinder | |
| `sphereDiameter` | one sphere | |
| `boxLength`, `boxWidth`, `boxHeight` | one box | `size[0..2]` |

## Sections

One per `--section`, in order.

| key | meaning |
| --- | --- |
| `id`, `label` | `section-1`, and the spec as given (`"up=1.0"`) |
| `point`, `normal` | the cutting plane |
| `u`, `v` | in-plane axes; `uv` coordinates are relative to `point` |
| `thickness` | thickness of the slab of cloud that was projected onto the plane |
| `polylines` | `{ source, primitive?, closed, points, uv }` |

`source` is `"cloud"` for outlines traced from the points themselves, or `"model"` for the exact
intersection of the plane with a fitted primitive (`primitive` holds its id). `points` are 3D,
`uv` the same vertices in the section's 2D frame. When `closed` is true the first point is not
repeated. Model polylines are exact (a circle is sampled densely); cloud polylines are simplified
to about the working resolution.

## Solid candidates

`solids` holds upright cylinders, boxes and panels found object by object above a ground model. It
is built for sites seen from one side, where most objects show only part of their surface. The
candidates are proposals for later refinement. They sit beside `primitives` and are not written to
`cad.step` or `cad.dxf`.

The search keeps the region of interest, turns it upright about `frame.up`, averages points in
voxels sized from their spacing, removes the ground and splits what stands above it into separate
objects. Each object gets its own surface thickness. Cylinders, walls and boxes compete for the same
points before any is accepted. Two walls within 15 degrees of square are enough for a box, with or
without a roof, and a lone wall becomes a panel. Accepted solids are refitted on the raw points.

Only `--roi` and `--min-inliers` (at least 20) steer this search. The default `minPoints` is one
working point in 600 above ground, and at least 50.

| key | meaning |
| --- | --- |
| `frame` | `{at, quat}`: the upright frame, z up, in which every `params` value and the ground grid live. A point `p` of that frame is `at + rotate(quat, p)` in the cloud. Quaternions are `[x, y, z, w]`. For a cloud that is already z-up the frame is the identity |
| `region` | `source` is `given` (`--roi`, with `min` and `max`), `cameras` (a sphere `center`, `radius`, further cut by depth) or `all`; `points` counts the input points kept |
| `voxelSize`, `workingPoints`, `minPoints`, `components` | the working sample, the smallest accepted object and the number of objects examined |
| `candidates` | best supported first, see below |
| `noise` | `{white, corr, corrLen, kernel}`: standard deviations of the per-point and the spatially correlated error, its correlation length, and `white`, `gaussian` or `matern32` |
| `ground` | absent when no ground was found. `point` and `normal` of the plane, `sigmaM` of its height, `tiltSigmaDeg`, `params` (`z`, `slopeX`, `slopeY`), `rmsM`, `points`, and `grid {origin, step, width, height, z, sigmaM}`. `z[j * width + i]` is the ground height at `origin + step * (i, j)`; `grid.sigmaM` is the error of a base seated on it |
| `unexplained`, `unexplainedAboveGround` | share of working points that neither the ground nor a candidate explains, over the whole sample and over the points above ground |
| `rejected`, `rejectedCount`, `rejectedByReason` | as at the top level, for kinds `cylinder`, `box` and `panel` |
| `note` | why nothing was searched, when the region holds too few points |

Without `--roi`, the region comes from the capture's cameras: points between 0.3 and 1.6 times the
subject depth of at least 60% of the cameras, within 1.2 frame half-widths of their centre. The
field of view comes from `runtime.captureDiagnostics.views[].lens` in `result.json`. The whole cloud
is used with fewer than three cameras, when the cameras share no subject, or when the region would
keep over 90% of the points.

### Candidate

Keys ending in `M` are in `units`, so they are metres only when `units` is `"m"`.

| key | meaning |
| --- | --- |
| `id` | `solid-1`, ... |
| `shape` | in the cloud's frame. `cylinder {from, to, radius}`, `box {center, size, quat}` or `panel {outline, thickness, plane {origin, x, y}}` |
| `status`, `cautions` | `ok`, or `weak` with the reasons in `cautions`: an arc under 120 degrees, a radius sigma over 5%, fewer than two walls, a single wall, under 60% support, or halves that disagree |
| `fidelity`, `basis` | `measured`, or `derived` when a side of a box was not observed or a cylinder shows under 180 degrees. `basis` names what fixed those sides |
| `sigmaM` | `{h, v}`: the largest horizontal and vertical sigma among the parameters, with yaw taken at the corner |
| `params` | `{names, values, cov}`, with `cov` row-major. Cylinder: `x, y, radius, height, base`. Box: `x, y, width, length, height, yawRad, base`. Panel: `x, y, width, height, yawRad, base`. `width` runs along `yawRad`, measured from the frame's x axis |
| `quality` | `rmsM`, `support` (share of the observed surface holding points), `spanM`, `arcDeg` (cylinders) and `splitHalfM {h, v}` (half the disagreement between the upper and lower halves of the walls and between two halves of the roof). When only one axis has halves, `measuredAxis` names it and the other repeats its value |
| `points` | points in the refit, at most 40,000 |
| `faces` | `{name, status, basis, center, normal, sigmaM}`. `status` is `observed` or `derived`. Cylinder sides add the directions `from` and `to`, counterclockwise about up, and `arcDeg` |
| `alternatives` | `{type, marginNats}`: rival explanations of a cylinder (`panel`, `box`, `walls`) and how far it beat them |

| basis | what fixed the face |
| --- | --- |
| `surface` | points on the face itself |
| `wall-end` | where the points of an adjoining wall end |
| `roof-edge` | where the points of the roof end |
| `extent` | where the points end in height |
| `ground` | the ground model under the footprint |
| `arc-continuation` | the hidden side of a cylinder seen over less than 360 degrees |

### Uncertainty of candidates

Residuals are binned over each surface. Restricted maximum likelihood over up to twelve well
supported surfaces estimates white plus correlated noise, leaving out surfaces more than twice as
rough as the median. The correlated variance is at most six times the observed variance, because
surfaces cannot show error that varies over distances much longer than themselves. Each covariance
is the sandwich `(J'WJ)^-1 J'WCWJ (J'WJ)^-1` under that model, raised when the solid's own residuals are
larger or its radius varies with height. Derived sides get heuristic sigmas of at least one voxel:
5% of the span for wall ends and 3% for roof edges.

These sigmas describe the scatter visible in the residuals. Bias shared by all views, such as the
slightly small radii that stereo gives on partly seen cylinders, is not included.

### Refused candidates

| code | meaning |
| --- | --- |
| `shortArc`, `shallowArc`, `shortAxis` | cylinder: under 70 degrees of arc, sagitta under 4 or radius under 6 thicknesses, or height under 0.6 radii or 8 thicknesses |
| `fewInliers`, `highResidual` | cylinder: too few points, or residuals that vary systematically around the arc |
| `axisDrift` | cylinder: the upper and lower halves have different axes |
| `filledInterior` | cylinder: points fill the inside |
| `otherShape` | cylinder: a wall, a box or adjoining walls explain the points as well |
| `abruptTurn` | cylinder: the surface turns at a corner |
| `uncertainFit` | cylinder: estimated radius sigma over 15% |
| `undersizedPatch`, `sliver`, `lowCoverage` | wall: too small, over 8 times longer than tall, or under half covered |
| `tooFewFaces`, `boxTooThin`, `noMeetingFaces` | box: one wall and no roof, too shallow, or only parallel walls and no roof |
| `residualLayer` | a wall lying on or beside an accepted solid |

## Exports

`exports` lists what was written, with paths relative to `cad.json`:

```json
{
  "json": "cad.json",
  "step": { "path": "cad.step", "schema": "AP214 (AUTOMOTIVE_DESIGN)", "entities": 909, "solids": 3, "openShells": 1, "faces": 11 },
  "dxf": { "path": "cad.dxf", "version": "R12 (AC1009)", "polylines": 28 },
  "sectionDxf": [{ "section": "section-1", "path": "section-1-up_0.2.dxf", "polylines": 4 }],
  "segments": "cad-segments.ply"
}
```

- **STEP**: boxes, full cylinders and spheres are `MANIFOLD_SOLID_BREP`s. Free planes (with their
  holes) and partial cylinders are open shells in a `SHELL_BASED_SURFACE_MODEL`. Planes that are
  box faces are not exported twice. Lengths are declared as metres whatever `units` says.
- **cad.dxf** is 3D: one `POLYLINE` per plane outline and hole on a layer named after the
  primitive (`PLANE-1`), and section polylines on `SECTION-<n>-CLOUD` and `SECTION-<n>-MODEL`.
- **section-`<n>`-`<label>`.dxf** is the same section flattened to its own `u, v` plane, on layers
  `CLOUD` and `MODEL`, for direct use as a 2D drawing.

## Up axis

`frame.up` is the first of these that applies:

1. `--up` (`upMethod: "given"`).
2. The capture's `scene.up`, unchanged, when it was measured from the camera rig with confidence
   of at least 0.5. `upMethod` and `upConfidence` repeat the capture's values.
3. For any other `scene.up`, a joint fit to the fitted surfaces near it (`joint-structure`).
   Level planes and upright cylinders run along up, walls run across it, and camera roll is a
   weak hint. `upConfidence` is at most 0.9, and at most 0.4 when the surfaces leave one tilt
   free, as a single wall does. If no surface agrees, `scene.up` is used as it is.
4. With no capture, the normal of the largest plane (`largest-plane`), or +z when no plane was
   fitted (`default`).

A `result.json` with cameras and no `scene` has its `scene` estimated from them.

`up=H` is measured from the largest plane within 10 degrees of level. Without one, it is measured
from the capture's `groundHeight` when that is confident, near the cloud and measured along an up
within 10 degrees of `frame.up`, else from the 1st
percentile of the cloud's heights. With `largest-plane` it is measured from that plane.

## What gets rejected

A candidate is dropped, counted in `rejectedByReason` under its `code` and described in `reason`,
when any of these holds:

| code | meaning |
| --- | --- |
| `undersizedPatch` | in a round where nothing reached `minInliers`, the largest connected patch of this kind had at least 40% of it. Each region counts once per kind |
| `fewInliers` | fewer than `minInliers` connected inliers after refinement |
| `refinementFailed` | least-squares refinement did not converge |
| `highResidual` | RMS residual over 0.5 x the tolerance (planes) or 0.42 x (cylinders, spheres): the points spread across the whole inlier band instead of concentrating on the surface |
| `normalSpread` | local normals scatter more than 18 degrees about the surface |
| `lowContrast` | contrast under 0.6 |
| `sliver`, `curvedFacet` | plane: too narrow, or a facet of a surface that a quadric fits markedly better |
| `noOutline`, `residualLayer` | plane: no outline could be traced, or it lies on a plane already fitted |
| `shortArc`, `shallowArc`, `shortAxis` | cylinder: under 100 degrees of arc, too shallow to tell from a plane, or shorter than 3 voxels |
| `uncertainFit` | radius sigma over 2% of the radius, or axis sigma over 1.5 degrees |
| `planeExplains` | cylinder: a plane fits the same points as well |
| `lowCoverage` | sphere: under 12% coverage |

Kind `box` explains faces that formed no box. One candidate is a pair of free planes that meet
along an edge within 20 degrees of square. It gets the code of the furthest stage any corner
through that pair reached, and `inliers` and `rms` pool its faces.

| code | meaning |
| --- | --- |
| `tooFewFaces` | fewer than three planes were fitted (one entry for the model) |
| `noMeetingFaces` | no box was made and no two planes meet (one entry for the model) |
| `offSquare` | the pair is more than 6 degrees off square |
| `missingThirdFace` | no third plane is square to both, as with walls and no roof |
| `cornerGap` | the corner of the three planes lies too far from an outline |
| `concaveCorner` | the faces turn inward, as in a room |
| `faceTaken` | the third face belongs to another box |
| `boxTooThin` | one side is under 3 voxels |
| `faceAreaMismatch` | a plane covers under 30% or over 160% of its box face |

`searchStop.reason` is `exhausted` (fewer than `minInliers` points remain), `stalled` (four rounds
in a row found no patch of `minInliers` points; lowering `--min-inliers` may find more) or
`roundLimit` (the 240-round budget ran out).

On rough natural scenes this is most of what is found: expect a high `unassignedFraction` and a
long `rejected` list rather than invented geometry.

## Minimal reader

```js
const cad = await (await fetch("cad.json")).json();
for (const p of cad.primitives) {
  if (p.type === "plane" && !p.partOf) {
    const shape = new THREE.Shape(p.outline.outer.map(([a, b]) => new THREE.Vector2(a, b)));
    for (const h of p.outline.holes) shape.holes.push(new THREE.Path(h.map(([a, b]) => new THREE.Vector2(a, b))));
    const mesh = new THREE.Mesh(new THREE.ShapeGeometry(shape));
    mesh.matrixAutoUpdate = false;
    mesh.matrix.makeBasis(new THREE.Vector3(...p.u), new THREE.Vector3(...p.v), new THREE.Vector3(...p.normal)).setPosition(...p.point);
  } else if (p.type === "cylinder") {
    // CylinderGeometry(p.radius, p.radius, p.height) at p.center, its Y axis rotated onto p.axis
  } else if (p.type === "sphere") {
    // SphereGeometry(p.radius) at p.center
  } else if (p.type === "box") {
    // BoxGeometry(...p.size) at p.center, basis p.axes
  }
}
```
