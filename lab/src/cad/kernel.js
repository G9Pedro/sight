// B-rep CAD kernel: OpenCascade (WASM) through replicad. Loaded on first use (22 MB), then cached.
// A body is described by a JSON "recipe" tree; this file turns recipes into solids, meshes, and STEP/STL.
import * as THREE from 'three';

let ready = null;
let R = null; // replicad module
const imported = new Map(); // ref -> shape, for STEP imports that have no recipe of their own

export function loadKernel() {
  ready ??= (async () => {
    const [{ default: opencascade }, { default: wasmUrl }, replicad] = await Promise.all([
      import('replicad-opencascadejs'),
      import('replicad-opencascadejs/wasm?url'),
      import('replicad'),
    ]);
    const OC = await opencascade({ locateFile: () => wasmUrl });
    replicad.setOC(OC);
    R = replicad;
    return replicad;
  })();
  return ready;
}

/** Recipe node types: defaults and which numeric parameters the inspector exposes. */
export const TYPES = {
  box: { label: 'Box', params: { x: 4, y: 4, z: 4 } },
  cylinder: { label: 'Cylinder', params: { r: 2, h: 6 } },
  sphere: { label: 'Sphere', params: { r: 3 } },
  extrude: { label: 'Extrude', params: { height: 3 } },
  revolve: { label: 'Revolve', params: { angle: 360 } },
  fuse: { label: 'Union', params: {} },
  cut: { label: 'Cut', params: {} },
  intersect: { label: 'Intersect', params: {} },
  fillet: { label: 'Fillet', params: { radius: 0.3 } },
  chamfer: { label: 'Chamfer', params: { distance: 0.3 } },
  imported: { label: 'Imported solid', params: {} },
};

export function recipe(type, extra = {}) {
  return { type, params: { ...TYPES[type].params, ...(extra.params || {}) }, ...extra, place: extra.place || { p: [0, 0, 0], r: [0, 0, 0] } };
}

export function placeMatrix(place) {
  const m = new THREE.Matrix4();
  if (!place) return m;
  const e = new THREE.Euler(...place.r.map(THREE.MathUtils.degToRad), 'XYZ');
  return m.compose(new THREE.Vector3(...place.p), new THREE.Quaternion().setFromEuler(e), new THREE.Vector3(1, 1, 1));
}

export function matrixToPlace(m) {
  const p = new THREE.Vector3(), q = new THREE.Quaternion(), s = new THREE.Vector3();
  m.decompose(p, q, s);
  const e = new THREE.Euler().setFromQuaternion(q, 'XYZ');
  const round = (v) => Number(v.toFixed(6));
  return { p: p.toArray().map(round), r: [e.x, e.y, e.z].map((v) => round(THREE.MathUtils.radToDeg(v))) };
}

function profileDrawing(profile) {
  if (profile.kind === 'rect') return R.drawRectangle(Math.max(profile.w, 1e-6), Math.max(profile.h, 1e-6)).translate(profile.cx, profile.cy);
  if (profile.kind === 'circle') return R.drawCircle(Math.max(profile.r, 1e-6)).translate(profile.cx, profile.cy);
  if (profile.kind === 'poly') {
    const pen = R.draw(profile.pts[0]);
    for (let i = 1; i < profile.pts.length; i++) pen.lineTo(profile.pts[i]);
    return pen.close();
  }
  throw new Error(`unknown profile "${profile.kind}"`);
}

function placed(shape, place) {
  if (!place) return shape;
  const [rx, ry, rz] = place.r;
  let s = shape;
  // THREE 'XYZ' Euler = rotate about world Z, then Y, then X
  if (rz) s = s.rotate(rz, [0, 0, 0], [0, 0, 1]);
  if (ry) s = s.rotate(ry, [0, 0, 0], [0, 1, 0]);
  if (rx) s = s.rotate(rx, [0, 0, 0], [1, 0, 0]);
  if (place.p.some((v) => v)) s = s.translate(place.p);
  return s;
}

/** Evaluate a recipe tree to a solid. Throws with a readable message when the geometry is impossible. */
export function evaluate(node) {
  const p = node.params || {};
  let s;
  switch (node.type) {
    case 'box': s = R.makeBaseBox(p.x, p.y, p.z); break;
    case 'cylinder': s = R.makeCylinder(p.r, p.h); break;
    case 'sphere': s = R.makeSphere(p.r); break;
    case 'extrude': {
      const pl = node.plane || { origin: [0, 0, 0], x: [1, 0, 0], normal: [0, 0, 1] };
      const sketch = profileDrawing(node.profile).sketchOnPlane(new R.Plane(pl.origin, pl.x, pl.normal));
      s = sketch.extrude(p.height || 1e-3);
      break;
    }
    case 'revolve': {
      // profile is drawn as (radius, height) and spun about Z
      s = profileDrawing(node.profile).sketchOnPlane('XZ').revolve([0, 0, 1], { angle: p.angle });
      break;
    }
    case 'fuse': case 'cut': case 'intersect': {
      const a = evaluate(node.inputs[0]), b = evaluate(node.inputs[1]);
      s = a[node.type](b);
      break;
    }
    case 'fillet': s = evaluate(node.inputs[0]).fillet(p.radius); break;
    case 'chamfer': s = evaluate(node.inputs[0]).chamfer(p.distance); break;
    case 'imported': {
      const src = imported.get(node.ref);
      if (!src) throw new Error('imported solid is no longer in memory');
      s = src.clone();
      break;
    }
    default: throw new Error(`unknown recipe type "${node.type}"`);
  }
  return placed(s, node.place);
}

/** Recipe -> { shape, geometry, edges, props }. */
export async function build(node) {
  await loadKernel();
  let shape;
  try {
    shape = evaluate(node);
  } catch (err) {
    throw new Error(describe(err));
  }
  const bb = shape.boundingBox.bounds;
  const size = Math.hypot(bb[1][0] - bb[0][0], bb[1][1] - bb[0][1], bb[1][2] - bb[0][2]) || 1;
  const m = shape.mesh({ tolerance: size * 0.0008, angularTolerance: 0.25 });
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute('position', new THREE.Float32BufferAttribute(m.vertices, 3));
  geometry.setAttribute('normal', new THREE.Float32BufferAttribute(m.normals, 3));
  geometry.setIndex(m.triangles);
  geometry.userData.faceGroups = m.faceGroups;
  const e = shape.meshEdges({ tolerance: size * 0.0008, angularTolerance: 0.25 });
  const edges = new THREE.BufferGeometry();
  edges.setAttribute('position', new THREE.Float32BufferAttribute(e.lines, 3));
  let volume = null, area = null;
  try { volume = R.measureVolume(shape); area = R.measureArea(shape); } catch { /* shells and compounds may not measure */ }
  return { shape, geometry, edges, props: { volume, area, min: bb[0], max: bb[1], faces: m.faceGroups.length } };
}

function describe(err) {
  if (typeof err === 'number') return 'the kernel rejected this operation (try a smaller radius, or shapes that overlap)';
  return err?.message || String(err);
}

export async function importSTEP(blob) {
  await loadKernel();
  const shape = await R.importSTEP(blob);
  const ref = `imp${imported.size + 1}-${Date.now().toString(36)}`;
  imported.set(ref, shape);
  return recipe('imported', { ref });
}

/** One STEP file holding every given solid. */
export async function exportSTEP(shapes) {
  await loadKernel();
  if (shapes.length === 1) return shapes[0].blobSTEP();
  return R.makeCompound(shapes.map((s) => s.clone())).blobSTEP();
}

export function label(node) {
  return TYPES[node.type]?.label || node.type;
}
