import * as THREE from 'three';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { STLLoader } from 'three/addons/loaders/STLLoader.js';
import { OBJLoader } from 'three/addons/loaders/OBJLoader.js';

const TYPE_SIZE = { char: 1, uchar: 1, int8: 1, uint8: 1, short: 2, ushort: 2, int16: 2, uint16: 2, int: 4, uint: 4, int32: 4, uint32: 4, float: 4, float32: 4, double: 8, float64: 8 };
const READERS = {
  char: 'getInt8', int8: 'getInt8', uchar: 'getUint8', uint8: 'getUint8', short: 'getInt16', int16: 'getInt16', ushort: 'getUint16', uint16: 'getUint16',
  int: 'getInt32', int32: 'getInt32', uint: 'getUint32', uint32: 'getUint32', float: 'getFloat32', float32: 'getFloat32', double: 'getFloat64', float64: 'getFloat64',
};

/**
 * Binary little-endian PLY (what `sight` writes, and most scanners). Returns positions, colours (0..255), normals and
 * triangle indices when the file has faces. Handles any fixed-size vertex layout; face lists must be triangles.
 */
export function parsePLY(buffer) {
  const bytes = new Uint8Array(buffer);
  const marker = new TextEncoder().encode('end_header\n');
  let end = -1;
  outer: for (let i = 0; i < Math.min(bytes.length, 65536); i++) {
    for (let j = 0; j < marker.length; j++) if (bytes[i + j] !== marker[j]) continue outer;
    end = i + marker.length;
    break;
  }
  if (end < 0) throw new Error('PLY: no end_header');
  const header = new TextDecoder().decode(bytes.subarray(0, end)).split(/\r?\n/);
  if (!header.some((l) => l.startsWith('format binary_little_endian'))) throw new Error('PLY: only binary little-endian files are supported');
  const elements = [];
  for (const line of header) {
    const t = line.trim().split(/\s+/);
    if (t[0] === 'element') elements.push({ name: t[1], count: Number(t[2]), props: [] });
    else if (t[0] === 'property' && elements.length) {
      const el = elements[elements.length - 1];
      if (t[1] === 'list') el.props.push({ name: t[4], list: true, countType: t[2], itemType: t[3] });
      else el.props.push({ name: t[2], type: t[1] });
    }
  }
  const view = new DataView(buffer);
  let off = end;
  const out = { positions: null, colors: null, normals: null, indices: null, count: 0 };
  for (const el of elements) {
    if (el.name === 'vertex') {
      let stride = 0;
      const at = {};
      for (const p of el.props) { at[p.name] = { off: stride, type: p.type }; stride += TYPE_SIZE[p.type]; }
      const n = el.count;
      out.count = n;
      out.positions = new Float32Array(n * 3);
      const hasN = at.nx && at.ny && at.nz, hasC = at.red && at.green && at.blue;
      if (hasN) out.normals = new Float32Array(n * 3);
      if (hasC) out.colors = new Uint8Array(n * 3);
      const rd = (name, base) => view[READERS[at[name].type]](base + at[name].off, true);
      const fast = at.x.type === 'float' && at.y.type === 'float' && at.z.type === 'float';
      for (let i = 0; i < n; i++) {
        const b = off + i * stride;
        if (fast) {
          out.positions[i * 3] = view.getFloat32(b + at.x.off, true);
          out.positions[i * 3 + 1] = view.getFloat32(b + at.y.off, true);
          out.positions[i * 3 + 2] = view.getFloat32(b + at.z.off, true);
        } else {
          out.positions[i * 3] = rd('x', b); out.positions[i * 3 + 1] = rd('y', b); out.positions[i * 3 + 2] = rd('z', b);
        }
        if (hasN) { out.normals[i * 3] = rd('nx', b); out.normals[i * 3 + 1] = rd('ny', b); out.normals[i * 3 + 2] = rd('nz', b); }
        if (hasC) { out.colors[i * 3] = bytes[b + at.red.off]; out.colors[i * 3 + 1] = bytes[b + at.green.off]; out.colors[i * 3 + 2] = bytes[b + at.blue.off]; }
      }
      off += n * stride;
    } else if (el.name === 'face' && el.props[0]?.list) {
      const p = el.props[0], cs = TYPE_SIZE[p.countType], is = TYPE_SIZE[p.itemType], read = READERS[p.itemType];
      const idx = new Uint32Array(el.count * 3);
      let k = 0;
      for (let i = 0; i < el.count; i++) {
        const c = view[READERS[p.countType]](off, true);
        off += cs;
        if (c === 3) { idx[k++] = view[read](off, true); idx[k++] = view[read](off + is, true); idx[k++] = view[read](off + 2 * is, true); }
        off += c * is;
      }
      out.indices = k === idx.length ? idx : idx.subarray(0, k);
    } else {
      let stride = 0;
      for (const p of el.props) { if (p.list) throw new Error(`PLY: cannot skip list element "${el.name}"`); stride += TYPE_SIZE[p.type]; }
      off += el.count * stride;
    }
  }
  if (!out.positions) throw new Error('PLY: no vertex element');
  return out;
}

export function cloudObject(ply, material) {
  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.BufferAttribute(ply.positions, 3));
  const colors = ply.colors || new Uint8Array(ply.count * 3).fill(200);
  geo.setAttribute('color', new THREE.BufferAttribute(colors, 3, true));
  const points = new THREE.Points(geo, material);
  points.frustumCulled = false;
  return points;
}

export function meshObjectFromPLY(ply) {
  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.BufferAttribute(ply.positions, 3));
  if (ply.colors) {
    const c = new Float32Array(ply.colors.length);
    for (let i = 0; i < c.length; i++) c[i] = Math.pow(ply.colors[i] / 255, 2.2);
    geo.setAttribute('color', new THREE.BufferAttribute(c, 3));
  }
  geo.setIndex(new THREE.BufferAttribute(ply.indices, 1));
  if (ply.normals && ply.normals.some((v) => v !== 0)) geo.setAttribute('normal', new THREE.BufferAttribute(ply.normals, 3)); else geo.computeVertexNormals();
  return new THREE.Mesh(geo, scanMeshMaterial(!!ply.colors));
}

export function scanMeshMaterial(vertexColors) {
  return new THREE.MeshStandardMaterial({ color: vertexColors ? 0xffffff : 0xb9c2cc, vertexColors, roughness: 0.9, metalness: 0, side: THREE.DoubleSide });
}

export function robustBounds(positions, stride = 1) {
  const n = positions.length / 3, step = Math.max(1, Math.floor(n / 200000)) * stride;
  const xs = [], ys = [], zs = [];
  for (let i = 0; i < n; i += step) { xs.push(positions[i * 3]); ys.push(positions[i * 3 + 1]); zs.push(positions[i * 3 + 2]); }
  const q = (a, p) => { a.sort((x, y) => x - y); return a[Math.min(a.length - 1, Math.max(0, Math.floor(p * a.length)))]; };
  return new THREE.Box3(new THREE.Vector3(q(xs, 0.01), q(ys, 0.01), q(zs, 0.01)), new THREE.Vector3(q(xs, 0.99), q(ys, 0.99), q(zs, 0.99)));
}

export async function loadGLB(buffer) {
  const gltf = await new GLTFLoader().parseAsync(buffer, '');
  gltf.scene.traverse((o) => {
    if (!o.isMesh) return;
    const vc = !!o.geometry.getAttribute('color');
    if (!o.material.map) o.material = scanMeshMaterial(vc);
    if (!o.geometry.getAttribute('normal')) o.geometry.computeVertexNormals();
  });
  return gltf.scene;
}

export function loadSTL(buffer) {
  const geo = new STLLoader().parse(buffer);
  geo.computeVertexNormals();
  return new THREE.Mesh(geo, scanMeshMaterial(false));
}

export function loadOBJ(text) {
  const group = new OBJLoader().parse(text);
  group.traverse((o) => { if (o.isMesh) o.material = scanMeshMaterial(!!o.geometry.getAttribute('color')); });
  return group;
}

/** Binary STL from any set of meshes, in world coordinates. */
export function exportSTL(objects) {
  const tris = [];
  const a = new THREE.Vector3(), b = new THREE.Vector3(), c = new THREE.Vector3(), n = new THREE.Vector3();
  for (const root of objects) {
    root.updateMatrixWorld(true);
    root.traverse((o) => {
      if (!o.isMesh) return;
      const pos = o.geometry.getAttribute('position'), idx = o.geometry.index;
      const count = idx ? idx.count : pos.count;
      for (let i = 0; i < count; i += 3) {
        const ia = idx ? idx.getX(i) : i, ib = idx ? idx.getX(i + 1) : i + 1, ic = idx ? idx.getX(i + 2) : i + 2;
        a.fromBufferAttribute(pos, ia).applyMatrix4(o.matrixWorld);
        b.fromBufferAttribute(pos, ib).applyMatrix4(o.matrixWorld);
        c.fromBufferAttribute(pos, ic).applyMatrix4(o.matrixWorld);
        n.subVectors(b, a).cross(new THREE.Vector3().subVectors(c, a)).normalize();
        tris.push(n.x, n.y, n.z, a.x, a.y, a.z, b.x, b.y, b.z, c.x, c.y, c.z);
      }
    });
  }
  const count = tris.length / 12, buf = new ArrayBuffer(84 + count * 50), view = new DataView(buf);
  view.setUint32(80, count, true);
  for (let t = 0; t < count; t++) for (let k = 0; k < 12; k++) view.setFloat32(84 + t * 50 + k * 4, tris[t * 12 + k], true);
  return new Blob([buf], { type: 'model/stl' });
}
