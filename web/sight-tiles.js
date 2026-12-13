// sight-tiles.js: streaming level-of-detail renderer for `sight tile` point-cloud tile sets.
//
//   import { SightTiles } from './sight-tiles.js';
//   const tiles = new SightTiles('https://host/scene/tiles/tileset.json', { pointBudget: 4_000_000 });
//   scene.add(tiles);
//   function frame() { tiles.update(camera, renderer); renderer.render(scene, camera); }
//
// One ES module, three.js (r180 or later) is the only dependency. The format is docs/tiles.md.
//
// How it works. The tile set is an additive octree: every node holds an evenly spread sample of
// its cube and its children hold the rest, so drawing a node and any of its descendants together
// is always right, and refining only ever adds points. update() walks the hierarchy each frame in
// order of projected point spacing, culls against the frustum and stops at the point budget. Nodes
// it wants and does not have are fetched with HTTP Range requests (neighbouring nodes share one
// request) and decoded in Web Workers; nothing waits for them: whatever is loaded is drawn.

import * as THREE from 'three';

const UNLOADED = 0;
const LOADING = 1;
const LOADED = 2;
const FAILED = 3;

// ---------------------------------------------------------------------------------------------
// Worker: fetch a byte range holding one or more nodes, decode each into typed arrays.
// Kept free of closures: its source text is what the worker runs.
// ---------------------------------------------------------------------------------------------
function workerMain() {
  const littleEndian = new Uint8Array(new Uint16Array([1]).buffer)[0] === 1;

  function decode(buf, base, node, normals) {
    const n = node.count;
    const o = node.offset - base;
    let q;
    if (littleEndian) {
      q = new Uint16Array(buf.slice(o, o + n * 6));
    } else {
      q = new Uint16Array(n * 3);
      const dv = new DataView(buf, o, n * 6);
      for (let i = 0; i < n * 3; i++) q[i] = dv.getUint16(i * 2, true);
    }
    const rgb = new Uint8Array(buf, o + n * 6, n * 3);
    const oct = normals ? new Uint8Array(buf, o + n * 9, n * 2) : null;
    // Order the points by octant of the node's cube, so the renderer can size each octant's
    // points by how far that octant has been refined. 32768 is the cube's middle step.
    const start = new Uint32Array(9);
    const which = new Uint8Array(n);
    for (let i = 0; i < n; i++) {
      const c = (q[i * 3] >= 32768 ? 1 : 0) | (q[i * 3 + 1] >= 32768 ? 2 : 0) | (q[i * 3 + 2] >= 32768 ? 4 : 0);
      which[i] = c;
      start[c + 1]++;
    }
    for (let c = 0; c < 8; c++) start[c + 1] += start[c];
    const fill = start.slice(0, 8);
    const position = new Float32Array(n * 3);
    const color = new Uint8Array(n * 3);
    const normal = normals ? new Int8Array(n * 3) : null;
    const k = node.size / 65535;
    const [mx, my, mz] = node.min;
    for (let i = 0; i < n; i++) {
      const j = fill[which[i]]++;
      position[j * 3] = mx + q[i * 3] * k;
      position[j * 3 + 1] = my + q[i * 3 + 1] * k;
      position[j * 3 + 2] = mz + q[i * 3 + 2] * k;
      color[j * 3] = rgb[i * 3];
      color[j * 3 + 1] = rgb[i * 3 + 1];
      color[j * 3 + 2] = rgb[i * 3 + 2];
      if (normal) {
        const a = oct[i * 2];
        const b = oct[i * 2 + 1];
        if (a !== 0 || b !== 0) {
          let x = (a - 128) / 127;
          let y = (b - 128) / 127;
          const z = 1 - Math.abs(x) - Math.abs(y);
          const t = Math.max(-z, 0);
          x += x >= 0 ? -t : t;
          y += y >= 0 ? -t : t;
          const s = 127 / Math.hypot(x, y, z);
          normal[j * 3] = Math.round(x * s);
          normal[j * 3 + 1] = Math.round(y * s);
          normal[j * 3 + 2] = Math.round(z * s);
        }
      }
    }
    return { index: node.index, position, color, normal, octants: start };
  }

  self.onmessage = async (e) => {
    const job = e.data;
    try {
      const init = Object.assign({}, job.fetchOptions || {});
      init.headers = Object.assign({}, init.headers || {}, { Range: 'bytes=' + job.start + '-' + (job.end - 1) });
      const res = await fetch(job.url, init);
      if (!res.ok) throw new Error('HTTP ' + res.status + ' for ' + job.url);
      let buf = await res.arrayBuffer();
      let ranged = true;
      if (res.status !== 206) {
        // The server ignored Range and sent the whole file. It works, slowly.
        ranged = false;
        if (buf.byteLength < job.end) throw new Error('short response for ' + job.url);
        buf = buf.slice(job.start, job.end);
      } else if (buf.byteLength !== job.end - job.start) {
        throw new Error('range length mismatch for ' + job.url);
      }
      const nodes = job.nodes.map((node) => decode(buf, job.start, node, job.normals));
      const transfer = [];
      for (const n of nodes) {
        transfer.push(n.position.buffer, n.color.buffer, n.octants.buffer);
        if (n.normal) transfer.push(n.normal.buffer);
      }
      self.postMessage({ id: job.id, nodes, bytes: job.end - job.start, ranged }, transfer);
    } catch (err) {
      self.postMessage({ id: job.id, error: String((err && err.message) || err) });
    }
  };
}

// ---------------------------------------------------------------------------------------------
// Default material: round points sized in world units, so they cover their node's spacing.
// ---------------------------------------------------------------------------------------------
const DEFAULT_VERTEX = /* glsl */ `
  attribute vec3 color;
  uniform float uSpacing;    // diameter of a point in world units, set per node (and per octant)
  uniform float uViewport;   // drawing-buffer height in pixels
  uniform float uMinSize;
  uniform float uMaxSize;
  varying vec3 vColor;
  vec3 toLinear(vec3 c) {
    return mix(c / 12.92, pow((c + 0.055) / 1.055, vec3(2.4)), step(0.04045, c));
  }
  void main() {
    vec4 mv = modelViewMatrix * vec4(position, 1.0);
    gl_Position = projectionMatrix * mv;
    bool perspective = projectionMatrix[2][3] == -1.0;
    float px = uSpacing * 0.5 * uViewport * projectionMatrix[1][1] / (perspective ? max(-mv.z, 1e-6) : 1.0);
    gl_PointSize = clamp(px, uMinSize, uMaxSize);
    vColor = toLinear(color);
  }
`;
const DEFAULT_FRAGMENT = /* glsl */ `
  varying vec3 vColor;
  void main() {
    vec2 d = gl_PointCoord - 0.5;
    if (dot(d, d) > 0.25) discard;
    gl_FragColor = vec4(vColor, 1.0);
    #include <colorspace_fragment>
  }
`;

/** The material used when no `material` factory is given. Colours are sRGB bytes in `color`. */
export function createDefaultMaterial() {
  return new THREE.ShaderMaterial({
    uniforms: { uSpacing: { value: 1 }, uViewport: { value: 1000 }, uMinSize: { value: 1.5 }, uMaxSize: { value: 64 } },
    vertexShader: DEFAULT_VERTEX,
    fragmentShader: DEFAULT_FRAGMENT,
  });
}

const _m = new THREE.Matrix4();
const _inv = new THREE.Matrix4();
const _frustum = new THREE.Frustum();
const _box = new THREE.Box3();
const _v = new THREE.Vector3();
const _v2 = new THREE.Vector2();
const _ray = new THREE.Ray();
const noRaycast = () => {};

/**
 * A streamed point cloud. Add it to a scene and call `update(camera, renderer)` once per frame
 * before rendering.
 *
 * Options (all optional; the ones marked * are also live properties):
 *   pointBudget*            most points drawn in a frame (default 4,000,000)
 *   targetPixelSpacing*     refine until neighbouring points are this many pixels apart (default 1.5)
 *   pointSizeScale*         point diameter as a multiple of the local point spacing (default 1.6)
 *   memoryBudgetBytes*      cap on decoded node data kept in memory; least recently used nodes go first (default 1.5 GB)
 *   maxConcurrentRequests*  HTTP requests in flight (default 6)
 *   maxRequestBytes*        neighbouring nodes are fetched together up to this size (default 2 MB)
 *   workers                 decode workers (default 3, or fewer on small machines)
 *   normals                 give nodes a `normal` attribute if the tile set has normals (default false)
 *   fetchOptions            passed to fetch() for every request (credentials, headers, mode)
 *   material                (tiles) => THREE.Material, called once: the material every node is drawn with.
 *                           It gets `position` (float32 x3) and `color` (uint8 x3, normalised, sRGB) attributes.
 *   sparseSizeLimit         points with nothing finer below them (sparse patches, strays) are drawn no larger
 *                           than this many times the cloud's usual spacing (default 4; Infinity to disable)
 *   spacingUniform          name of the float uniform that receives the point diameter in world units
 *                           before each draw (default 'uSpacing'). A material without it is drawn as it is.
 *   onNodeRender            (material, diameterWorld, nodeIndex) => void, called before each draw instead
 *                           of setting `spacingUniform`: for materials that take the size some other way.
 *
 * Events: 'ready' (hierarchy loaded), 'nodeloaded' ({ node }), 'error' ({ error }).
 */
export class SightTiles extends THREE.Object3D {
  constructor(url, options = {}) {
    super();
    this.isSightTiles = true;
    this.type = 'SightTiles';
    this.url = new URL(url, globalThis.location ? globalThis.location.href : undefined).href;

    this.pointBudget = options.pointBudget ?? 4_000_000;
    this.targetPixelSpacing = options.targetPixelSpacing ?? 1.5;
    this.pointSizeScale = options.pointSizeScale ?? 1.6;
    this.memoryBudgetBytes = options.memoryBudgetBytes ?? 1536 * 1024 * 1024;
    this.maxConcurrentRequests = options.maxConcurrentRequests ?? 6;
    this.maxRequestBytes = options.maxRequestBytes ?? 2 * 1024 * 1024;
    this.spacingUniform = options.spacingUniform ?? 'uSpacing';
    this.sparseSizeLimit = options.sparseSizeLimit ?? 4;
    this.onNodeRender = options.onNodeRender ?? null;
    this._wantNormals = options.normals ?? false;
    this._fetchOptions = options.fetchOptions ?? null;
    this._materialFactory = options.material ?? null;
    this._ownsMaterial = !options.material;
    this._workerCount = options.workers ?? Math.max(1, Math.min(3, (globalThis.navigator?.hardwareConcurrency ?? 4) - 1));

    /** Tight bounding box of every point, in this object's local space. Valid once ready. */
    this.bounds = new THREE.Box3();
    /** The tile set's JSON, once ready. `scene` holds the engine's viewer hints, if it wrote any. */
    this.tileset = null;
    this.scene = null;
    this.material = null;
    this.isReady = false;

    this.stats = {
      nodes: 0, // in the tile set
      points: 0, // in the tile set
      visibleNodes: 0,
      visiblePoints: 0,
      wantedNodes: 0, // nodes this view needs that are not loaded yet
      loadedNodes: 0,
      loadedPoints: 0,
      loadedBytes: 0, // decoded node data held in memory (CPU side; the GPU holds the same again)
      downloadedBytes: 0,
      pendingRequests: 0,
      maxLevel: 0, // deepest level drawn
      updateMs: 0, // time update() took
      settled: false, // everything this view wants is loaded
    };

    this._frame = 0;
    this._disposed = false;
    this._workers = [];
    this._jobs = new Map();
    this._jobId = 0;
    this._inflight = 0;
    this._wanted = [];
    this._visible = [];
    this._heap = { ids: new Int32Array(1024), n: 0 };
    this._warnedRange = false;
    this._viewScale = 1;
    this._sizeScale = 1;

    /** Resolves to this object when the hierarchy is loaded; rejects if it cannot be. */
    this.ready = this._load();
    this.ready.catch((error) => this.dispatchEvent({ type: 'error', error }));
  }

  async _load() {
    const res = await fetch(this.url, this._fetchOptions ?? undefined);
    if (!res.ok) throw new Error(`sight-tiles: HTTP ${res.status} for ${this.url}`);
    const ts = await res.json();
    if (ts.format !== 'sight-tiles' || ts.version !== 1) throw new Error('sight-tiles: not a sight-tiles version 1 tile set');
    if (this._disposed) return this;
    this.tileset = ts;
    this.scene = ts.scene ?? null;
    this.bounds.min.fromArray(ts.bounds.min);
    this.bounds.max.fromArray(ts.bounds.max);

    const n = ts.nodes.count;
    const h = (this._h = {
      n,
      childMask: Uint8Array.from(ts.nodes.childMask),
      count: Uint32Array.from(ts.nodes.points),
      file: Uint16Array.from(ts.nodes.file),
      offset: Float64Array.from(ts.nodes.offset),
      spacing: Float32Array.from(ts.nodes.spacing),
      level: new Uint8Array(n),
      firstChild: new Uint32Array(n),
      parent: new Int32Array(n).fill(-1),
      octant: new Uint8Array(n),
      min: new Float64Array(n * 3),
      size: new Float64Array(n),
      filePos: new Uint32Array(n),
      fileOrder: null,
      state: new Uint8Array(n),
      retries: new Uint8Array(n),
      retryAt: new Float64Array(n),
      used: new Uint32Array(n), // frame a node was last wanted or drawn
      wanted: new Uint32Array(n), // frame a node was last asked for
      drawn: new Uint32Array(n), // frame a node was last drawn
      priority: new Float32Array(n),
      drawSpacing: new Float32Array(n),
      objects: new Array(n).fill(null),
    });
    h.min.set(ts.cube.min, 0);
    h.size[0] = ts.cube.size;
    let next = 1;
    for (let i = 0; i < n; i++) {
      h.firstChild[i] = next;
      const half = h.size[i] / 2;
      for (let c = 0; c < 8; c++) {
        if (!(h.childMask[i] & (1 << c))) continue;
        if (next >= n) throw new Error('sight-tiles: hierarchy is inconsistent');
        h.level[next] = h.level[i] + 1;
        h.parent[next] = i;
        h.octant[next] = c;
        h.size[next] = half;
        h.min[next * 3] = h.min[i * 3] + (c & 1 ? half : 0);
        h.min[next * 3 + 1] = h.min[i * 3 + 1] + (c & 2 ? half : 0);
        h.min[next * 3 + 2] = h.min[i * 3 + 2] + (c & 4 ? half : 0);
        next++;
      }
    }
    if (next !== n) throw new Error('sight-tiles: hierarchy is inconsistent');
    h.fileOrder = Uint32Array.from({ length: n }, (_, i) => i).sort((a, b) => h.file[a] - h.file[b] || h.offset[a] - h.offset[b]);
    for (let p = 0; p < n; p++) h.filePos[h.fileOrder[p]] = p;
    // the cloud's usual point spacing: the median over its points of the spacing of the leaf they are in
    const leaves = [];
    for (let i = 0; i < n; i++) if (h.childMask[i] === 0 && h.count[i] > 0) leaves.push(i);
    leaves.sort((a, b) => h.spacing[a] - h.spacing[b]);
    let half = 0;
    for (const i of leaves) half += h.count[i];
    half /= 2;
    this._baseSpacing = ts.spacing[ts.spacing.length - 1];
    for (const i of leaves) {
      half -= h.count[i];
      if (half <= 0) { this._baseSpacing = h.spacing[i]; break; }
    }
    this._bpp = ts.encoding.bytesPerPoint;
    this._hasNormals = ts.encoding.normal === 'oct16' && this._wantNormals;
    this._fileUrls = ts.files.map((f) => new URL(f.name, this.url).href);
    this.stats.nodes = n;
    this.stats.points = ts.points;

    this.material = this._materialFactory ? this._materialFactory(this) : createDefaultMaterial();
    this._materials = new Array(8).fill(this.material);

    const source = `(${workerMain.toString()})()`;
    this._workerUrl = URL.createObjectURL(new Blob([source], { type: 'text/javascript' }));
    for (let i = 0; i < this._workerCount; i++) {
      const w = new Worker(this._workerUrl);
      w.onmessage = (e) => this._onWorkerMessage(e.data);
      w.busy = 0;
      this._workers.push(w);
    }
    this.isReady = true;
    this.dispatchEvent({ type: 'ready' });
    return this;
  }

  // -------------------------------------------------------------------------------------------
  // Per-frame selection
  // -------------------------------------------------------------------------------------------

  /** Choose what to draw for this camera and ask for what is missing. Call once per frame. */
  update(camera, renderer) {
    if (!this.isReady || this._disposed) return;
    const t0 = performance.now();
    const h = this._h;
    const frame = ++this._frame;
    const stats = this.stats;

    this.updateWorldMatrix(true, false);
    camera.updateMatrixWorld();
    _m.multiplyMatrices(camera.projectionMatrix, camera.matrixWorldInverse).multiply(this.matrixWorld);
    _frustum.setFromProjectionMatrix(_m, camera.coordinateSystem ?? THREE.WebGLCoordinateSystem);
    _inv.copy(this.matrixWorld).invert();
    const eye = _v.setFromMatrixPosition(camera.matrixWorld).applyMatrix4(_inv);
    const [ex, ey, ez] = [eye.x, eye.y, eye.z];
    const scale = this.matrixWorld.getMaxScaleOnAxis();
    const height = renderer.getDrawingBufferSize(_v2).y;
    // pixels covered by a unit length at unit distance (perspective) or anywhere (orthographic)
    const pxPerUnit = 0.5 * height * camera.projectionMatrix.elements[5];
    const ortho = camera.isOrthographicCamera === true;
    this._viewScale = scale;
    this._sizeScale = this.pointSizeScale * scale;
    const u = this.material.uniforms;
    if (u && u.uViewport) u.uViewport.value = height;

    const bmin = this.bounds.min;
    const bmax = this.bounds.max;
    const levelSpacing = this.tileset.spacing;
    const target = this.targetPixelSpacing;
    const budget = this.pointBudget;

    // hide last frame's nodes; the ones still chosen are shown again below
    for (const i of this._visible) h.objects[i].points.visible = false;
    const visible = (this._visible = []);
    const wanted = (this._wanted = []);
    let planned = 0;
    let visiblePoints = 0;
    let maxLevel = 0;

    const heap = this._heap;
    heap.n = 0;
    h.priority[0] = Infinity;
    this._push(0);
    while (heap.n > 0) {
      const i = this._pop();
      const count = h.count[i];
      if (planned + count > budget && planned > 0) break;
      planned += count;
      h.used[i] = frame;
      if (h.state[i] === LOADED) {
        if (count > 0) {
          visible.push(i);
          h.drawn[i] = frame;
          visiblePoints += count;
          if (h.level[i] > maxLevel) maxLevel = h.level[i];
        }
      } else if (h.state[i] === UNLOADED) {
        h.wanted[i] = frame;
        wanted.push(i);
      }
      const mask = h.childMask[i];
      if (mask === 0) continue;
      const parentSpacing = levelSpacing[h.level[i]];
      let c = h.firstChild[i];
      for (let o = 0; o < 8; o++) {
        if (!(mask & (1 << o))) continue;
        const k = c++;
        const s = h.size[k];
        const x0 = Math.max(h.min[k * 3], bmin.x), x1 = Math.min(h.min[k * 3] + s, bmax.x);
        const y0 = Math.max(h.min[k * 3 + 1], bmin.y), y1 = Math.min(h.min[k * 3 + 1] + s, bmax.y);
        const z0 = Math.max(h.min[k * 3 + 2], bmin.z), z1 = Math.min(h.min[k * 3 + 2] + s, bmax.z);
        _box.min.set(x0, y0, z0);
        _box.max.set(x1, y1, z1);
        if (!_frustum.intersectsBox(_box)) continue;
        // spacing of what is already drawn here (the parent's sample), in pixels at the child's nearest point
        let px;
        if (ortho) {
          px = parentSpacing * scale * pxPerUnit;
        } else {
          const dx = Math.max(x0 - ex, 0, ex - x1), dy = Math.max(y0 - ey, 0, ey - y1), dz = Math.max(z0 - ez, 0, ez - z1);
          const d = Math.sqrt(dx * dx + dy * dy + dz * dz);
          px = d > 1e-9 ? (parentSpacing * pxPerUnit) / d : Infinity;
        }
        if (px < target) continue;
        h.priority[k] = px;
        this._push(k);
      }
    }

    // Point size. Where a node is the finest thing drawn, its own points cover the surface at its
    // spacing, so they are drawn that big. Where a child is drawn too, the child's points do the
    // covering and the node's would only smear over them, so they shrink to the finest spacing
    // drawn below that octant. Where no child exists the points are all there is (a sparse patch or
    // stray points), and they are held to a few times the cloud's usual spacing rather than blown up
    // to the node's. Children come after parents in the hierarchy, so walk it backwards.
    const sparse = this._baseSpacing * this.sparseSizeLimit;
    visible.sort((a, b) => b - a);
    for (const i of visible) {
      const obj = h.objects[i];
      const mask = h.childMask[i];
      const own = mask === 0 ? Math.min(h.spacing[i], sparse) : h.spacing[i];
      const sizes = obj.sizes;
      let finest = own;
      let c = h.firstChild[i];
      for (let o = 0; o < 8; o++) {
        let s = own;
        if (mask & (1 << o)) {
          const k = c++;
          if (h.drawn[k] === frame) s = Math.min(own, h.drawSpacing[k]);
        } else if (mask !== 0) {
          s = Math.min(own, sparse);
        }
        sizes[o] = s;
        if (s < finest) finest = s;
      }
      h.drawSpacing[i] = finest;
      // one draw per run of octants that share a size
      const groups = obj.geometry.groups;
      let g = 0;
      for (let o = 0; o < 8; ) {
        let e = o + 1;
        while (e < 8 && sizes[e] === sizes[o]) e++;
        const start = obj.octants[o];
        const len = obj.octants[e] - start;
        if (len > 0) {
          const group = groups[g] ?? (groups[g] = { start: 0, count: 0, materialIndex: 0 });
          group.start = start;
          group.count = len;
          group.materialIndex = o;
          g++;
        }
        o = e;
      }
      groups.length = g;
      obj.points.visible = true;
    }

    stats.visibleNodes = visible.length;
    stats.visiblePoints = visiblePoints;
    stats.wantedNodes = wanted.length;
    stats.maxLevel = maxLevel;
    this._pump();
    stats.settled = wanted.length === 0 && this._inflight === 0;
    if (stats.loadedBytes > this.memoryBudgetBytes) this._evict();
    stats.updateMs = performance.now() - t0;
  }

  _push(id) {
    const heap = this._heap;
    if (heap.n === heap.ids.length) {
      const bigger = new Int32Array(heap.ids.length * 2);
      bigger.set(heap.ids);
      heap.ids = bigger;
    }
    const ids = heap.ids;
    const pr = this._h.priority;
    let i = heap.n++;
    while (i > 0) {
      const p = (i - 1) >> 1;
      if (pr[ids[p]] >= pr[id]) break;
      ids[i] = ids[p];
      i = p;
    }
    ids[i] = id;
  }

  _pop() {
    const heap = this._heap;
    const ids = heap.ids;
    const pr = this._h.priority;
    const top = ids[0];
    const last = ids[--heap.n];
    let i = 0;
    for (;;) {
      let c = 2 * i + 1;
      if (c >= heap.n) break;
      if (c + 1 < heap.n && pr[ids[c + 1]] > pr[ids[c]]) c++;
      if (pr[last] >= pr[ids[c]]) break;
      ids[i] = ids[c];
      i = c;
    }
    ids[i] = last;
    return top;
  }

  // -------------------------------------------------------------------------------------------
  // Loading
  // -------------------------------------------------------------------------------------------

  _pump() {
    const h = this._h;
    const frame = this._frame;
    const now = performance.now();
    const wanted = this._wanted; // already in priority order: the walk pops highest first
    let at = 0;
    while (this._inflight < this.maxConcurrentRequests && at < wanted.length) {
      const i = wanted[at++];
      if (h.state[i] !== UNLOADED || h.retryAt[i] > now) continue;
      // grow the request over neighbours in the file that this view also wants
      const file = h.file[i];
      let lo = h.filePos[i];
      let hi = lo;
      let bytes = h.count[i] * this._bpp;
      const takes = (p) => {
        if (p < 0 || p >= h.n) return false;
        const k = h.fileOrder[p];
        return h.file[k] === file && h.state[k] === UNLOADED && h.wanted[k] === frame && h.retryAt[k] <= now && bytes + h.count[k] * this._bpp <= this.maxRequestBytes;
      };
      for (;;) {
        let grew = false;
        if (takes(hi + 1)) {
          bytes += h.count[h.fileOrder[++hi]] * this._bpp;
          grew = true;
        }
        if (takes(lo - 1)) {
          bytes += h.count[h.fileOrder[--lo]] * this._bpp;
          grew = true;
        }
        if (!grew) break;
      }
      const nodes = [];
      for (let p = lo; p <= hi; p++) {
        const k = h.fileOrder[p];
        h.state[k] = LOADING;
        nodes.push({ index: k, offset: h.offset[k], count: h.count[k], min: [h.min[k * 3], h.min[k * 3 + 1], h.min[k * 3 + 2]], size: h.size[k] });
      }
      const start = h.offset[h.fileOrder[lo]];
      const job = { id: ++this._jobId, url: this._fileUrls[file], start, end: start + bytes, nodes, normals: this._hasNormals, fetchOptions: this._fetchOptions };
      if (bytes === 0) {
        for (const node of nodes) h.state[node.index] = LOADED;
        continue;
      }
      const worker = this._workers.reduce((a, b) => (b.busy < a.busy ? b : a));
      worker.busy++;
      this._jobs.set(job.id, { worker, nodes });
      this._inflight++;
      worker.postMessage(job);
    }
    this.stats.pendingRequests = this._inflight;
  }

  _onWorkerMessage(msg) {
    const job = this._jobs.get(msg.id);
    if (!job) return;
    this._jobs.delete(msg.id);
    job.worker.busy--;
    this._inflight--;
    this.stats.pendingRequests = this._inflight;
    if (this._disposed) return;
    const h = this._h;
    if (msg.error) {
      // back off, then give up on the node until retryFailed()
      for (const node of job.nodes) {
        const i = node.index;
        if (++h.retries[i] > 3) {
          h.state[i] = FAILED;
        } else {
          h.state[i] = UNLOADED;
          h.retryAt[i] = performance.now() + 500 * 2 ** h.retries[i];
        }
      }
      this.dispatchEvent({ type: 'error', error: new Error('sight-tiles: ' + msg.error) });
      return;
    }
    if (!msg.ranged && !this._warnedRange) {
      this._warnedRange = true;
      console.warn('sight-tiles: the server ignores HTTP Range requests, so whole payload files are downloaded for every node. Serve the tile set from a server that supports Range.');
    }
    this.stats.downloadedBytes += msg.bytes;
    for (const data of msg.nodes) this._addNode(data);
  }

  _addNode(data) {
    const h = this._h;
    const i = data.index;
    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute('position', new THREE.BufferAttribute(data.position, 3));
    geometry.setAttribute('color', new THREE.BufferAttribute(data.color, 3, true));
    if (data.normal) geometry.setAttribute('normal', new THREE.BufferAttribute(data.normal, 3, true));
    const s = h.size[i];
    geometry.boundingBox = new THREE.Box3(new THREE.Vector3(h.min[i * 3], h.min[i * 3 + 1], h.min[i * 3 + 2]), new THREE.Vector3(h.min[i * 3] + s, h.min[i * 3 + 1] + s, h.min[i * 3 + 2] + s));
    geometry.boundingSphere = geometry.boundingBox.getBoundingSphere(new THREE.Sphere());
    const points = new THREE.Points(geometry, this._materials);
    points.name = 'sight-tiles-node-' + i;
    points.frustumCulled = false; // update() culls
    points.matrixAutoUpdate = false;
    points.visible = false;
    points.raycast = noRaycast; // use SightTiles.pick() or raycast this object
    const sizes = new Float32Array(8);
    points.onBeforeRender = (renderer, scene, camera, geom, material, group) => {
      const diameter = sizes[group ? group.materialIndex : 0] * this._sizeScale;
      if (this.onNodeRender) {
        this.onNodeRender(material, diameter, i);
      } else {
        const uniform = material.uniforms && material.uniforms[this.spacingUniform];
        if (uniform) {
          uniform.value = diameter;
          material.uniformsNeedUpdate = true;
        }
      }
    };
    const bytes = data.position.byteLength + data.color.byteLength + (data.normal ? data.normal.byteLength : 0);
    h.objects[i] = { points, geometry, sizes, octants: data.octants, bytes };
    h.state[i] = LOADED;
    this.add(points);
    points.updateMatrixWorld(true);
    this.stats.loadedNodes++;
    this.stats.loadedPoints += h.count[i];
    this.stats.loadedBytes += bytes;
    this.dispatchEvent({ type: 'nodeloaded', node: i });
  }

  /** Frees the least recently used nodes that are not on screen until memory is under the cap. */
  _evict() {
    const h = this._h;
    const frame = this._frame;
    const candidates = [];
    for (let i = 0; i < h.n; i++) if (h.state[i] === LOADED && h.objects[i] && h.used[i] !== frame) candidates.push(i);
    // oldest first; among equals the deepest first, so a parent outlives its children
    candidates.sort((a, b) => h.used[a] - h.used[b] || b - a);
    const goal = this.memoryBudgetBytes * 0.9;
    for (const i of candidates) {
      if (this.stats.loadedBytes <= goal) break;
      this._unload(i);
    }
  }

  _unload(i) {
    const h = this._h;
    const obj = h.objects[i];
    if (!obj) return;
    this.remove(obj.points);
    obj.geometry.dispose();
    h.objects[i] = null;
    h.state[i] = UNLOADED;
    this.stats.loadedNodes--;
    this.stats.loadedPoints -= h.count[i];
    this.stats.loadedBytes -= obj.bytes;
  }

  /** Try again the nodes that failed to load. */
  retryFailed() {
    const h = this._h;
    if (!h) return;
    for (let i = 0; i < h.n; i++) {
      if (h.state[i] === FAILED) {
        h.state[i] = UNLOADED;
        h.retries[i] = 0;
        h.retryAt[i] = 0;
      }
    }
  }

  // -------------------------------------------------------------------------------------------
  // Picking
  // -------------------------------------------------------------------------------------------

  /**
   * The loaded point a ray hits: of the drawn points within `radius` of the ray, the one nearest
   * the ray's origin. `radius` (world units) defaults to half the diameter each point is drawn at.
   * With `{ nearest: true }` it is instead the drawn point closest to the ray, however far.
   * Returns null, or { point: Vector3 (world), distance, distanceToRay, color: [r, g, b] (sRGB bytes),
   * normal: Vector3 | null (local), node, index }.
   */
  pick(raycaster, options = {}) {
    if (!this.isReady) return null;
    const h = this._h;
    const scale = this._viewScale || 1;
    _inv.copy(this.matrixWorld).invert();
    const ray = _ray.copy(raycaster.ray).applyMatrix4(_inv);
    ray.direction.normalize();
    const { x: ox, y: oy, z: oz } = ray.origin;
    const { x: dx, y: dy, z: dz } = ray.direction;
    const near = (raycaster.near ?? 0) / scale;
    const far = (raycaster.far ?? Infinity) / scale;
    const nearest = options.nearest === true;
    let best = null;
    let bestT = Infinity;
    let bestD2 = Infinity;
    for (const i of this._visible) {
      const obj = h.objects[i];
      if (!obj) continue;
      const pos = obj.geometry.attributes.position.array;
      for (let o = 0; o < 8; o++) {
        const from = obj.octants[o];
        const to = obj.octants[o + 1];
        if (to === from) continue;
        const r = nearest ? Infinity : options.radius !== undefined ? options.radius / scale : 0.5 * obj.sizes[o] * this.pointSizeScale;
        if (!nearest) {
          // skip octants the ray passes further than r from
          const half = h.size[i] / 2;
          _box.min.set(h.min[i * 3] + (o & 1 ? half : 0) - r, h.min[i * 3 + 1] + (o & 2 ? half : 0) - r, h.min[i * 3 + 2] + (o & 4 ? half : 0) - r);
          _box.max.set(_box.min.x + half + 2 * r, _box.min.y + half + 2 * r, _box.min.z + half + 2 * r);
          if (!ray.intersectsBox(_box)) continue;
        }
        const r2 = r * r;
        for (let j = from; j < to; j++) {
          const vx = pos[j * 3] - ox, vy = pos[j * 3 + 1] - oy, vz = pos[j * 3 + 2] - oz;
          const t = vx * dx + vy * dy + vz * dz;
          if (t < near || t > far) continue;
          const d2 = vx * vx + vy * vy + vz * vz - t * t;
          if (nearest ? d2 < bestD2 : d2 <= r2 && t < bestT) {
            bestT = t;
            bestD2 = d2;
            best = { node: i, index: j };
          }
        }
      }
    }
    if (!best) return null;
    const obj = h.objects[best.node];
    const pos = obj.geometry.attributes.position.array;
    const col = obj.geometry.attributes.color.array;
    const nrm = obj.geometry.attributes.normal?.array;
    const j = best.index;
    return {
      point: new THREE.Vector3(pos[j * 3], pos[j * 3 + 1], pos[j * 3 + 2]).applyMatrix4(this.matrixWorld),
      distance: bestT * scale,
      distanceToRay: Math.sqrt(Math.max(bestD2, 0)) * scale,
      color: [col[j * 3], col[j * 3 + 1], col[j * 3 + 2]],
      normal: nrm ? new THREE.Vector3(nrm[j * 3], nrm[j * 3 + 1], nrm[j * 3 + 2]).normalize() : null,
      node: best.node,
      index: j,
    };
  }

  /** THREE.Raycaster support: `raycaster.intersectObject(tiles)` yields the picked point. */
  raycast(raycaster, intersects) {
    const hit = this.pick(raycaster, { radius: raycaster.params?.Points?.threshold || undefined });
    if (hit) intersects.push({ distance: hit.distance, distanceToRay: hit.distanceToRay, point: hit.point, index: hit.index, object: this, node: hit.node, color: hit.color });
  }

  // -------------------------------------------------------------------------------------------
  // Helpers
  // -------------------------------------------------------------------------------------------

  /** Bounding box in world space. */
  getWorldBounds(target = new THREE.Box3()) {
    this.updateWorldMatrix(true, false);
    return target.copy(this.bounds).applyMatrix4(this.matrixWorld);
  }

  /**
   * Where the cloud's mass is, from the hierarchy alone (local space): `center` is the per-axis
   * median of the points and `radius` holds about 90% of them. Clouds from photos have stray far
   * points that make the bounding box a poor guide for a first camera.
   */
  getDenseRegion() {
    const h = this._h;
    const samples = [];
    for (let i = 0; i < h.n; i++) {
      if (h.count[i] === 0) continue;
      const s = h.size[i] / 2;
      samples.push([h.min[i * 3] + s, h.min[i * 3 + 1] + s, h.min[i * 3 + 2] + s, h.count[i]]);
    }
    const total = samples.reduce((a, s) => a + s[3], 0);
    const quantile = (key, q) => {
      samples.sort((a, b) => key(a) - key(b));
      let acc = 0;
      for (const s of samples) {
        acc += s[3];
        if (acc >= total * q) return key(s);
      }
      return key(samples[samples.length - 1]);
    };
    const center = new THREE.Vector3(quantile((s) => s[0], 0.5), quantile((s) => s[1], 0.5), quantile((s) => s[2], 0.5));
    const radius = quantile((s) => Math.hypot(s[0] - center.x, s[1] - center.y, s[2] - center.z), 0.9);
    return { center, radius: Math.max(radius, this.tileset.spacing[this.tileset.spacing.length - 1] * 64) };
  }

  /** Stop loading, free every node and the workers. The object is unusable afterwards. */
  dispose() {
    if (this._disposed) return;
    this._disposed = true;
    for (const w of this._workers) w.terminate();
    this._workers = [];
    this._jobs.clear();
    this._inflight = 0;
    if (this._workerUrl) URL.revokeObjectURL(this._workerUrl);
    const h = this._h;
    if (h) {
      for (let i = 0; i < h.n; i++) {
        const obj = h.objects[i];
        if (!obj) continue;
        this.remove(obj.points);
        obj.geometry.dispose();
        h.objects[i] = null;
        h.state[i] = UNLOADED;
      }
    }
    this._visible = [];
    this._wanted = [];
    if (this._ownsMaterial && this.material) this.material.dispose();
    Object.assign(this.stats, { visibleNodes: 0, visiblePoints: 0, wantedNodes: 0, loadedNodes: 0, loadedPoints: 0, loadedBytes: 0, pendingRequests: 0 });
    this.isReady = false;
  }
}

export default SightTiles;
