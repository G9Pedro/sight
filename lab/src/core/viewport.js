import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { TransformControls } from 'three/addons/controls/TransformControls.js';

THREE.Object3D.DEFAULT_UP.set(0, 0, 1); // CAD convention: Z is up everywhere in the lab

const NEAR = 0.05, FAR = 5000;

/** Shared splat material for every point cloud: round, world-sized, with photo / height / flat colouring and a crop radius. */
export function makePointMaterial() {
  return new THREE.ShaderMaterial({
    uniforms: { uWorld: { value: 0.03 }, uProj: { value: 800 }, uMode: { value: 0 }, uZ: { value: new THREE.Vector2(-5, 10) }, uCrop: { value: 1e9 }, uOrtho: { value: 0 } },
    vertexShader: `
      attribute vec3 color;
      uniform float uWorld, uProj, uCrop, uOrtho; uniform int uMode; uniform vec2 uZ;
      varying vec3 vColor; varying float vCut;
      vec3 ramp(float t) {
        t = clamp(t, 0.0, 1.0);
        vec3 a = vec3(0.10, 0.16, 0.36), b = vec3(0.12, 0.56, 0.55), c = vec3(0.96, 0.80, 0.36), d = vec3(0.98, 0.96, 0.90);
        return t < 0.33 ? mix(a, b, t / 0.33) : t < 0.66 ? mix(b, c, (t - 0.33) / 0.33) : mix(c, d, (t - 0.66) / 0.34);
      }
      void main() {
        vec4 world = modelMatrix * vec4(position, 1.0);
        vec4 mv = viewMatrix * world;
        gl_Position = projectionMatrix * mv;
        float px = uOrtho > 0.5 ? uWorld * uProj : uWorld * uProj / max(-mv.z, 0.001);
        gl_PointSize = clamp(px, 1.5, 96.0);
        vCut = length(world.xy) > uCrop ? 1.0 : 0.0;
        vec3 c = uMode == 0 ? color : uMode == 1 ? ramp((world.z - uZ.x) / (uZ.y - uZ.x)) : vec3(0.82, 0.84, 0.86);
        vColor = pow(c, vec3(2.2));
      }`,
    fragmentShader: `
      varying vec3 vColor; varying float vCut;
      void main() {
        if (vCut > 0.5) discard;
        vec2 d = gl_PointCoord - 0.5;
        if (dot(d, d) > 0.25) discard;
        gl_FragColor = vec4(vColor, 1.0);
      }`,
  });
}

export class Viewport {
  constructor(canvas, overlay) {
    this.canvas = canvas;
    this.overlay = overlay;
    this.renderer = new THREE.WebGLRenderer({ canvas, antialias: false, powerPreference: 'high-performance', preserveDrawingBuffer: true });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    this.renderer.autoClear = false;

    this.scene = new THREE.Scene(); // document content; gets edge shading
    this.helpers = new THREE.Scene(); // grid, gizmos, annotations; drawn on top with depth
    this.scene.add(new THREE.HemisphereLight(0xffffff, 0x49525e, 1.1));
    this.headlight = new THREE.DirectionalLight(0xffffff, 1.6);
    this.scene.add(this.headlight);

    this.persp = new THREE.PerspectiveCamera(45, 1, NEAR, FAR);
    this.ortho = new THREE.OrthographicCamera(-1, 1, 1, -1, -FAR, FAR);
    this.camera = this.persp;
    this.persp.position.set(22, -26, 16);
    this.controls = new OrbitControls(this.camera, canvas);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.12;
    this.controls.addEventListener('change', () => this.invalidate());

    this.target = new THREE.WebGLRenderTarget(2, 2, { type: THREE.HalfFloatType, samples: 4 });
    this.target.depthTexture = new THREE.DepthTexture(2, 2, THREE.UnsignedIntType);
    this.pointMaterial = makePointMaterial();
    this.edl = new THREE.ShaderMaterial({
      uniforms: { tColor: { value: this.target.texture }, tDepth: { value: this.target.depthTexture }, uPx: { value: new THREE.Vector2() }, uStrength: { value: 0.6 }, uOrtho: { value: 0 } },
      depthTest: true, depthFunc: THREE.AlwaysDepth, depthWrite: true,
      vertexShader: 'varying vec2 vUv; void main() { vUv = uv; gl_Position = vec4(position.xy, 0.0, 1.0); }',
      fragmentShader: `
        uniform sampler2D tColor, tDepth; uniform vec2 uPx; uniform float uStrength, uOrtho;
        varying vec2 vUv;
        float logz(vec2 uv) {
          float raw = texture2D(tDepth, uv).x;
          if (uOrtho > 0.5) return raw * 40.0;
          float d = raw * 2.0 - 1.0;
          return log2(2.0 * ${NEAR.toFixed(3)} * ${FAR.toFixed(1)} / (${(FAR + NEAR).toFixed(3)} - d * ${(FAR - NEAR).toFixed(3)}));
        }
        void main() {
          float raw = texture2D(tDepth, vUv).x;
          gl_FragDepth = raw;
          vec2 q = vUv - 0.5;
          vec3 bg = mix(vec3(0.004, 0.006, 0.010), vec3(0.016, 0.022, 0.034), smoothstep(-0.5, 0.6, q.y)) * (1.0 - 0.5 * dot(q, q));
          if (raw >= 1.0) { gl_FragColor = vec4(bg, 1.0); }
          else {
            float zc = logz(vUv), sum = 0.0;
            for (int i = 0; i < 8; i++) {
              float a = float(i) * 0.7853982;
              sum += max(0.0, zc - logz(vUv + vec2(cos(a), sin(a)) * uPx * 1.5));
            }
            float shade = exp(-sum / 8.0 * 300.0 * uStrength);
            gl_FragColor = vec4(texture2D(tColor, vUv).rgb * mix(0.3, 1.0, shade), 1.0);
          }
          #include <colorspace_fragment>
        }`,
    });
    this.quadScene = new THREE.Scene();
    this.quadCam = new THREE.OrthographicCamera(-1, 1, 1, -1, 0, 1);
    this.quadScene.add(new THREE.Mesh(new THREE.PlaneGeometry(2, 2), this.edl));

    // workplane: sketches and grid snapping live on it
    this.workplane = { origin: new THREE.Vector3(), x: new THREE.Vector3(1, 0, 0), y: new THREE.Vector3(0, 1, 0), normal: new THREE.Vector3(0, 0, 1) };
    this.gridStep = 1;
    this.grid = new THREE.Group();
    this.helpers.add(this.grid);
    this.rebuildGrid(40);
    this.axes = new THREE.AxesHelper(2);
    this.axes.material.depthTest = false;
    this.axes.renderOrder = 2;
    this.helpers.add(this.axes);

    this.gizmo = new TransformControls(this.camera, canvas);
    this.gizmo.setSpace('world');
    this.gizmo.addEventListener('dragging-changed', (e) => { this.controls.enabled = !e.value; this.gizmoDragging = e.value; });
    this.gizmo.addEventListener('change', () => this.invalidate());
    this.helpers.add(this.gizmo.getHelper());

    this.tags = new Map();
    this.tool = null; // { onClick(hit, ev), onMove(ev), onKey(ev), cancel() }
    this.raycaster = new THREE.Raycaster();
    this.pickables = () => []; // set by the lab: returns document nodes
    this.listeners = { frame: new Set() };
    this.dirty = true;

    let down = null;
    canvas.addEventListener('pointerdown', (e) => { down = { x: e.clientX, y: e.clientY, button: e.button }; });
    canvas.addEventListener('pointerup', (e) => {
      if (!down || this.gizmoDragging) { down = null; return; }
      const moved = Math.hypot(e.clientX - down.x, e.clientY - down.y);
      const button = down.button;
      down = null;
      if (moved < 4 && button === 0) this.onClick?.(e);
    });
    canvas.addEventListener('pointermove', (e) => { this.lastPointer = e; this.tool?.onMove?.(e); this.onMove?.(e); });
    canvas.addEventListener('dblclick', (e) => this.tool?.onDoubleClick?.(e));
    new ResizeObserver(() => this.resize()).observe(canvas.parentElement);
    this.resize();
    this.renderer.setAnimationLoop(() => this.tick());
  }

  invalidate() { this.dirty = true; }
  onFrame(fn) { this.listeners.frame.add(fn); return () => this.listeners.frame.delete(fn); }

  rebuildGrid(halfCells) {
    this.grid.clear();
    const s = this.gridStep, n = halfCells, minor = [], major = [];
    for (let i = -n; i <= n; i++) {
      const out = i % 10 === 0 ? major : minor;
      out.push(i * s, -n * s, 0, i * s, n * s, 0, -n * s, i * s, 0, n * s, i * s, 0);
    }
    const mk = (arr, color, opacity) => {
      const g = new THREE.BufferGeometry();
      g.setAttribute('position', new THREE.Float32BufferAttribute(arr, 3));
      return new THREE.LineSegments(g, new THREE.LineBasicMaterial({ color, transparent: true, opacity, depthWrite: false }));
    };
    this.grid.add(mk(minor, 0x8ea0b5, 0.13), mk(major, 0x8ea0b5, 0.32));
    this.placeGrid();
  }

  placeGrid() {
    const w = this.workplane;
    this.grid.matrixAutoUpdate = false;
    this.grid.matrix.makeBasis(w.x, w.y, w.normal).setPosition(w.origin);
    this.grid.matrixWorldNeedsUpdate = true;
    this.invalidate();
  }

  setWorkplane(origin, x, normal) {
    const w = this.workplane;
    w.origin.copy(origin);
    w.normal.copy(normal).normalize();
    w.x.copy(x).addScaledVector(w.normal, -x.dot(w.normal)).normalize();
    w.y.crossVectors(w.normal, w.x).normalize();
    this.placeGrid();
  }

  setGridStep(step) { this.gridStep = step; this.rebuildGrid(40); }

  setProjection(kind) {
    const from = this.camera;
    this.camera = kind === 'ortho' ? this.ortho : this.persp;
    if (from !== this.camera) {
      this.camera.position.copy(from.position);
      this.camera.quaternion.copy(from.quaternion);
      this.camera.up.copy(from.up);
    }
    this.controls.object = this.camera;
    this.gizmo.camera = this.camera;
    this.resize();
  }

  /** Look along a named axis: 'top' | 'front' | 'right' | 'iso'. */
  setView(name) {
    const t = this.controls.target, d = this.camera.position.distanceTo(t) || 30;
    const dir = { top: [0, 0, 1], bottom: [0, 0, -1], front: [0, -1, 0], back: [0, 1, 0], right: [1, 0, 0], left: [-1, 0, 0], iso: [0.62, -0.7, 0.45] }[name] || [0.62, -0.7, 0.45];
    const v = new THREE.Vector3(...dir).normalize();
    if (Math.abs(v.z) > 0.999) v.y -= 1e-4; // keep the orbit pole stable when looking straight down
    this.camera.position.copy(t).addScaledVector(v.normalize(), d);
    this.camera.up.set(0, 0, 1);
    this.controls.update();
    this.invalidate();
  }

  frame(box) {
    if (!box || box.isEmpty()) return;
    const sphere = box.getBoundingSphere(new THREE.Sphere());
    const r = Math.max(sphere.radius, 0.01);
    const dir = this.camera.position.clone().sub(this.controls.target).normalize();
    this.controls.target.copy(sphere.center);
    this.camera.position.copy(sphere.center).addScaledVector(dir, r / Math.sin((this.persp.fov * Math.PI) / 360) * 1.1);
    this.orthoSize = r * 1.2;
    this.resize();
    this.controls.update();
  }

  resize() {
    const el = this.canvas.parentElement, w = Math.max(el.clientWidth, 2), hgt = Math.max(el.clientHeight, 2), pr = this.renderer.getPixelRatio();
    this.renderer.setSize(w, hgt, false);
    this.target.setSize(Math.floor(w * pr), Math.floor(hgt * pr));
    this.persp.aspect = w / hgt;
    this.persp.updateProjectionMatrix();
    const s = this.orthoSize || 20;
    Object.assign(this.ortho, { left: (-s * w) / hgt, right: (s * w) / hgt, top: s, bottom: -s });
    this.ortho.updateProjectionMatrix();
    this.edl.uniforms.uPx.value.set(1 / (w * pr), 1 / (hgt * pr));
    this.invalidate();
  }

  tick() {
    this.controls.update();
    for (const fn of this.listeners.frame) fn();
    if (!this.dirty) return;
    this.dirty = false;
    const r = this.renderer, cam = this.camera, isOrtho = cam === this.ortho;
    const hgt = this.target.height;
    const u = this.pointMaterial.uniforms;
    u.uOrtho.value = isOrtho ? 1 : 0;
    u.uProj.value = isOrtho ? (hgt / (cam.top - cam.bottom)) * cam.zoom : hgt / (2 * Math.tan((cam.fov * Math.PI) / 360));
    this.edl.uniforms.uOrtho.value = isOrtho ? 1 : 0;
    this.headlight.position.copy(cam.position).add(new THREE.Vector3(0.4, 0.2, 1).applyQuaternion(cam.quaternion).multiplyScalar(10));
    this.headlight.target.position.copy(this.controls.target);
    this.headlight.target.updateMatrixWorld();
    r.setRenderTarget(this.target);
    r.setClearColor(0x000000, 1);
    r.clear();
    r.render(this.scene, cam);
    r.setRenderTarget(null);
    r.clear();
    r.render(this.quadScene, this.quadCam);
    r.render(this.helpers, cam);
    this.placeTags();
  }

  // ---- annotations ----
  setTag(id, position, text) {
    let tag = this.tags.get(id);
    if (!tag) {
      tag = { el: document.createElement('div'), position: new THREE.Vector3() };
      tag.el.className = 'tag';
      this.overlay.append(tag.el);
      this.tags.set(id, tag);
    }
    tag.position.copy(position);
    tag.el.textContent = text;
    this.invalidate();
  }
  removeTag(id) { this.tags.get(id)?.el.remove(); this.tags.delete(id); }
  placeTags() {
    const w = this.canvas.clientWidth, hgt = this.canvas.clientHeight, v = new THREE.Vector3();
    for (const tag of this.tags.values()) {
      v.copy(tag.position).project(this.camera);
      const visible = v.z > -1 && v.z < 1;
      tag.el.style.display = visible ? '' : 'none';
      tag.el.style.left = `${(v.x * 0.5 + 0.5) * w}px`;
      tag.el.style.top = `${(-v.y * 0.5 + 0.5) * hgt}px`;
    }
  }

  // ---- picking ----
  ray(ev) {
    const rect = this.canvas.getBoundingClientRect();
    const ndc = new THREE.Vector2(((ev.clientX - rect.left) / rect.width) * 2 - 1, -((ev.clientY - rect.top) / rect.height) * 2 + 1);
    this.raycaster.setFromCamera(ndc, this.camera);
    return this.raycaster.ray;
  }

  /** Point under the cursor on the workplane, optionally snapped to the grid. Returns world point plus (u, v) on the plane. */
  pointOnWorkplane(ev, snap = true) {
    const w = this.workplane, ray = this.ray(ev);
    const hit = ray.intersectPlane(new THREE.Plane().setFromNormalAndCoplanarPoint(w.normal, w.origin), new THREE.Vector3());
    if (!hit) return null;
    const d = hit.clone().sub(w.origin);
    let u = d.dot(w.x), v = d.dot(w.y);
    if (snap && !ev.altKey) { u = Math.round(u / this.gridStep) * this.gridStep; v = Math.round(v / this.gridStep) * this.gridStep; }
    return { u, v, point: w.origin.clone().addScaledVector(w.x, u).addScaledVector(w.y, v) };
  }

  /** Nearest surface or scan point under the cursor across document nodes. */
  pick(ev, nodes = this.pickables()) {
    const ray = this.ray(ev).clone();
    let best = null;
    const consider = (hit) => { if (hit && (!best || hit.distance < best.distance)) best = hit; };
    const pxAngle = this.camera === this.persp ? (2 * Math.tan((this.persp.fov * Math.PI) / 360)) / this.canvas.clientHeight : 0;
    for (const node of nodes) {
      if (!node.object.visible) continue;
      if (node.kind === 'cloud') consider(pickCloud(ray, node, pxAngle, this.pointMaterial.uniforms.uCrop.value));
      else {
        const hits = this.raycaster.intersectObject(node.object, true).filter((x) => x.object.isMesh);
        if (hits[0]) consider({ distance: hits[0].distance, point: hits[0].point, normal: hits[0].face ? hits[0].face.normal.clone().transformDirection(hits[0].object.matrixWorld) : null, node, faceIndex: hits[0].faceIndex, object: hits[0].object });
      }
    }
    return best;
  }
}

/** Brute-force ray pick over a cloud's raw positions: the point closest to the ray within a few pixels, nearest to the eye. */
function pickCloud(worldRay, node, pxAngle, crop) {
  const obj = node.object, pos = node.data.positions;
  obj.updateMatrixWorld();
  const inv = new THREE.Matrix4().copy(obj.matrixWorld).invert();
  const ray = worldRay.clone().applyMatrix4(inv);
  const scale = new THREE.Vector3().setFromMatrixScale(obj.matrixWorld).x || 1;
  const ox = ray.origin.x, oy = ray.origin.y, oz = ray.origin.z, dx = ray.direction.x, dy = ray.direction.y, dz = ray.direction.z;
  const tol = Math.max(pxAngle * 5, 1e-4);
  let bestT = Infinity, bestI = -1;
  for (let i = 0; i < pos.length; i += 3) {
    const px = pos[i] - ox, py = pos[i + 1] - oy, pz = pos[i + 2] - oz;
    const t = px * dx + py * dy + pz * dz;
    if (t <= 0 || t > bestT * 1.02) continue;
    const ex = px - dx * t, ey = py - dy * t, ez = pz - dz * t;
    const lim = t * tol;
    if (ex * ex + ey * ey + ez * ez < lim * lim && t < bestT) { bestT = t; bestI = i; }
  }
  if (bestI < 0) return null;
  const point = new THREE.Vector3(pos[bestI], pos[bestI + 1], pos[bestI + 2]).applyMatrix4(obj.matrixWorld);
  if (Math.hypot(point.x, point.y) > crop) return null;
  return { distance: bestT * scale, point, normal: null, node, index: bestI / 3 };
}
