// Scan lab: open what the `sight` engine reconstructs (point cloud, cameras, mesh), stand it upright, and start new runs.
import * as THREE from 'three';
import { h, section, button, rangeField, selectField, textField, numberField, checkField, kv, toast, fmt } from '../core/ui.js';
import { parsePLY, cloudObject, meshObjectFromPLY, robustBounds, loadGLB, loadSTL, loadOBJ } from '../core/io.js';

const VIEW_RADIUS = 20; // every scan is scaled so its camera ring sits about this far from the origin

/**
 * The engine's frame is arbitrary. Recover an upright, centred, Z-up frame from the cameras alone:
 * a hand-held or gimballed camera keeps its horizon level, so "up" is the direction all the cameras' right-vectors avoid.
 */
export function uprightFromCameras(cameras) {
  const M = [0, 0, 0, 0, 0, 0, 0, 0, 0], avgUp = new THREE.Vector3(), q = new THREE.Quaternion();
  const A = new THREE.Matrix3().set(0, 0, 0, 0, 0, 0, 0, 0, 0), b = new THREE.Vector3();
  const centres = [];
  for (const cam of cameras) {
    q.fromArray(cam.qxyzw);
    const r = new THREE.Vector3(1, 0, 0).applyQuaternion(q), d = new THREE.Vector3(0, 0, 1).applyQuaternion(q), c = new THREE.Vector3().fromArray(cam.center);
    avgUp.add(new THREE.Vector3(0, -1, 0).applyQuaternion(q));
    const rv = r.toArray(), dv = d.toArray(), cd = c.dot(d);
    for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) {
      M[i * 3 + j] += rv[i] * rv[j];
      A.elements[j * 3 + i] += (i === j ? 1 : 0) - dv[i] * dv[j];
    }
    b.add(c.clone().addScaledVector(d, -cd));
    centres.push(c);
  }
  // smallest eigenvector of M by power iteration on (trace·I − M)
  const tr = M[0] + M[4] + M[8];
  let up = avgUp.clone().normalize();
  if (!(up.lengthSq() > 0)) up.set(0, -1, 0);
  for (let k = 0; k < 200; k++) {
    const x = up.x, y = up.y, z = up.z;
    up.set(tr * x - (M[0] * x + M[1] * y + M[2] * z), tr * y - (M[3] * x + M[4] * y + M[5] * z), tr * z - (M[6] * x + M[7] * y + M[8] * z)).normalize();
  }
  if (up.dot(avgUp) < 0) up.negate();
  // point closest to every optical axis; fall back to the centroid when the axes are near-parallel
  let focus = centres.reduce((s, c) => s.add(c), new THREE.Vector3()).multiplyScalar(1 / centres.length);
  if (Math.abs(A.determinant()) > 1e-6) {
    const f = b.clone().applyMatrix3(A.clone().invert());
    const dists = centres.map((c) => c.distanceTo(f)).sort((x, y) => x - y);
    const spread = centres.map((c) => c.distanceTo(focus)).sort((x, y) => x - y);
    if (dists[dists.length >> 1] < 20 * Math.max(spread[spread.length >> 1], 1e-9)) focus = f;
  }
  const d = centres.map((c) => c.distanceTo(focus)).sort((x, y) => x - y);
  return { up, focus, radius: d[d.length >> 1] || 1 };
}

function frameMatrix({ up, focus, radius }) {
  const s = VIEW_RADIUS / radius;
  const rot = new THREE.Matrix4().makeRotationFromQuaternion(new THREE.Quaternion().setFromUnitVectors(up, new THREE.Vector3(0, 0, 1)));
  return new THREE.Matrix4().makeScale(s, s, s).multiply(rot).multiply(new THREE.Matrix4().makeTranslation(-focus.x, -focus.y, -focus.z));
}

function pin(object, matrix) {
  object.matrixAutoUpdate = false;
  object.matrix.copy(matrix);
  object.updateMatrixWorld(true);
  return object;
}

function camerasObject(cameras, size) {
  const seg = [], path = [], q = new THREE.Quaternion(), c = new THREE.Vector3();
  const corners = [[-1, -0.5625], [1, -0.5625], [1, 0.5625], [-1, 0.5625]];
  for (const cam of cameras) {
    q.fromArray(cam.qxyzw);
    c.fromArray(cam.center);
    const pts = corners.map(([x, y]) => new THREE.Vector3(x * 0.6, y * 0.6, 1).multiplyScalar(size).applyQuaternion(q).add(c));
    for (let i = 0; i < 4; i++) seg.push(...c.toArray(), ...pts[i].toArray(), ...pts[i].toArray(), ...pts[(i + 1) % 4].toArray());
    path.push(...c.toArray());
  }
  const group = new THREE.Group();
  const g1 = new THREE.BufferGeometry();
  g1.setAttribute('position', new THREE.Float32BufferAttribute(seg, 3));
  group.add(new THREE.LineSegments(g1, new THREE.LineBasicMaterial({ color: 0x6fd3ff, transparent: true, opacity: 0.75 })));
  const g2 = new THREE.BufferGeometry();
  g2.setAttribute('position', new THREE.Float32BufferAttribute(path, 3));
  group.add(new THREE.Line(g2, new THREE.LineBasicMaterial({ color: 0xffb454 })));
  return group;
}

export default {
  id: 'scan', title: 'Scan', icon: 'scan',
  mount(ctx) {
    const { viewport, doc, panel, lab } = ctx;
    const mat = viewport.pointMaterial.uniforms;
    const state = { runs: [], fly: null, current: null, job: null, form: { name: '', input: '', maxFrames: 72, mesh: false, cad: false } };

    // ---- adding things to the document ----
    function addCloud(name, ply, matrix, source) {
      const obj = pin(cloudObject(ply, viewport.pointMaterial), matrix);
      const node = doc.add({ name, kind: 'cloud', object: obj, data: { positions: ply.positions, count: ply.count, bounds: robustBounds(ply.positions), source } });
      const box = doc.bounds([node]);
      mat.uZ.value.set(box.min.z, box.max.z);
      return node;
    }
    function addMesh(name, object, matrix, source) {
      pin(object, matrix);
      let triangles = 0;
      object.traverse((o) => { if (o.isMesh) triangles += (o.geometry.index ? o.geometry.index.count : o.geometry.getAttribute('position').count) / 3; });
      return doc.add({ name, kind: 'mesh', object, data: { triangles, source } });
    }

    async function loadRun(run) {
      const base = `/api/runs/${run.name}/`;
      const result = await (await fetch(`${base}result.json`)).json();
      const cams = result.cameras || [];
      if (cams.length < 2) throw new Error('this run has no registered cameras');
      // newer engine builds report the upright frame themselves; older runs get it worked out here
      const sc = result.scene;
      const up = sc?.up && sc.focus && sc.radius > 0 && !sc.lowConfidence
        ? { up: new THREE.Vector3().fromArray(sc.up).normalize(), focus: new THREE.Vector3().fromArray(sc.focus), radius: sc.radius }
        : uprightFromCameras(cams);
      const matrix = frameMatrix(up);
      const added = [];
      const file = (result.geometry?.path || 'dense.ply').split(/[\\/]/).pop();
      const buf = await (await fetch(base + file)).arrayBuffer();
      const ply = parsePLY(buf);
      added.push(ply.indices ? addMesh(`${run.name} hull`, meshObjectFromPLY(ply), matrix, run.name) : addCloud(`${run.name} cloud`, ply, matrix, run.name));
      if (run.files.includes('mesh.glb')) {
        const glb = await (await fetch(`${base}mesh.glb`)).arrayBuffer();
        const node = addMesh(`${run.name} mesh`, await loadGLB(glb), matrix, run.name);
        node.object.visible = false; // the cloud shows first; switch in the scene tree
        added.push(node);
      }
      const camNode = doc.add({ name: `${run.name} cameras`, kind: 'cameras', object: pin(camerasObject(cams, up.radius * 0.06), matrix), data: { cameras: cams, matrix, source: run.name } });
      added.push(camNode);
      state.current = { run, result, matrix, camNode };
      mat.uCrop.value = 1e9;
      viewport.setView('iso');
      viewport.frame(new THREE.Box3(new THREE.Vector3(-VIEW_RADIUS, -VIEW_RADIUS, -VIEW_RADIUS * 0.3), new THREE.Vector3(VIEW_RADIUS, VIEW_RADIUS, VIEW_RADIUS * 0.6)));
      doc.select(added[0]);
      render();
      const rt = result.runtime || {};
      toast(`${run.name}: ${rt.registered ?? cams.length} views, ${(rt.geometryPoints ?? ply.count).toLocaleString()} points`);
    }

    // ---- fly along the camera path ----
    function toggleFly() {
      if (state.fly) { state.fly(); return; }
      const cur = state.current;
      if (!cur) return toast('Load a run first');
      const pts = cur.camNode.data.cameras.map((c) => new THREE.Vector3().fromArray(c.center).applyMatrix4(cur.matrix));
      const closed = pts[0].distanceTo(pts[pts.length - 1]) < 0.35 * VIEW_RADIUS;
      const curve = new THREE.CatmullRomCurve3(pts, closed, 'centripetal');
      const t0 = performance.now(), period = 24000;
      viewport.setProjection('persp');
      viewport.controls.enabled = false;
      const off = viewport.onFrame(() => {
        const t = ((performance.now() - t0) / period) % 1;
        viewport.persp.position.copy(curve.getPointAt(closed ? t : 1 - Math.abs(2 * t - 1)));
        viewport.controls.target.set(0, 0, 0);
        viewport.persp.lookAt(0, 0, 0);
        viewport.invalidate();
      });
      state.fly = () => { off(); viewport.controls.enabled = true; state.fly = null; render(); };
      render();
    }

    // ---- engine bridge ----
    async function refreshRuns() {
      try {
        const res = await fetch('/api/runs');
        state.runs = res.ok ? await res.json() : [];
        state.bridge = res.ok;
      } catch { state.bridge = false; }
      render();
    }

    async function reconstruct() {
      const f = state.form;
      const res = await fetch('/api/reconstruct', { method: 'POST', headers: { 'content-type': 'application/json' }, body: JSON.stringify(f) });
      const body = await res.json();
      if (!res.ok) return toast(body.error || 'could not start', 'bad');
      state.job = { name: f.name, state: 'running', log: '' };
      render();
      const poll = async () => {
        const r = await fetch(`/api/jobs/${f.name}`);
        if (r.ok) Object.assign(state.job, await r.json());
        const logEl = panel.querySelector('.log');
        if (logEl) { logEl.textContent = state.job.log; logEl.scrollTop = logEl.scrollHeight; }
        if (state.job.state === 'running') return setTimeout(poll, 1000);
        await refreshRuns();
        if (state.job.state === 'done') {
          const run = state.runs.find((x) => x.name === f.name);
          if (run) lab.busy(`Loading ${run.name}…`, loadRun(run)).catch((e) => toast(e.message, 'bad'));
        } else toast(`${f.name} failed; see the log`, 'bad');
      };
      poll();
    }

    // ---- panel ----
    function render() {
      const f = state.form, running = state.job?.state === 'running';
      panel.replaceChildren(
        section('Runs',
          state.bridge === false ? h('p', { class: 'note' }, 'The engine bridge is not running. Start the lab with "npm run dev" to list and start runs; you can still drop .ply and .glb files on the view.') :
          state.runs.length ? h('div', { class: 'runs' }, state.runs.map((r) => button([r.name, h('small', {}, r.points ? `${(r.points / 1e6).toFixed(2)}M pts · ${r.registered}/${r.frames} views` : r.job || 'no result')], () => lab.busy(`Loading ${r.name}…`, loadRun(r)).catch((e) => { console.error(e); toast(e.message, 'bad'); }), { disabled: !r.files.includes('result.json') }))) :
          h('p', { class: 'note' }, 'No runs yet. Start one below.'),
          button('Refresh', refreshRuns, { class: 'ghost' }),
        ),
        section('Display',
          rangeField('Point size', Math.log10(mat.uWorld.value), -3, -0.3, 0.01, (v) => { mat.uWorld.value = 10 ** v; viewport.invalidate(); }),
          rangeField('Edge shading', viewport.edl.uniforms.uStrength.value, 0, 2, 0.01, (v) => { viewport.edl.uniforms.uStrength.value = v; viewport.invalidate(); }),
          selectField('Colour', String(mat.uMode.value), [['0', 'Photo'], ['1', 'Height'], ['2', 'Plain']], (v) => { mat.uMode.value = Number(v); viewport.invalidate(); }),
          rangeField('Crop radius', Math.min(mat.uCrop.value, 200), 5, 200, 1, (v) => { mat.uCrop.value = v >= 200 ? 1e9 : v; viewport.invalidate(); }),
          h('div', { class: 'tools two', style: { marginTop: '8px' } },
            button(state.fly ? 'Stop' : 'Fly camera path', toggleFly, { class: state.fly ? 'on' : '' }),
            button('Frame scan', () => lab.frame(doc.nodes.filter((n) => n.kind === 'cloud' || n.kind === 'mesh')))),
        ),
        state.current && section('Run report', runReport(state.current.result)),
        section('New reconstruction',
          textField('Name', f.name, (v) => { f.name = v.trim(); }, { placeholder: 'my-site' }),
          textField('Source', f.input, (v) => { f.input = v; }, { placeholder: 'photo folder, video file, or URL' }),
          numberField('Max frames', f.maxFrames, (v) => { f.maxFrames = Math.round(v); }, { min: 3, step: 1 }),
          checkField('Also build a surface mesh', f.mesh, (v) => { f.mesh = v; }),
          checkField('Also fit CAD primitives', f.cad, (v) => { f.cad = v; }),
          button(running ? 'Reconstructing…' : 'Reconstruct', reconstruct, { class: 'primary', disabled: running || state.bridge === false }),
          state.job && h('div', { class: 'log', style: { marginTop: '8px' } }, state.job.log),
        ),
      );
    }

    function runReport(r) {
      const rt = r.runtime || {}, st = rt.stageSeconds || {};
      return [
        kv([
          ['Views registered', `${rt.registered ?? '?'} / ${rt.frames ?? '?'}`],
          ['Reprojection error', rt.meanReprojPx != null ? `${fmt(rt.meanReprojPx, 3)} px` : '—'],
          ['Points', (rt.geometryPoints ?? 0).toLocaleString()],
          ['Total time', r.cost?.wallSeconds != null ? `${fmt(r.cost.wallSeconds, 1)} s` : '—'],
          ...Object.entries(st).filter(([, v]) => v >= 0.05).map(([k, v]) => [`· ${k}`, `${fmt(v, 1)} s`]),
        ]),
        (r.warnings || []).length ? h('p', { class: 'note' }, r.warnings.join(' ')) : null,
      ];
    }

    // files dropped or opened by hand carry no cameras, so they are taken as already Z-up
    const identity = new THREE.Matrix4();
    ctx.loader(['.ply'], async (file) => {
      const ply = parsePLY(await file.arrayBuffer());
      const node = ply.indices ? addMesh(file.name, meshObjectFromPLY(ply), identity) : addCloud(file.name, ply, identity);
      lab.frame([node]);
    });
    ctx.loader(['.glb', '.gltf'], async (file) => lab.frame([addMesh(file.name, await loadGLB(await file.arrayBuffer()), identity)]));
    ctx.loader(['.stl'], async (file) => lab.frame([addMesh(file.name, loadSTL(await file.arrayBuffer()), identity)]));
    ctx.loader(['.obj'], async (file) => lab.frame([addMesh(file.name, loadOBJ(await file.text()), identity)]));
    ctx.command('Scan: fly camera path', toggleFly);
    ctx.command('Scan: refresh runs', refreshRuns);

    // deep link: ?run=<name>
    const want = new URLSearchParams(location.search).get('run');
    render();
    refreshRuns().then(() => {
      const run = state.runs.find((r) => r.name === want);
      if (run) lab.busy(`Loading ${run.name}…`, loadRun(run)).catch((e) => toast(e.message, 'bad'));
    });
    return { activate: render, deactivate: () => state.fly?.(), loadRun, state };
  },
};
