// CAD lab: parametric B-rep solids (OpenCascade). Every body is a recipe tree that can be edited and rebuilt,
// and exports as exact geometry (STEP) or triangles (STL).
import * as THREE from 'three';
import { h, section, button, numberField, vecField, checkField, kv, toast, download, fmt } from '../core/ui.js';
import { exportSTL } from '../core/io.js';
import * as K from '../cad/kernel.js';

const BODY = () => new THREE.MeshStandardMaterial({ color: 0xaeb9c6, roughness: 0.55, metalness: 0.05, polygonOffset: true, polygonOffsetFactor: 1, polygonOffsetUnits: 1 });
const EDGE = new THREE.LineBasicMaterial({ color: 0x10151b });
const PREVIEW = new THREE.LineBasicMaterial({ color: 0xffb454, depthTest: false });

export default {
  id: 'cad', title: 'CAD', icon: 'cad',
  mount(ctx) {
    const { viewport, doc, history, panel, lab } = ctx;
    const state = { height: 3, revolve: false, gizmo: null, step: 1, counter: 0 };
    const preview = new THREE.Line(new THREE.BufferGeometry(), PREVIEW);
    preview.frustumCulled = false;
    preview.renderOrder = 5;
    preview.visible = false;
    viewport.helpers.add(preview);

    const bodies = () => doc.ofKind('body');
    const selected = () => doc.selection.filter((n) => n.kind === 'body');
    const kernel = () => lab.busy('Loading CAD kernel…', K.loadKernel());

    // ---- bodies ----
    async function rebuild(node) {
      await kernel();
      const r = await K.build(node.recipe);
      const [mesh, lines] = node.object.children;
      mesh.geometry.dispose();
      lines.geometry.dispose();
      mesh.geometry = r.geometry;
      lines.geometry = r.edges;
      node.object.position.set(0, 0, 0);
      node.object.quaternion.identity();
      node.object.updateMatrixWorld(true);
      try { node.data.shape?.delete?.(); } catch { /* already freed */ }
      node.data.shape = r.shape;
      node.data.props = r.props;
      node.data.triangles = r.geometry.index.count / 3;
      doc.changed();
    }

    async function addBody(rcp, name, { record = true, select = true } = {}) {
      if (record) history.checkpoint('add body');
      const object = new THREE.Group();
      object.add(new THREE.Mesh(new THREE.BufferGeometry(), BODY()), new THREE.LineSegments(new THREE.BufferGeometry(), EDGE));
      const node = { name: name || `${K.label(rcp)} ${++state.counter}`, kind: 'body', object, recipe: rcp, data: {} };
      try {
        await lab.busy('Building…', rebuild(node));
      } catch (e) {
        if (record) history.undoStack.pop();
        toast(e.message, 'bad');
        return null;
      }
      doc.add(node);
      if (select) doc.select(node);
      return node;
    }

    /** Change a recipe and rebuild; if the kernel refuses, put the old recipe back. */
    async function edit(node, mutate, label = 'edit') {
      const before = JSON.stringify(node.recipe);
      history.checkpoint(label);
      mutate(node.recipe);
      try {
        await lab.busy('Rebuilding…', rebuild(node));
      } catch (e) {
        node.recipe = JSON.parse(before);
        history.undoStack.pop();
        history.dispatchEvent(new Event('change'));
        toast(e.message, 'bad');
        await rebuild(node).catch(() => {});
      }
      doc.select(doc.selection); // refresh inspector
    }

    history.register({
      capture: () => bodies().map((n) => ({ id: n.id, name: n.name, visible: n.object.visible, recipe: JSON.stringify(n.recipe) })),
      restore: async (list) => {
        const keep = doc.selection.map((n) => n.id);
        detachGizmo();
        for (const n of bodies()) doc.remove(n);
        for (const item of list) {
          const node = await addBody(JSON.parse(item.recipe), item.name, { record: false, select: false });
          if (node) { node.id = item.id; node.object.userData.nodeId = item.id; node.object.visible = item.visible; }
        }
        doc.select(doc.nodes.filter((n) => keep.includes(n.id)));
        doc.changed();
      },
    });

    function workplanePlace() {
      const w = viewport.workplane;
      const m = new THREE.Matrix4().makeBasis(w.x, w.y, w.normal).setPosition(w.origin);
      return K.matrixToPlace(m);
    }
    const planeJSON = () => { const w = viewport.workplane; return { origin: w.origin.toArray(), x: w.x.toArray(), normal: w.normal.toArray() }; };

    const addPrimitive = (type) => addBody(K.recipe(type, { place: workplanePlace() }));

    // ---- sketch tools: draw a profile on the workplane, get a solid ----
    function showPreview(points, closed) {
      const w = viewport.workplane;
      const pts = points.map(([u, v]) => w.origin.clone().addScaledVector(w.x, u).addScaledVector(w.y, v));
      if (closed && pts.length > 2) pts.push(pts[0]);
      preview.geometry.dispose();
      preview.geometry = new THREE.BufferGeometry().setFromPoints(pts);
      preview.visible = pts.length > 1;
      viewport.invalidate();
    }
    const hidePreview = () => { preview.visible = false; viewport.invalidate(); };

    function finishProfile(profile) {
      lab.setTool(null);
      if (state.revolve) return addBody(K.recipe('revolve', { profile, place: workplanePlace() }));
      return addBody(K.recipe('extrude', { profile, plane: planeJSON(), params: { height: state.height } }));
    }

    function rectTool() {
      let a = null;
      const corners = (p) => [[a.u, a.v], [p.u, a.v], [p.u, p.v], [a.u, p.v]];
      return {
        name: 'rect', hint: 'Rectangle: click one corner, then the opposite corner. Alt turns grid snapping off. Esc cancels.',
        onClick(ev) {
          const p = viewport.pointOnWorkplane(ev);
          if (!p) return;
          if (!a) { a = p; return; }
          const w = Math.abs(p.u - a.u), hgt = Math.abs(p.v - a.v);
          if (w < 1e-6 || hgt < 1e-6) return;
          finishProfile({ kind: 'rect', cx: (a.u + p.u) / 2, cy: (a.v + p.v) / 2, w, h: hgt });
        },
        onMove(ev) { const p = a && viewport.pointOnWorkplane(ev); if (p) showPreview(corners(p), true); },
        cancel: hidePreview,
      };
    }

    function circleTool() {
      let c = null;
      const ring = (r) => Array.from({ length: 65 }, (_, i) => [c.u + r * Math.cos((i / 64) * 2 * Math.PI), c.v + r * Math.sin((i / 64) * 2 * Math.PI)]);
      return {
        name: 'circle', hint: 'Circle: click the centre, then a point on the rim. Esc cancels.',
        onClick(ev) {
          const p = viewport.pointOnWorkplane(ev);
          if (!p) return;
          if (!c) { c = p; return; }
          const r = Math.hypot(p.u - c.u, p.v - c.v);
          if (r > 1e-6) finishProfile({ kind: 'circle', cx: c.u, cy: c.v, r });
        },
        onMove(ev) { const p = c && viewport.pointOnWorkplane(ev); if (p) showPreview(ring(Math.hypot(p.u - c.u, p.v - c.v)), false); },
        cancel: hidePreview,
      };
    }

    function polyTool() {
      const pts = [];
      const done = () => {
        if (pts.length < 3) return toast('A profile needs at least three points');
        finishProfile({ kind: 'poly', pts: pts.map((p) => [p[0], p[1]]) });
      };
      return {
        name: 'poly', hint: 'Polygon: click each corner; click the first point again, double-click or press Enter to close. Backspace removes a point.',
        onClick(ev) {
          const p = viewport.pointOnWorkplane(ev);
          if (!p) return;
          if (pts.length >= 3 && Math.hypot(p.u - pts[0][0], p.v - pts[0][1]) < 1e-6) return done();
          const last = pts[pts.length - 1];
          if (last && Math.hypot(p.u - last[0], p.v - last[1]) < 1e-9) return;
          pts.push([p.u, p.v]);
          showPreview(pts, false);
        },
        onMove(ev) { const p = pts.length && viewport.pointOnWorkplane(ev); if (p) showPreview([...pts, [p.u, p.v]], pts.length > 1); },
        onDoubleClick: done,
        onKey(e) {
          if (e.key === 'Enter') { done(); return true; }
          if (e.key === 'Backspace') { pts.pop(); showPreview(pts, false); return true; }
          return false;
        },
        cancel: hidePreview,
      };
    }

    function workplaneTool() {
      return {
        name: 'workplane', hint: 'Click a face (or a scan surface) to put the workplane on it. Esc cancels.',
        onClick(ev) {
          const hit = viewport.pick(ev);
          if (!hit) return toast('Nothing under the cursor');
          const n = hit.normal || new THREE.Vector3(0, 0, 1);
          const x = Math.abs(n.z) > 0.95 ? new THREE.Vector3(1, 0, 0) : new THREE.Vector3(0, 0, 1).cross(n);
          viewport.setWorkplane(hit.point, x, n);
          lab.setTool(null);
        },
      };
    }

    // ---- combine and modify ----
    async function combine(op) {
      const [a, b] = selected();
      if (selected().length !== 2) return toast('Select two bodies: the first is kept, the second is the tool');
      history.checkpoint(op);
      const rcp = K.recipe(op, { inputs: [a.recipe, b.recipe] });
      const names = `${a.name} ${op === 'fuse' ? '+' : op === 'cut' ? '−' : '∩'} ${b.name}`;
      detachGizmo();
      const node = await addBody(rcp, names, { record: false });
      if (!node) { history.undoStack.pop(); history.dispatchEvent(new Event('change')); return; }
      doc.remove(a);
      doc.remove(b);
      doc.select(node);
    }

    function modify(type) {
      const [node] = selected();
      if (!node) return toast('Select a body first');
      edit(node, (r) => { node.recipe = K.recipe(type, { inputs: [r] }); }, type);
    }

    async function duplicate() {
      for (const n of selected()) {
        const rcp = JSON.parse(JSON.stringify(n.recipe));
        const offset = K.placeMatrix({ p: [state.step * 2, state.step * 2, 0], r: [0, 0, 0] });
        rcp.place = K.matrixToPlace(offset.multiply(K.placeMatrix(rcp.place)));
        await addBody(rcp, `${n.name} copy`);
      }
    }

    // ---- move / rotate with the gizmo; the result is baked into the recipe's placement ----
    function detachGizmo() { viewport.gizmo.detach(); viewport.invalidate(); }
    function syncGizmo() {
      const [node] = selected();
      if (state.gizmo && node && lab.active?.id === 'cad') {
        viewport.gizmo.setMode(state.gizmo);
        viewport.gizmo.setTranslationSnap(state.step);
        viewport.gizmo.setRotationSnap(THREE.MathUtils.degToRad(15));
        viewport.gizmo.attach(node.object);
      } else detachGizmo();
    }
    viewport.gizmo.addEventListener('dragging-changed', (e) => {
      if (e.value) return;
      const obj = viewport.gizmo.object, node = obj && doc.get(obj.userData.nodeId);
      if (!node || node.kind !== 'body') return;
      obj.updateMatrix();
      const delta = obj.matrix.clone();
      if (delta.equals(new THREE.Matrix4())) return;
      edit(node, (r) => { r.place = K.matrixToPlace(delta.multiply(K.placeMatrix(r.place))); }, 'move').then(syncGizmo);
    });
    doc.addEventListener('select', syncGizmo);
    function setGizmo(mode) { state.gizmo = state.gizmo === mode ? null : mode; syncGizmo(); render(); }

    // ---- files ----
    async function exportStep() {
      const list = selected().length ? selected() : bodies();
      if (!list.length) return toast('No bodies to export');
      download(await K.exportSTEP(list.map((n) => n.data.shape)), 'sight-lab.step');
    }
    function exportStl() {
      const list = selected().length ? selected() : bodies();
      if (!list.length) return toast('No bodies to export');
      download(exportSTL(list.map((n) => n.object)), 'sight-lab.stl');
    }
    ctx.loader(['.step', '.stp'], async (file) => {
      await kernel();
      const node = await addBody(await K.importSTEP(file), file.name.replace(/\.[^.]+$/, ''));
      if (node) lab.frame([node]);
    });

    // ---- inspector: the recipe tree, every number editable ----
    function recipeView(node, r, depth = 0) {
      const rows = [];
      for (const key of Object.keys(K.TYPES[r.type].params)) {
        rows.push(numberField(key, r.params[key], (v) => edit(node, () => { r.params[key] = v; })));
      }
      const pf = r.profile;
      if (pf?.kind === 'rect') rows.push(numberField('width', pf.w, (v) => edit(node, () => { pf.w = v; })), numberField('depth', pf.h, (v) => edit(node, () => { pf.h = v; })));
      if (pf?.kind === 'circle') rows.push(numberField('radius', pf.r, (v) => edit(node, () => { pf.r = v; })));
      if (pf && pf.kind !== 'poly') rows.push(vecField('centre', [pf.cx, pf.cy], ([x, y]) => edit(node, () => { pf.cx = x; pf.cy = y; })));
      if (pf?.kind === 'poly') rows.push(h('p', { class: 'note' }, `${pf.pts.length}-point profile`));
      rows.push(
        vecField('position', r.place.p, (v) => edit(node, () => { r.place.p = v; })),
        vecField('rotation°', r.place.r, (v) => edit(node, () => { r.place.r = v; })),
      );
      const kids = (r.inputs || []).map((c) => recipeView(node, c, depth + 1));
      const unwrap = depth === 0 && (r.type === 'fillet' || r.type === 'chamfer') && button('Remove', () => edit(node, () => { node.recipe = r.inputs[0]; }, 'remove feature'), { class: 'ghost' });
      return h('div', { class: 'node' }, h('div', { class: 'head' }, K.label(r), unwrap || null), rows, kids);
    }

    ctx.inspector((node) => {
      if (node.kind !== 'body') return null;
      const p = node.data.props || {}, L = (v) => lab.length(v);
      const s = doc.units.calibrated ? doc.units.scale : 1, u = doc.units.calibrated ? ` ${doc.units.name}` : '';
      return [
        section('Recipe', recipeView(node, node.recipe)),
        section('Mass properties', kv([
          p.volume != null && ['Volume', `${fmt(p.volume * s ** 3, 3)}${u && `${u}³`}`],
          p.area != null && ['Surface area', `${fmt(p.area * s ** 2, 3)}${u && `${u}²`}`],
          p.min && ['Bounding box', `${L(p.max[0] - p.min[0])} × ${L(p.max[1] - p.min[1])} × ${L(p.max[2] - p.min[2])}`],
          ['Faces', p.faces ?? '—'],
          ['Triangles', (node.data.triangles || 0).toLocaleString()],
        ])),
      ];
    });

    // ---- panel ----
    function render() {
      const tool = lab.tool?.name;
      const toolBtn = (label, name, make, title) => button(label, () => lab.setTool(tool === name ? null : make()), { class: tool === name ? 'on' : '', title });
      panel.replaceChildren(
        section('Solids', h('div', { class: 'tools' },
          button('Box', () => addPrimitive('box')), button('Cylinder', () => addPrimitive('cylinder')), button('Sphere', () => addPrimitive('sphere')))),
        section('Sketch on workplane',
          h('div', { class: 'tools' },
            toolBtn('Rectangle', 'rect', rectTool), toolBtn('Circle', 'circle', circleTool), toolBtn('Polygon', 'poly', polyTool)),
          numberField('Extrude height', state.height, (v) => { state.height = v; }),
          checkField('Revolve the profile instead (u = radius, v = height)', state.revolve, (v) => { state.revolve = v; }),
        ),
        section('Combine', h('div', { class: 'tools' },
          button('Union', () => combine('fuse')), button('Cut', () => combine('cut')), button('Intersect', () => combine('intersect'))),
          h('p', { class: 'note' }, 'Shift-click two bodies. Cut removes the second from the first.')),
        section('Modify', h('div', { class: 'tools' },
          button('Fillet', () => modify('fillet')), button('Chamfer', () => modify('chamfer')), button('Duplicate', duplicate),
          button('Move', () => setGizmo('translate'), { class: state.gizmo === 'translate' ? 'on' : '' }),
          button('Rotate', () => setGizmo('rotate'), { class: state.gizmo === 'rotate' ? 'on' : '' }))),
        section('Workplane',
          h('div', { class: 'tools two' },
            toolBtn('Pick face', 'workplane', workplaneTool, 'Put the sketch plane on a face or a scanned surface'),
            button('Reset', () => viewport.setWorkplane(new THREE.Vector3(), new THREE.Vector3(1, 0, 0), new THREE.Vector3(0, 0, 1)))),
          numberField('Grid step', state.step, (v) => { if (v > 0) { state.step = v; viewport.setGridStep(v); syncGizmo(); } }, { min: 0 }),
        ),
        section('Exchange', h('div', { class: 'tools' },
          button('STEP', exportStep, { title: 'Export exact geometry (selection, or everything)' }),
          button('STL', exportStl, { title: 'Export triangles (selection, or everything)' }),
          button('Import', () => lab.openFiles(), { title: 'Import STEP, STL, OBJ, GLB or PLY' }))),
      );
    }

    /** A small bracket that exercises the kernel end to end: extrude, cut, fillet, revolve. */
    async function example() {
      lab.activate('cad');
      const plate = K.recipe('extrude', { profile: { kind: 'poly', pts: [[-6, -4], [6, -4], [6, 4], [0, 4], [0, 0], [-6, 0]] }, params: { height: 2 } });
      const hole = (x, y) => K.recipe('cylinder', { params: { r: 0.9, h: 6 }, place: { p: [x, y, -2], r: [0, 0, 0] } });
      const drilled = K.recipe('cut', { inputs: [K.recipe('cut', { inputs: [plate, hole(-3.5, -2)] }), hole(3.5, 1.5)] });
      const bracket = await addBody(K.recipe('fillet', { inputs: [drilled], params: { radius: 0.35 } }), 'Bracket');
      const knob = await addBody(K.recipe('revolve', { profile: { kind: 'poly', pts: [[0, 0], [1.6, 0], [1.6, 0.6], [0.7, 1.2], [0.7, 2.6], [1.2, 3.2], [0, 3.2]] }, place: { p: [3.5, -2, 2], r: [0, 0, 0] } }), 'Knob');
      lab.frame([bracket, knob].filter(Boolean));
      doc.select(bracket || []);
      return { bracket, knob };
    }
    ctx.command('CAD: build example part', example);
    ctx.command('CAD: add box', () => { lab.activate('cad'); return addPrimitive('box'); });
    ctx.command('CAD: add cylinder', () => { lab.activate('cad'); return addPrimitive('cylinder'); });
    ctx.command('CAD: export STEP', exportStep);
    ctx.command('CAD: export STL', exportStl);

    render();
    return {
      activate() { render(); syncGizmo(); },
      deactivate() { detachGizmo(); },
      toolChanged: render,
      onKey(e) {
        const k = e.key.toLowerCase();
        if (k === 'g') setGizmo('translate');
        else if (k === 'r') setGizmo('rotate');
      },
      // for scripts and tests
      addBody, combine, modify, edit, exportStep, example, recipe: K.recipe, kernel: K,
    };
  },
};
